"""Backfill: download the case reports of a range of years that are missing from a previous version (text only).

This is phase 1 of a backfill. It writes everything to one folder (on Google Drive in Colab), so it can be stopped at any
time and resumed later, losing at most the article that was being downloaded:

1. collect_pmids(): the PubMed IDs of each year, with the month/day splitting of the library (one JSON file per year).
2. prefetch(): the PubMed records, 200 per request, which give the PMC ID and the article metadata. IDs without a PMC
   version and articles already in the previous version are set aside here, so they are never downloaded.
3. list_open_access(): the PMC IDs in PMC's open-access bucket (pages of 1,000 from Amazon S3, not NCBI). Candidates that
   are not there cannot be downloaded as full text (PMC answers HTTP 500 after retries), so they are skipped.
4. download(): the full text of each remaining article from PMC, processed exactly as in a regular update
   (CaseReportDownloader._process_article). One JSON line per article, in files of `part_size` lines.
5. build_case_report_json(): the case_report_dataset.json that MulticareCreator.update_dataset(prebuilt_case_reports=...)
   takes for phase 2 (captions, images, classification, merge).

Requests are sequential (the Entrez module keeps them under NCBI's limit of 10 per second with an API key).
"""
import concurrent.futures as cf
import glob
import gzip
import http.client
import json
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
import zlib
from collections import Counter, deque

import requests
import urllib3

from Bio import Entrez
from tqdm.auto import tqdm

from multiversity import _pubmed
from multiversity import multicare_creator as _mc
from multiversity._http import HEADERS
from multiversity.multicare_creator import CaseReportDownloader


def _retry(fn, *args, tries=6, **kwargs):
  """Call fn, retrying with exponential backoff on any error (NCBI answers 429/500 now and then)."""
  for attempt in range(tries):
    try:
      return fn(*args, **kwargs)
    except KeyboardInterrupt:
      raise
    except Exception as e:  # network errors, HTTP errors, truncated XML
      if attempt == tries - 1:
        raise
      wait = min(2 ** attempt, 60)
      print(f'  {type(e).__name__}: {e} (retrying in {wait} s)')
      time.sleep(wait)


def _normalize_license(value):
  """'CC BY-NC-ND 4.0', 'cc-by-nc-nd', 'https://creativecommons.org/licenses/by-nc-nd/4.0/' -> 'CC BY-NC-ND';
  CC0 -> 'CC0'; author manuscripts -> 'author_manuscript'; anything else -> None (not recognized)."""
  if not value or not isinstance(value, str):
    return None
  v = value.strip().lower()
  if 'manuscript' in v:
    return 'author_manuscript'
  if 'cc0' in v or 'publicdomain/zero' in v:
    return 'CC0'
  m = re.search(r'(?:^|[^a-z])by((?:[-_ ](?:nc|sa|nd))*)(?:[^a-z]|$)', v)
  if m and ('cc' in v or 'creativecommons' in v):
    parts = re.findall(r'nc|sa|nd', m.group(1))
    return 'CC BY' + ''.join('-' + p.upper() for p in parts)
  return None


def _license_from_metadata(meta):
  """The license in an article's metadata JSON from the PMC open-access bucket."""
  if not isinstance(meta, dict):
    return None
  if meta.get('is_manuscript') in (True, 'true', 'True', 1):
    return 'author_manuscript'
  for key in ('license_code', 'license', 'license_type', 'licence', 'license_url'):
    value = meta.get(key)
    if isinstance(value, dict):
      value = value.get('code') or value.get('type') or value.get('url')
    if value:
      return str(value)
  return None


def _read_jsonl(pattern):
  """Yield the records of every JSON-lines file matching pattern, in order. A line cut by an interruption is skipped."""
  for path in sorted(glob.glob(pattern)):
    with open(path) as fh:
      for line in fh:
        line = line.strip()
        if not line:
          continue
        try:
          yield json.loads(line)
        except json.JSONDecodeError:
          continue


class _PartWriter:
  """Appends JSON lines to numbered files (prefix_00001.jsonl, ...), starting a new file every part_size lines.
  A resumed run always starts a new file, so a line cut by an interruption is never followed by more data."""

  def __init__(self, folder, prefix, part_size, sync_seconds=0):
    """sync_seconds: 0 forces every line to disk (slow on Google Drive, ~70 ms each); a positive value forces the
    file to disk at most that often, so an interruption loses at most that many seconds of lines."""
    self.folder, self.prefix, self.part_size = folder, prefix, part_size
    self.sync_seconds, self.last_sync = sync_seconds, time.monotonic()
    os.makedirs(folder, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(folder, f'{prefix}_*.jsonl')))
    self.index = int(os.path.basename(existing[-1])[len(prefix) + 1:-6]) if existing else 0
    self.fh, self.lines = None, 0

  def write(self, record):
    if self.fh is None or self.lines >= self.part_size:
      self.close()
      self.index += 1
      self.fh = open(os.path.join(self.folder, f'{self.prefix}_{self.index:05d}.jsonl'), 'a')
      self.lines = 0
    self.fh.write(json.dumps(record, default=str) + '\n')
    self.lines += 1
    if time.monotonic() - self.last_sync >= self.sync_seconds:
      self._sync()

  def _sync(self):
    self.fh.flush()
    os.fsync(self.fh.fileno())
    self.last_sync = time.monotonic()

  def close(self):
    if self.fh is not None:
      self._sync()
      self.fh.close()
      self.fh = None


class _RateLimiter:
  """Spaces requests from several threads so that, together, they stay under the current rate.
  The rate adapts: it starts at start_per_second, halves (down to min_per_second) and pauses every thread when the
  server answers 429 (too many requests), and rises by 10% after each 100 answers in a row without a 429, up to
  max_per_second."""

  def __init__(self, max_per_second, start_per_second=None, min_per_second=0.5):
    self.max_rate, self.min_rate = max_per_second, min(min_per_second, max_per_second)
    self.rate = min(start_per_second or max_per_second, max_per_second)
    self.lock = threading.Lock()
    self.next_time = 0.0
    self.streak = 0
    self.slowdowns = 0

  def wait(self):
    with self.lock:
      start = max(time.monotonic(), self.next_time)
      self.next_time = start + 1.0 / self.rate
    delay = start - time.monotonic()
    if delay > 0:
      time.sleep(delay)

  def pause(self, seconds):
    with self.lock:
      self.next_time = max(self.next_time, time.monotonic() + seconds)

  def slow_down(self, seconds=10):
    with self.lock:
      self.rate = max(self.min_rate, self.rate / 2)
      self.streak = 0
      self.slowdowns += 1
      self.next_time = max(self.next_time, time.monotonic() + seconds)

  def success(self):
    with self.lock:
      self.streak += 1
      if self.streak >= 100:
        self.streak = 0
        self.rate = min(self.max_rate, self.rate * 1.1)


_thread_state = threading.local()


def _rate_limited_http_get(limiter):
  """The library's _http_get (timeout, retries, status 599 on failure), with every attempt going through limiter.
  When it gives up because of 429 answers or connection errors (not because of a server error), it marks the
  current thread's request as a transient failure, so the article is tried again instead of recorded as failed."""
  def get(url, timeout=60, retries=4):
    _thread_state.transient = False
    transient = False
    for attempt in range(retries):
      limiter.wait()
      try:
        response = requests.get(url, timeout=timeout, headers=HEADERS)
      except requests.RequestException:
        transient = True
        time.sleep(2 ** attempt)
        continue
      if response.status_code == 429:
        transient = True
        limiter.slow_down(10 * (attempt + 1))  # every worker waits, and the rate halves
        continue
      if response.status_code < 500:
        limiter.success()
        return response
      transient = False
      time.sleep(2 ** attempt)
    _thread_state.transient = transient
    failed = requests.Response()
    failed.status_code = 599
    failed._content = b''
    failed.url = url
    return failed
  return get


BULK_BIOC_URL = 'https://ftp.ncbi.nlm.nih.gov/pub/wilbur/BioC-PMC/'


def _bulk_archive(pmcid):
  """The NCBI bulk BioC-PMC archive that holds a PMC ID: PMC000XXXXX for IDs under 3,000,000, then one archive per
  500,000 IDs (PMC030XXXXX, PMC035XXXXX, ...)."""
  n = int(pmcid[3:])
  prefix = 0 if n < 3_000_000 else (n // 500_000) * 5
  return f'PMC{prefix:03d}XXXXX_xml_ascii.tar.gz'


_worker_crd = None


def _bulk_worker_init(crd_kwargs):
  global _worker_crd
  import warnings
  warnings.filterwarnings('ignore')
  _worker_crd = CaseReportDownloader(**crd_kwargs)


def _bulk_worker(job):
  pmid, pmcid, id_mapping, metadata, xml = job
  try:
    status, outcome = _worker_crd._process_article(pmid, id_mapping, metadata=metadata, bioc_xml=xml)
  except Exception as e:
    status, outcome = 'er', {'pmcid': pmcid, 'error': f'{type(e).__name__}: {e}'}
  return _article_record(pmid, pmcid, status, outcome, source='bulk')


def _article_record(pmid, pmcid, status, outcome, source=None):
  record = {'pmid': pmid, 'pmcid': pmcid, 'status': status, 'record': outcome if status == 'ok' else None}
  if status == 'er':
    record['reason'] = 'failed'  # a real failure (not a rate limit); versions before 2.2.5 did not write this field
  if source:
    record['source'] = source
  return record


class _ResumableStream:
  """A file-like view of a large HTTP download that survives broken connections: when the connection breaks, it asks
  the server for the rest of the file from the byte where it stopped (HTTP Range) and carries on, so the reader (here,
  the gzip and tar decoders) never notices. If the server ignores Range, the bytes already read are skipped."""

  ERRORS = (requests.RequestException, urllib3.exceptions.HTTPError, OSError, http.client.HTTPException)

  def __init__(self, url, bar=None, max_reconnects=20, timeout=120):
    self.url, self.bar, self.max_reconnects, self.timeout = url, bar, max_reconnects, timeout
    self.pos, self.reconnects = 0, 0
    self.response = self._open(0)
    self.total = int(self.response.headers.get('Content-Length') or 0) or None
    if bar is not None and self.total:
      bar.total = self.total
      bar.refresh()

  def _open(self, start):
    headers = dict(HEADERS)
    if start:
      headers['Range'] = f'bytes={start}-'
    response = requests.get(self.url, stream=True, timeout=self.timeout, headers=headers)
    response.raise_for_status()
    if start and response.status_code != 206:  # Range not supported: skip what was already read
      skipped = 0
      while skipped < start:
        chunk = response.raw.read(min(1 << 20, start - skipped))
        if not chunk:
          raise EOFError('the server sent less than before')
        skipped += len(chunk)
    return response

  def read(self, size=-1):
    while True:
      try:
        data = self.response.raw.read(size)
        if data or size == 0 or self.total is None or self.pos >= self.total:
          break
        raise EOFError(f'connection closed at byte {self.pos:,} of {self.total:,}')
      except (*self.ERRORS, EOFError) as e:
        if self.reconnects >= self.max_reconnects:
          raise
        self.reconnects += 1
        try:
          self.response.close()
        except Exception:
          pass
        time.sleep(min(60, 5 * self.reconnects))
        print(f'  Connection broken ({type(e).__name__}); continuing from byte {self.pos:,} (reconnect {self.reconnects}).')
        try:
          self.response = self._open(self.pos)
        except self.ERRORS:
          continue
    self.pos += len(data)
    if self.bar is not None:
      self.bar.update(len(data))
    return data

  def close(self):
    try:
      self.response.close()
    except Exception:
      pass


class BackfillDownloader:

  cache = None   # a PubMedCache when cache_folder is given

  def __init__(self, email, api_key, folder, start_year, end_year, previous_pmcids=(), batch_size=200, part_size=1000,
               license_types=('CC BY', 'CC BY-NC-SA', 'CC BY-NC', 'CC0'), search='case', cache_folder=None):
    """
    email, api_key: NCBI account email and API key.
    folder: where every result and checkpoint is written (a Google Drive folder in Colab).
    start_year, end_year: the years to search, both included.
    previous_pmcids: the article ids (PMCIDs) of the previous version, which are not downloaded again.
    batch_size: PubMed records per request in prefetch() (200 is what NCBI recommends for efetch).
    part_size: lines per JSON-lines file.
    cache_folder: a folder shared by every run (see multiversity.pubmed_cache), so that PubMed IDs, PubMed records,
      licenses and the open-access list found by earlier runs are not asked for again. None: no cache.
    """
    self.folder = folder
    self.years = list(range(int(start_year), int(end_year) + 1))
    self.previous_pmcids = set(previous_pmcids)
    self.batch_size = batch_size
    self.part_size = part_size
    self.license_types = list(license_types)
    for sub in ('pmids', 'prefetch', 'articles', 'open_access', 'licenses', 'bulk'):
      os.makedirs(os.path.join(folder, sub), exist_ok=True)
    # The downloader of the library does the searching and the article processing, so the output is the same as in an update.
    self._crd_kwargs = dict(email=email, api_key=api_key, main_folder=os.path.join(folder, '_work'), data_split=1,
                            search=search, license_types=list(license_types))
    self.crd = CaseReportDownloader(**self._crd_kwargs)
    self.cache = None
    if cache_folder:
      from multiversity.pubmed_cache import PubMedCache
      self.cache = PubMedCache(cache_folder)

  # ---------- 1. PubMed IDs ----------

  def collect_pmids(self):
    """Get the PubMed IDs of each year (saved per year, so an interrupted search resumes from the next year)."""
    crd = self.crd
    original_amount, original_list = crd._get_result_amount, crd._get_pmid_list
    crd._get_result_amount = lambda *a, **k: _retry(original_amount, *a, **k)
    crd._get_pmid_list = lambda *a, **k: _retry(original_list, *a, **k)
    try:
      for year in self.years:
        path = os.path.join(self.folder, 'pmids', f'{year}.json')
        if os.path.exists(path):
          continue
        ids = self.cache.year_pmids(year) if self.cache else None
        if ids is not None:
          print(f'{year}: PubMed IDs from the cache.')
        else:
          crd.start_year = crd.end_year = str(year)
          ids = crd._get_pmids()
          if self.cache:
            self.cache.save_year_pmids(year, ids)
        with open(path + '.tmp', 'w') as fh:
          json.dump(sorted(set(ids), key=int), fh)
        os.replace(path + '.tmp', path)
    finally:
      crd._get_result_amount, crd._get_pmid_list = original_amount, original_list
    total = sum(len(self._year_pmids(y)) for y in self.years)
    print(f'PubMed IDs for {self.years[0]}-{self.years[-1]}: {total:,}')
    return total

  def _year_pmids(self, year):
    with open(os.path.join(self.folder, 'pmids', f'{year}.json')) as fh:
      return json.load(fh)

  def _all_pmids(self):
    seen, ordered = set(), []
    for year in self.years:
      for pmid in self._year_pmids(year):
        if pmid not in seen:
          seen.add(pmid)
          ordered.append(pmid)
    return ordered

  # ---------- 2. PubMed records, in batches ----------

  def prefetch(self):
    """Read the PubMed records in batches; keep the ones with a PMC version that are not in the previous version."""
    done = {r['pmid'] for r in _read_jsonl(os.path.join(self.folder, 'prefetch', 'prefetch_*.jsonl'))}
    pending = [p for p in self._all_pmids() if p not in done]
    if not pending:
      print('Prefetch already complete.')
      return self.prefetch_stats()
    writer = _PartWriter(os.path.join(self.folder, 'prefetch'), 'prefetch', 20 * self.part_size)
    for_cache = []
    try:
      if self.cache:
        pending, cached_lines = self.cache.split_prefetch(pending, self.previous_pmcids)
        for record in cached_lines:
          writer.write(record)
        print(f'{len(cached_lines):,} PubMed records taken from the cache.')
      print(f'Reading {len(pending):,} PubMed records in batches of {self.batch_size} ({len(done):,} already done).')
      for start in tqdm(range(0, len(pending), self.batch_size), unit='batch'):
        batch = pending[start:start + self.batch_size]
        for record in self._fetch_batch(batch):
          writer.write(record)
          for_cache.append(record)
        if self.cache and len(for_cache) >= 20 * self.part_size:
          self.cache.add_prefetch_lines(for_cache)
          for_cache = []
    finally:
      writer.close()
      if self.cache and for_cache:
        self.cache.add_prefetch_lines(for_cache)
    return self.prefetch_stats()

  def _fetch_batch(self, pmids):
    def fetch():
      handle = Entrez.efetch(db='pubmed', id=','.join(pmids), rettype='xml')
      return Entrez.read(handle)
    records = _retry(fetch)
    by_pmid = {}
    for article in records.get('PubmedArticle', []):
      pmid = str(article['MedlineCitation']['PMID'])
      by_pmid[pmid] = article
    out = []
    for pmid in pmids:  # one line per requested ID, so every ID is marked as done
      article = by_pmid.get(pmid)
      if article is None:
        out.append({'pmid': pmid, 'status': 'not_returned'})
        continue
      mapping = {e.attributes['IdType'].replace('pubmed', 'pmid').replace('pmc', 'pmcid'): str(e)
                 for e in article['PubmedData']['ArticleIdList']}
      mapping['pmid'] = pmid
      pmcid = mapping.get('pmcid')
      if not pmcid:
        out.append({'pmid': pmid, 'status': 'no_pmc'})
      elif pmcid in self.previous_pmcids:
        out.append({'pmid': pmid, 'pmcid': pmcid, 'status': 'in_previous'})
      else:
        try:
          metadata = _pubmed.article_metadata(article, mapping)
        except Exception:
          metadata = None  # read again, one by one, in download()
        out.append({'pmid': pmid, 'pmcid': pmcid, 'status': 'candidate', 'id_mapping': mapping, 'metadata': metadata})
    return out

  def prefetch_stats(self):
    stats = Counter(r['status'] for r in _read_jsonl(os.path.join(self.folder, 'prefetch', 'prefetch_*.jsonl')))
    print('Prefetch: ' + ', '.join(f'{k} {v:,}' for k, v in sorted(stats.items())))
    return dict(stats)

  # ---------- 3. Open-access list ----------

  OPEN_ACCESS_BUCKET = 'https://pmc-oa-opendata.s3.amazonaws.com/'

  def _open_access_folder(self):
    '''The run's open-access folder, or the cache's (made again when it is older than the cache allows).'''
    own = os.path.join(self.folder, 'open_access')
    own_state = os.path.join(own, 'state.json')
    if not self.cache or (os.path.exists(own_state) and json.load(open(own_state)).get('complete')):
      return own   # a run that already made its own list keeps using it
    if getattr(self, '_cached_open_access_folder', None) is None:
      self._cached_open_access_folder = self.cache.open_access_folder()
    return self._cached_open_access_folder

  def list_open_access(self):
    """List the PMC IDs in the open-access bucket, one page of 1,000 at a time (resumable after each page)."""
    folder = self._open_access_folder()
    state_path = os.path.join(folder, 'state.json')
    state = json.load(open(state_path)) if os.path.exists(state_path) else {'token': None, 'pages': 0, 'complete': False}
    if state['complete']:
      return self._open_access_ids()
    print('Listing the open-access articles of PMC (pages of 1,000; resumable).')
    bar = tqdm(unit='page', initial=state['pages'])
    try:
      while True:
        params = {'list-type': '2', 'delimiter': '/', 'max-keys': '1000'}
        if state['token']:
          params['continuation-token'] = state['token']
        def page():
          r = requests.get(self.OPEN_ACCESS_BUCKET, params=params, headers=HEADERS, timeout=60)
          r.raise_for_status()
          return r.text
        text = _retry(page)
        ids = re.findall(r'<Prefix>(PMC\d+)\.\d+/</Prefix>', text)
        with open(os.path.join(folder, f"pmcids_{state['pages'] + 1:05d}.txt"), 'w') as fh:
          fh.write('\n'.join(ids))
        token = re.search(r'<NextContinuationToken>(.*?)</NextContinuationToken>', text)
        state = {'token': token.group(1) if token else None, 'pages': state['pages'] + 1,
                 'complete': '<IsTruncated>true</IsTruncated>' not in text}
        if state['complete']:
          state['listed_on'] = time.strftime('%Y-%m-%d')
        with open(state_path + '.tmp', 'w') as fh:
          json.dump(state, fh)
        os.replace(state_path + '.tmp', state_path)
        bar.update(1)
        if state['complete']:
          break
    finally:
      bar.close()
    ids = self._open_access_ids()
    print(f'{len(ids):,} open-access articles in PMC.')
    return ids

  def _open_access_ids(self):
    """The saved open-access list. Read once per session and kept in memory. The first full read also writes it as
    one compressed file, because Google Drive is slow to open thousands of small files on a new runtime."""
    if getattr(self, '_open_access_cache', None) is not None:
      return self._open_access_cache
    folder = self._open_access_folder()
    combined = os.path.join(folder, 'all_pmcids.txt.gz')
    state_path = os.path.join(folder, 'state.json')
    complete = os.path.exists(state_path) and json.load(open(state_path)).get('complete')
    if complete and os.path.exists(combined):
      with gzip.open(combined, 'rt') as fh:
        ids = {line.strip() for line in fh if line.strip()}
      self._open_access_cache = ids
      return ids

    def read(path):
      with open(path) as fh:
        return [line.strip() for line in fh if line.strip()]
    paths = sorted(glob.glob(os.path.join(folder, 'pmcids_*.txt')))
    ids = set()
    with cf.ThreadPoolExecutor(max_workers=32) as executor:  # Drive opens files faster in parallel
      for chunk in tqdm(executor.map(read, paths), total=len(paths), unit='page', desc='Reading the open-access list'):
        ids.update(chunk)
    if complete:
      local = os.path.join(tempfile.gettempdir(), 'all_pmcids.txt.gz')
      with gzip.open(local, 'wt') as fh:
        fh.write('\n'.join(sorted(ids)))
      shutil.copyfile(local, combined + '.tmp')
      os.replace(combined + '.tmp', combined)
      self._open_access_cache = ids
    return ids

  # ---------- 4. Full texts ----------

  def download(self, open_access_only=True, workers=1, max_requests_per_second=2.5, start_requests_per_second=1.0,
               max_retries=5):
    """Download and process each candidate article. Stop it any time: the next run continues where it stopped
    (the articles in progress, at most `workers`, are downloaded again).
    open_access_only: skip the candidates that are not in PMC's open-access bucket (they cannot be downloaded).
    workers: articles downloaded at the same time. The request rate for all of them together starts at
      start_requests_per_second and adapts to what NCBI accepts, never above max_requests_per_second.
    An article whose request failed only because NCBI asked to slow down (429) or the connection failed is never
    recorded as failed: it is tried again later in the run (up to max_retries times), or in the next run.
    Articles recorded as failed by versions before 2.2.5 are tried once more, since some failed that way."""
    done, candidates = self._remaining_candidates(open_access_only)
    print(f'{len(candidates):,} articles to download ({len(done):,} already done), {workers} at a time, '
          f'starting at {start_requests_per_second} requests per second (at most {max_requests_per_second}).')

    limiter = _RateLimiter(max_requests_per_second, start_per_second=start_requests_per_second)
    original_get = _mc._http_get
    _mc._http_get = _rate_limited_http_get(limiter)  # used by CaseReportDownloader._get_case_report
    writer = _PartWriter(os.path.join(self.folder, 'articles'), 'articles', self.part_size)
    bar = tqdm(total=len(candidates), unit='article')
    executor = cf.ThreadPoolExecutor(max_workers=workers)
    queue = iter(candidates)
    retry_later = deque()
    pending = {}
    given_up = 0

    def submit_next():
      c = next(queue, None)
      if c is None and retry_later:
        c = retry_later.popleft()
      if c is not None:
        pending[executor.submit(self._download_one, c)] = c

    try:
      for _ in range(workers * 2):
        submit_next()
      while pending:
        finished, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
        for future in finished:
          c = pending.pop(future)
          result = future.result()
          if result is None:  # transient failure: not recorded, tried again later
            c['_tries'] = c.get('_tries', 0) + 1
            if c['_tries'] <= max_retries:
              retry_later.append(c)
            else:
              given_up += 1
              bar.update(1)
          else:
            writer.write(result)  # only the main thread writes
            bar.update(1)
          bar.set_postfix(rate=f'{limiter.rate:.2f}/s', retry=len(retry_later), refresh=False)
          submit_next()
    finally:
      for future in pending:
        future.cancel()
      executor.shutdown(wait=True)
      _mc._http_get = original_get
      writer.close()
      bar.close()
    print(f'Final request rate: {limiter.rate:.2f} per second; NCBI asked to slow down {limiter.slowdowns:,} times.')
    if given_up:
      print(f'{given_up:,} articles kept failing only because of rate limits or the connection; '
            'they are not recorded and will be tried again in the next run.')
    return self.download_stats()

  def _remaining_candidates(self, open_access_only=True):
    done = self._done_pmids()
    candidates = [r for r in _read_jsonl(os.path.join(self.folder, 'prefetch', 'prefetch_*.jsonl'))
                  if r['status'] == 'candidate' and r['pmid'] not in done]
    if open_access_only:
      open_access = self.list_open_access()
      before = len(candidates)
      candidates = [r for r in candidates if r['pmcid'] in open_access]
      print(f'{before - len(candidates):,} candidates are not open access and are skipped.')
    licenses = self._known_licenses()
    if licenses:
      before = len(candidates)
      candidates = [r for r in candidates if self._license_accepted(licenses.get(r['pmcid']))]
      print(f'{before - len(candidates):,} candidates have a license that is not accepted and are skipped.')
    return done, candidates

  # ---------- 4b. Full texts from NCBI's bulk BioC-PMC files ----------

  def download_from_bulk(self, workers=None, base_url=BULK_BIOC_URL, max_attempts=3):
    """Get the full texts from NCBI's bulk BioC-PMC archives (the same BioC XML the BioC API serves, one file per
    article, about 23 archives of 0.6-8.6 GB) instead of one API request per article. Each archive is streamed and
    only the candidates' files are kept and processed with the same code as download(); nothing is stored but the
    results. Stop it any time: processed articles are saved one by one, finished archives are not read again, and an
    archive cut in the middle is read again from its start (its processed articles are skipped).
    workers: processes for the text processing (default: every CPU). Candidates that are not in the archives (e.g.
    articles added to PMC after the archives were made) are left for download()."""
    done, candidates = self._remaining_candidates()
    by_pmcid = {c['pmcid']: c for c in candidates}
    by_archive = {}
    for pmcid in by_pmcid:
      by_archive.setdefault(_bulk_archive(pmcid), set()).add(pmcid)
    state_path = os.path.join(self.folder, 'bulk', 'state.json')
    state = json.load(open(state_path)) if os.path.exists(state_path) else {'done_archives': []}
    todo = [a for a in sorted(by_archive) if a not in state['done_archives']]
    workers = workers if workers is not None else (os.cpu_count() or 1)
    print(f'{len(candidates):,} articles to get ({len(done):,} already done), from {len(todo)} bulk archives; '
          f'text processing in {max(workers, 1)} process(es).')

    writer = _PartWriter(os.path.join(self.folder, 'articles'), 'articles', self.part_size, sync_seconds=10)
    pool = None
    if workers > 0:
      pool = cf.ProcessPoolExecutor(max_workers=workers, initializer=_bulk_worker_init, initargs=(self._crd_kwargs,))
    found_total = 0
    try:
      for archive in todo:
        wanted = by_archive[archive]
        for attempt in range(max_attempts):
          try:
            found = self._read_bulk_archive(base_url + archive, wanted, by_pmcid, writer, pool, workers)
            break
          except (*_ResumableStream.ERRORS, EOFError, tarfile.ReadError, zlib.error) as e:
            if attempt == max_attempts - 1:
              raise
            print(f'{archive}: the download was cut ({type(e).__name__}); reading it again from the start.')
            wanted = wanted - self._done_pmids()
            time.sleep(30 * (attempt + 1))
        found_total += found
        missing = len(wanted) - found
        print(f'{archive}: {found:,} articles processed' + (f'; {missing:,} not in the archive (left for download())' if missing > 0 else '') + '.')
        state['done_archives'].append(archive)
        writer._sync() if writer.fh is not None else None
        with open(state_path + '.tmp', 'w') as fh:
          json.dump(state, fh)
        os.replace(state_path + '.tmp', state_path)
    finally:
      if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)
      writer.close()
    return self.download_stats()

  def _read_bulk_archive(self, url, wanted, by_pmcid, writer, pool, workers):
    name = url.rsplit('/', 1)[-1]
    bar = tqdm(total=None, unit='B', unit_scale=True, desc=name.split('_')[0])
    stream = _ResumableStream(url, bar)
    pending = set()
    found = 0

    def drain(limit):
      nonlocal pending
      while len(pending) > limit:
        finished, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
        for future in finished:
          writer.write(future.result())

    try:
      with tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for member in tar:
          if not member.isfile():
            continue
          pmcid = os.path.basename(member.name).split('.')[0]
          if pmcid not in wanted:
            continue
          xml = tar.extractfile(member).read()
          c = by_pmcid[pmcid]
          found += 1
          if pool is None:
            status, outcome = self.crd._process_article(c['pmid'], c['id_mapping'], metadata=c.get('metadata'), bioc_xml=xml)
            writer.write(_article_record(c['pmid'], pmcid, status, outcome, source='bulk'))
          else:
            pending.add(pool.submit(_bulk_worker, (c['pmid'], pmcid, c['id_mapping'], c.get('metadata'), xml)))
            drain(workers * 4)
          bar.set_postfix(articles=found, refresh=False)
      drain(0)
    finally:
      for future in pending:
        future.cancel()
      bar.close()
      stream.close()
    return found

  def _download_one(self, c):
    _thread_state.transient = False
    try:
      status, outcome = self.crd._process_article(c['pmid'], c['id_mapping'], metadata=c.get('metadata'))
    except Exception as e:  # never stop the whole run for one article
      status, outcome = 'er', {'pmcid': c['pmcid'], 'error': f'{type(e).__name__}: {e}'}
    if status == 'er' and getattr(_thread_state, 'transient', False):
      return None
    return _article_record(c['pmid'], c['pmcid'], status, outcome)

  def _latest_records(self):
    latest = {}
    for r in _read_jsonl(os.path.join(self.folder, 'articles', 'articles_*.jsonl')):
      latest[r['pmid']] = r
    return latest

  def _done_pmids(self):
    """Articles that do not need downloading again: everything recorded, except failures recorded before 2.2.5
    (no 'reason' field), which may have been rate limits and are tried once more."""
    return {pmid for pmid, r in self._latest_records().items() if r['status'] != 'er' or 'reason' in r}

  # ---------- Licenses, from each article's metadata file in the open-access bucket ----------

  def check_licenses(self, workers=32):
    """Read the license of each open-access candidate from its metadata JSON on Amazon S3 (not NCBI), so that
    articles with a license that is not accepted (e.g. CC BY-NC-ND, author manuscripts) are never downloaded.
    Resumable; the requests go to S3, so they run `workers` at a time."""
    folder = os.path.join(self.folder, 'licenses')
    known = self._known_licenses()
    done = self._done_pmids()
    open_access = self.list_open_access()
    todo = sorted({r['pmcid'] for r in _read_jsonl(os.path.join(self.folder, 'prefetch', 'prefetch_*.jsonl'))
                   if r['status'] == 'candidate' and r['pmid'] not in done and r['pmcid'] in open_access} - set(known))
    print(f'Checking the license of {len(todo):,} articles ({len(known):,} already checked), {workers} at a time.')
    writer = _PartWriter(folder, 'licenses', 20 * self.part_size, sync_seconds=10)  # tiny records: save in batches
    for_cache = []
    try:
      with cf.ThreadPoolExecutor(max_workers=workers) as executor:
        for record in tqdm(executor.map(self._read_license, todo), total=len(todo), unit='article'):
          writer.write(record)
          for_cache.append(record)
          if self.cache and len(for_cache) >= 20 * self.part_size:
            self.cache.add_licenses(for_cache)
            for_cache = []
    finally:
      writer.close()
      if self.cache and for_cache:
        self.cache.add_licenses(for_cache)
    licenses = self._known_licenses()
    skipped = sum(not self._license_accepted(v) for v in licenses.values())
    print(f'{skipped:,} of {len(licenses):,} checked articles have a license that is not accepted.')
    return licenses

  def _read_license(self, pmcid):
    def get(url):
      r = requests.get(url, headers=HEADERS, timeout=60)
      if r.status_code in (403, 404):
        return None
      r.raise_for_status()
      return r
    try:
      r = _retry(get, f'{self.OPEN_ACCESS_BUCKET}{pmcid}.1/{pmcid}.1.json', tries=4)
      if r is None:  # not version 1: find the latest version
        listing = _retry(get, f'{self.OPEN_ACCESS_BUCKET}?list-type=2&delimiter=/&prefix={pmcid}.', tries=4)
        versions = sorted(int(v) for v in re.findall(rf'<Prefix>{pmcid}\.(\d+)/</Prefix>', listing.text if listing else ''))
        r = _retry(get, f'{self.OPEN_ACCESS_BUCKET}{pmcid}.{versions[-1]}/{pmcid}.{versions[-1]}.json', tries=4) if versions else None
      return {'pmcid': pmcid, 'license': _license_from_metadata(r.json()) if r is not None else None}
    except Exception as e:
      return {'pmcid': pmcid, 'license': None, 'error': f'{type(e).__name__}: {e}'}

  def _known_licenses(self):
    known = self.cache.licenses() if self.cache else {}   # the run's own records come after, so they win
    known.update({r['pmcid']: r.get('license') for r in _read_jsonl(os.path.join(self.folder, 'licenses', 'licenses_*.jsonl'))})
    return known

  def _license_accepted(self, license_):
    """False only when the license is clearly not accepted; unknown or unusual licenses are downloaded and checked as usual."""
    norm = _normalize_license(license_)
    if norm is None:
      return True
    if norm == 'author_manuscript':
      return not self.license_types or 'author_manuscript' in self.license_types
    accepted = {_normalize_license(l) for l in self.license_types}
    return not self.license_types or norm in accepted

  def download_stats(self):
    stats = Counter(r['status'] for r in self._latest_records().values())
    print('Download: ' + ', '.join(f'{k} {v:,}' for k, v in sorted(stats.items())))
    return dict(stats)

  # ---------- 5. Output for phase 2 ----------

  def build_case_report_json(self, path):
    """Write the downloaded articles (status 'ok') as a case_report_dataset.json for update_dataset(prebuilt_case_reports=...)."""
    seen, dataset = set(), []
    for r in _read_jsonl(os.path.join(self.folder, 'articles', 'articles_*.jsonl')):
      record = r.get('record')
      if r['status'] != 'ok' or not record or record['article_id'] in seen or record['article_id'] in self.previous_pmcids:
        continue
      seen.add(record['article_id'])
      dataset.append(record)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
      json.dump(dataset, fh)
    os.replace(path + '.tmp', path)
    cases = sum(not c.get('about_group') for d in dataset for c in d['cases'])
    years = Counter(d['article_metadata'].get('year') for d in dataset)
    print(f'{len(dataset):,} new articles with {cases:,} cases written to {path}.')
    return {'articles': len(dataset), 'cases': cases, 'articles_per_year': dict(sorted(years.items()))}

  def run(self, case_report_json_path):
    self.collect_pmids()
    self.prefetch()
    self.download()
    return self.build_case_report_json(case_report_json_path)
