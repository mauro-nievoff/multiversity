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
import glob
import json
import os
import re
import time
from collections import Counter

import requests

from Bio import Entrez
from tqdm.auto import tqdm

from multiversity import _pubmed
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

  def __init__(self, folder, prefix, part_size):
    self.folder, self.prefix, self.part_size = folder, prefix, part_size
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
    self.fh.flush()
    os.fsync(self.fh.fileno())
    self.lines += 1

  def close(self):
    if self.fh is not None:
      self.fh.close()
      self.fh = None


class BackfillDownloader:

  def __init__(self, email, api_key, folder, start_year, end_year, previous_pmcids=(), batch_size=200, part_size=1000,
               license_types=('CC BY', 'CC BY-NC-SA', 'CC BY-NC', 'CC0'), search='case'):
    """
    email, api_key: NCBI account email and API key.
    folder: where every result and checkpoint is written (a Google Drive folder in Colab).
    start_year, end_year: the years to search, both included.
    previous_pmcids: the article ids (PMCIDs) of the previous version, which are not downloaded again.
    batch_size: PubMed records per request in prefetch() (200 is what NCBI recommends for efetch).
    part_size: lines per JSON-lines file.
    """
    self.folder = folder
    self.years = list(range(int(start_year), int(end_year) + 1))
    self.previous_pmcids = set(previous_pmcids)
    self.batch_size = batch_size
    self.part_size = part_size
    for sub in ('pmids', 'prefetch', 'articles', 'open_access'):
      os.makedirs(os.path.join(folder, sub), exist_ok=True)
    # The downloader of the library does the searching and the article processing, so the output is the same as in an update.
    self.crd = CaseReportDownloader(email, api_key, main_folder=os.path.join(folder, '_work'), data_split=1,
                                    search=search, license_types=list(license_types))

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
        crd.start_year = crd.end_year = str(year)
        ids = crd._get_pmids()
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
    print(f'Reading {len(pending):,} PubMed records in batches of {self.batch_size} ({len(done):,} already done).')
    writer = _PartWriter(os.path.join(self.folder, 'prefetch'), 'prefetch', 20 * self.part_size)
    try:
      for start in tqdm(range(0, len(pending), self.batch_size), unit='batch'):
        batch = pending[start:start + self.batch_size]
        for record in self._fetch_batch(batch):
          writer.write(record)
    finally:
      writer.close()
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

  def list_open_access(self):
    """List the PMC IDs in the open-access bucket, one page of 1,000 at a time (resumable after each page)."""
    folder = os.path.join(self.folder, 'open_access')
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
    ids = set()
    for path in glob.glob(os.path.join(self.folder, 'open_access', 'pmcids_*.txt')):
      with open(path) as fh:
        ids.update(line.strip() for line in fh if line.strip())
    return ids

  # ---------- 4. Full texts ----------

  def download(self, open_access_only=True):
    """Download and process each candidate article. Stop it any time: the next run continues with the next article.
    open_access_only: skip the candidates that are not in PMC's open-access bucket (they cannot be downloaded)."""
    done = {r['pmid'] for r in _read_jsonl(os.path.join(self.folder, 'articles', 'articles_*.jsonl'))}
    candidates = [r for r in _read_jsonl(os.path.join(self.folder, 'prefetch', 'prefetch_*.jsonl'))
                  if r['status'] == 'candidate' and r['pmid'] not in done]
    if open_access_only:
      open_access = self.list_open_access()
      before = len(candidates)
      candidates = [r for r in candidates if r['pmcid'] in open_access]
      print(f'{before - len(candidates):,} candidates are not open access and are skipped.')
    print(f'{len(candidates):,} articles to download ({len(done):,} already done).')
    writer = _PartWriter(os.path.join(self.folder, 'articles'), 'articles', self.part_size)
    try:
      for c in tqdm(candidates, unit='article'):
        try:
          status, outcome = self.crd._process_article(c['pmid'], c['id_mapping'], metadata=c.get('metadata'))
        except KeyboardInterrupt:
          raise
        except Exception as e:  # never stop the whole run for one article
          status, outcome = 'er', {'pmcid': c['pmcid'], 'error': f'{type(e).__name__}: {e}'}
        writer.write({'pmid': c['pmid'], 'pmcid': c['pmcid'], 'status': status,
                      'record': outcome if status == 'ok' else None})
    finally:
      writer.close()
    return self.download_stats()

  def download_stats(self):
    stats = Counter(r['status'] for r in _read_jsonl(os.path.join(self.folder, 'articles', 'articles_*.jsonl')))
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
    cases = sum(len(d['cases']) for d in dataset)
    years = Counter(d['article_metadata'].get('year') for d in dataset)
    print(f'{len(dataset):,} new articles with {cases:,} cases written to {path}.')
    return {'articles': len(dataset), 'cases': cases, 'articles_per_year': dict(sorted(years.items()))}

  def run(self, case_report_json_path):
    self.collect_pmids()
    self.prefetch()
    self.download()
    return self.build_case_report_json(case_report_json_path)
