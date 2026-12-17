import glob
import json
import os
import zipfile
from unittest import mock

import pytest

import multiversity.backfill as bf
from multiversity.multicare_creator import MulticareCreator, ImagePreprocessor


class FakeId(str):
  def __new__(cls, value, id_type):
    obj = super().__new__(cls, value)
    obj.attributes = {'IdType': id_type}
    return obj


def pubmed_article(pmid, pmcid=None):
  ids = [FakeId(pmid, 'pubmed')] + ([FakeId(pmcid, 'pmc')] if pmcid else [])
  return {'MedlineCitation': {'PMID': pmid}, 'PubmedData': {'ArticleIdList': ids}}


# PMIDs per year; PMC ids: odd PMIDs have none, PMID 104 is already in the previous version
YEARS = {2005: ['101', '102', '103'], 2006: ['104', '105', '106', '107', '108']}
PMC = {'102': 'PMC2', '104': 'PMC_OLD', '106': 'PMC6', '108': 'PMC8'}


@pytest.fixture
def downloader(tmp_path, monkeypatch):
  monkeypatch.setattr(bf, '_pubmed', mock.Mock(article_metadata=lambda art, m: {'pmcid': m['pmcid'], 'year': '2006'}))
  requests = []

  def efetch(db, id, rettype):
    requests.append(id.split(','))
    return id

  def read(handle):
    return {'PubmedArticle': [pubmed_article(p, PMC.get(p)) for p in handle.split(',')]}

  monkeypatch.setattr(bf.Entrez, 'efetch', efetch)
  monkeypatch.setattr(bf.Entrez, 'read', read)
  monkeypatch.setattr(bf.requests, 'get', fake_bucket(['PMC2', 'PMC6', 'PMC8', 'PMC_OLD']))
  d = bf.BackfillDownloader('me@example.org', 'KEY', str(tmp_path / 'backfill'), 2005, 2006,
                            previous_pmcids={'PMC_OLD'}, batch_size=2, part_size=2)
  d.crd._get_pmids = lambda: YEARS[int(d.crd.start_year)]
  d.requests = requests
  return d


class FakeResponse:
  def __init__(self, text):
    self.text = text
  def raise_for_status(self):
    pass


def fake_bucket(pmcids, page_size=2, calls=None, fail_on_page=None):
  """S3 ListObjectsV2 with delimiter: pages of common prefixes like PMC2.1/, with a continuation token."""
  prefixes = [f'{p}.1/' for p in sorted(pmcids)] + ['metadata/']
  def get(url, params, headers, timeout):
    start = int(params.get('continuation-token', 0))
    if calls is not None:
      calls.append(start)
    if fail_on_page is not None and start // page_size == fail_on_page:
      raise KeyboardInterrupt
    chunk = prefixes[start:start + page_size]
    more = start + page_size < len(prefixes)
    body = ''.join(f'<CommonPrefixes><Prefix>{x}</Prefix></CommonPrefixes>' for x in chunk)
    body += f'<IsTruncated>{"true" if more else "false"}</IsTruncated>'
    if more:
      body += f'<NextContinuationToken>{start + page_size}</NextContinuationToken>'
    return FakeResponse(body)
  return get


def ok_record(pmcid):
  return {'article_id': pmcid, 'article_metadata': {'year': '2006'}, 'cases': [{'case_id': f'{pmcid}_01'}]}


def test_prefetch_batches_and_skips_no_pmc_and_previous(downloader):
  assert downloader.collect_pmids() == 8
  stats = downloader.prefetch()
  assert stats == {'candidate': 3, 'in_previous': 1, 'no_pmc': 4}
  assert all(len(r) <= 2 for r in downloader.requests)      # batches, not one request per ID
  assert sum(len(r) for r in downloader.requests) == 8
  downloader.requests.clear()
  downloader.prefetch()                                      # a second run does nothing
  assert downloader.requests == []


def test_download_resumes_after_interruption_and_skips_nothing(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  calls = []

  def result(pmid, mapping):
    return ('empty', {}) if pmid == '108' else ('ok', ok_record(mapping['pmcid']))

  def process(pmid, mapping, metadata=None):
    calls.append(pmid)
    if pmid == '106':
      raise KeyboardInterrupt  # the user stops the cell in the middle of this article
    return result(pmid, mapping)

  # Workers finish in any order, so the test does not depend on which articles were done before the stop.
  downloader.crd._process_article = process
  with pytest.raises(KeyboardInterrupt):
    downloader.download()
  first_run = {r['pmid'] for r in bf._read_jsonl(os.path.join(downloader.folder, 'articles', 'articles_*.jsonl'))}
  assert '106' not in first_run                              # the interrupted article was not saved

  second_run = []
  downloader.crd._process_article = lambda pmid, mapping, metadata=None: (second_run.append(pmid) or result(pmid, mapping))
  downloader.download()
  assert '106' in second_run and not first_run & set(second_run)  # only what was missing is done again
  assert downloader.download_stats() == {'ok': 2, 'empty': 1}  # nothing done twice, nothing lost
  pmids = [r['pmid'] for r in bf._read_jsonl(os.path.join(downloader.folder, 'articles', 'articles_*.jsonl'))]
  assert sorted(pmids) == ['102', '106', '108']

  out = downloader.build_case_report_json(os.path.join(downloader.folder, 'case_report_dataset.json'))
  assert out['articles'] == 2 and out['cases'] == 2
  data = json.load(open(os.path.join(downloader.folder, 'case_report_dataset.json')))
  assert sorted(d['article_id'] for d in data) == ['PMC2', 'PMC6']


def test_an_error_in_one_article_does_not_stop_the_run(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  def process(pmid, mapping, metadata=None):
    if pmid == '102':
      raise ValueError('bad XML')
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  assert downloader.download() == {'er': 1, 'ok': 2}


def test_a_line_cut_by_a_crash_is_ignored_and_the_next_run_starts_a_new_file(tmp_path):
  folder = tmp_path / 'parts'
  w = bf._PartWriter(str(folder), 'articles', 10)
  w.write({'pmid': '1'})
  w.close()
  with open(folder / 'articles_00001.jsonl', 'a') as fh:
    fh.write('{"pmid": "2", "stat')                          # the machine died while writing
  assert [r['pmid'] for r in bf._read_jsonl(str(folder / 'articles_*.jsonl'))] == ['1']
  w = bf._PartWriter(str(folder), 'articles', 10)
  w.write({'pmid': '2'})
  w.close()
  assert sorted(os.listdir(folder)) == ['articles_00001.jsonl', 'articles_00002.jsonl']
  assert [r['pmid'] for r in bf._read_jsonl(str(folder / 'articles_*.jsonl'))] == ['1', '2']


def test_retry_gives_up_after_the_last_try(monkeypatch):
  monkeypatch.setattr(bf.time, 'sleep', lambda s: None)
  attempts = []
  def flaky():
    attempts.append(1)
    if len(attempts) < 3:
      raise OSError('HTTP 500')
    return 'ok'
  assert bf._retry(flaky) == 'ok'
  with pytest.raises(OSError):
    bf._retry(lambda: (_ for _ in ()).throw(OSError('down')), tries=2)


# ---------- image checkpoints ----------

def make_creator(tmp_path):
  mc = MulticareCreator.__new__(MulticareCreator)
  mc.main_folder = str(tmp_path / 'run')
  mc.images_folder = os.path.join(mc.main_folder, 'images')
  os.makedirs(mc.images_folder, exist_ok=True)
  return mc


def test_image_splits_are_saved_as_zips_and_restored_on_a_new_machine(tmp_path):
  drive = str(tmp_path / 'drive' / 'image_chunks')
  mc = make_creator(tmp_path)
  split = os.path.join(mc.images_folder, 'data_splits', 'split_3_of_100')
  os.makedirs(os.path.join(split, 'processed_images'))
  os.makedirs(os.path.join(split, 'progress'))
  open(os.path.join(split, 'processed_images', 'PMC1_a.jpg'), 'wb').write(b'img')
  open(os.path.join(split, 'progress', 'PMC1_a.jpg_ok.txt'), 'w').close()
  open(os.path.join(split, '.done'), 'w').close()
  mc._save_image_chunk(split, drive)
  assert os.listdir(drive) == ['split_3_of_100.zip']
  assert not [f for f in os.listdir(mc.main_folder) if f.endswith('.zip')]   # the local copy is removed

  new = make_creator(tmp_path / 'new_machine')
  new._restore_image_chunks(drive)
  restored = os.path.join(new.images_folder, 'data_splits', 'split_3_of_100')
  assert open(os.path.join(restored, 'processed_images', 'PMC1_a.jpg'), 'rb').read() == b'img'
  assert os.path.exists(os.path.join(restored, '.done'))


def test_finished_image_splits_are_skipped_and_reported(tmp_path):
  csv = tmp_path / 'captions.csv'
  csv.write_text('file\nPMC1_fig1_undivided_1_1.jpg\nPMC2_fig1_undivided_1_1.jpg\n')
  ip = ImagePreprocessor(str(csv), str(tmp_path / 'images'), data_split=2)
  open(os.path.join(ip.partial_data_folders[0], '.done'), 'w').close()
  processed, finished = [], []
  ip._run_image_processing = lambda folder: processed.append(folder)
  ip.create_image_dataset(on_split_done=finished.append)
  assert processed == [ip.partial_data_folders[1]] == finished
  assert os.path.exists(os.path.join(ip.partial_data_folders[1], '.done'))


def test_download_dataset_from_prebuilt_articles_stops_after_images(tmp_path, monkeypatch):
  import multiversity.multicare_creator as mcm
  mc = make_creator(tmp_path)
  mc.case_report_json_path = os.path.join(mc.main_folder, 'case_report_dataset.json')
  mc.caption_df_path = os.path.join(mc.main_folder, 'captions_and_labels.csv')
  for attr, value in dict(new_dataset=False, gaussian_n=13, low_canny=1, high_canny=20, edge_minimum=100, min_size=100,
                          cropping_iterations=3, image_data_split=2).items():
    setattr(mc, attr, value)
  prebuilt = tmp_path / 'drive' / 'case_report_dataset.json'
  prebuilt.parent.mkdir()
  prebuilt.write_text(json.dumps([ok_record('PMC2'), ok_record('PMC_OLD')]))

  monkeypatch.setattr(mcm, 'CaseReportDownloader', mock.Mock(side_effect=AssertionError('no PubMed search expected')))
  class FakeCaptions:
    def __init__(self, path):
      self.label_dataset = __import__('pandas').DataFrame({'file': ['PMC2_fig1_undivided_1_1.jpg']})
    def create_subcaption_dataset(self, csv_path):
      self.label_dataset.to_csv(csv_path, index=False)
  monkeypatch.setattr(mcm, 'CaptionPreprocessor', FakeCaptions)
  mc._label_dataset_fix = lambda df: df
  monkeypatch.setattr(ImagePreprocessor, '_run_image_processing', lambda self, folder: None)
  mc._manage_dataset_files = mock.Mock(side_effect=AssertionError('should have stopped after the images'))

  drive = str(tmp_path / 'drive' / 'image_chunks')
  finished = mc.download_dataset(previous_pmcid_list=['PMC_OLD'], prebuilt_case_reports=str(prebuilt),
                                 stop_after='images', image_checkpoint_dir=drive)
  assert finished is False
  assert [d['article_id'] for d in mc.crd.dataset] == ['PMC2']          # the previous article was filtered out
  assert sorted(os.listdir(drive)) == ['split_1_of_2.zip', 'split_2_of_2.zip']


def test_candidates_that_are_not_open_access_are_skipped(downloader, monkeypatch):
  monkeypatch.setattr(bf.requests, 'get', fake_bucket(['PMC2', 'PMC8']))   # PMC6 is not open access
  downloader.collect_pmids()
  downloader.prefetch()
  seen = []
  downloader.crd._process_article = lambda pmid, mapping, metadata=None: (seen.append(mapping['pmcid']) or ('ok', ok_record(mapping['pmcid'])))
  downloader.download()
  assert seen == ['PMC2', 'PMC8']


def test_open_access_listing_resumes_from_the_last_page(downloader, monkeypatch):
  calls = []
  monkeypatch.setattr(bf.requests, 'get', fake_bucket(['PMC2', 'PMC4', 'PMC6', 'PMC8'], calls=calls, fail_on_page=2))
  with pytest.raises(KeyboardInterrupt):
    downloader.list_open_access()
  calls.clear()
  monkeypatch.setattr(bf.requests, 'get', fake_bucket(['PMC2', 'PMC4', 'PMC6', 'PMC8'], calls=calls))
  assert downloader.list_open_access() == {'PMC2', 'PMC4', 'PMC6', 'PMC8'}
  assert calls == [4]                       # pages 1 and 2 were not requested again
  calls.clear()
  downloader.list_open_access()             # complete: nothing requested
  assert calls == []


def test_rate_limiter_caps_requests_from_all_threads_together():
  import threading, time
  limiter = bf._RateLimiter(max_per_second=50)
  stamps = []
  def worker():
    for _ in range(5):
      limiter.wait()
      stamps.append(time.monotonic())
  threads = [threading.Thread(target=worker) for _ in range(4)]
  [t.start() for t in threads]
  [t.join() for t in threads]
  stamps.sort()
  assert len(stamps) == 20
  assert stamps[-1] - stamps[0] >= 19 / 50 * 0.95      # 20 requests at 50/s take at least 0.38 s


def test_429_slows_every_worker_down_and_halves_the_rate(monkeypatch):
  limiter = bf._RateLimiter(max_per_second=1000, start_per_second=8)
  answers = iter([429, 200])
  class R:
    def __init__(self, code):
      self.status_code = code
  monkeypatch.setattr(bf.requests, 'get', lambda url, timeout, headers: R(next(answers)))
  monkeypatch.setattr(limiter, 'next_time', 0.0)
  real_slow_down = limiter.slow_down
  waits = []
  monkeypatch.setattr(limiter, 'slow_down', lambda seconds=10: (waits.append(seconds), real_slow_down(0)))
  assert bf._rate_limited_http_get(limiter)('https://example.org').status_code == 200
  assert waits == [10] and limiter.rate == 4 and limiter.slowdowns == 1
  assert bf._thread_state.transient is False


def test_rate_rises_after_100_answers_without_429_but_never_above_the_maximum():
  limiter = bf._RateLimiter(max_per_second=2.5, start_per_second=1.0)
  for _ in range(100):
    limiter.success()
  assert abs(limiter.rate - 1.1) < 1e-9
  for _ in range(100000):
    limiter.success()
  assert limiter.rate == 2.5
  for _ in range(10):
    limiter.slow_down(0)
  assert limiter.rate == 0.5                                  # never below the minimum


def test_rate_limited_articles_are_retried_not_recorded_as_failed(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  tries = {}
  def process(pmid, mapping, metadata=None):
    tries[pmid] = tries.get(pmid, 0) + 1
    if pmid == '106' and tries[pmid] <= 2:                   # NCBI says "too many requests" twice
      bf._thread_state.transient = True
      return 'er', {'pmcid': mapping['pmcid']}
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  assert downloader.download(workers=2) == {'ok': 3}
  assert tries['106'] == 3
  assert all(r['status'] == 'ok' for r in bf._read_jsonl(os.path.join(downloader.folder, 'articles', 'articles_*.jsonl')))


def test_articles_that_keep_hitting_rate_limits_are_left_for_the_next_run(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  def process(pmid, mapping, metadata=None):
    if pmid == '106':
      bf._thread_state.transient = True
      return 'er', {'pmcid': mapping['pmcid']}
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  assert downloader.download(workers=2, max_retries=2) == {'ok': 2}
  assert '106' not in downloader._done_pmids()


def test_failures_from_older_versions_are_tried_once_more_and_new_ones_are_final(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  w = bf._PartWriter(os.path.join(downloader.folder, 'articles'), 'articles', 100)
  w.write({'pmid': '106', 'pmcid': 'PMC6', 'status': 'er', 'record': None})   # written by 2.2.4 (may be a 429)
  w.write({'pmid': '108', 'pmcid': 'PMC8', 'status': 'er', 'record': None, 'reason': 'failed'})
  w.close()
  seen = []
  def process(pmid, mapping, metadata=None):
    seen.append(pmid)
    return ('er', {}) if pmid == '102' else ('ok', ok_record(mapping['pmcid']))
  downloader.crd._process_article = process
  assert downloader.download() == {'ok': 1, 'er': 2}           # 106 recovered; latest record of each article counts
  assert sorted(seen) == ['102', '106']
  seen.clear()
  downloader.download()
  assert seen == []                                            # new failures carry a reason and are final


def test_parallel_download_uses_the_limited_get_and_restores_it(downloader):
  downloader.collect_pmids()
  downloader.prefetch()
  original = bf._mc._http_get
  seen = []
  def process(pmid, mapping, metadata=None):
    seen.append(bf._mc._http_get is not original)
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  assert downloader.download(workers=3) == {'ok': 3}
  assert all(seen) and bf._mc._http_get is original


@pytest.mark.parametrize('raw, norm', [
  ('CC BY', 'CC BY'), ('CC BY-NC-ND', 'CC BY-NC-ND'), ('cc by-nc-sa 4.0', 'CC BY-NC-SA'),
  ('https://creativecommons.org/licenses/by-nc/4.0/', 'CC BY-NC'), ('CC0', 'CC0'),
  ('author_manuscript', 'author_manuscript'), ('other', None), ('', None), (None, None)])
def test_license_names_are_normalized(raw, norm):
  assert bf._normalize_license(raw) == norm


def test_only_clearly_excluded_licenses_are_skipped(downloader):
  ok = downloader._license_accepted
  assert ok('CC BY') and ok('CC BY-NC-SA 4.0') and ok('CC0')
  assert not ok('CC BY-NC-ND') and not ok('author_manuscript') and not ok('CC BY-ND')
  assert ok(None) and ok('some publisher license')        # unknown: downloaded and checked as before


def test_licenses_are_read_from_the_bucket_and_used_to_skip(downloader, monkeypatch):
  licenses = {'PMC2': 'CC BY', 'PMC6': 'CC BY-NC-ND', 'PMC8': None}
  class R:
    def __init__(self, code, data=None, text=''):
      self.status_code, self._data, self.text = code, data, text
    def json(self):
      return self._data
    def raise_for_status(self):
      pass
  def get(url, headers=None, timeout=None, params=None):
    if params is not None:   # the open-access listing
      return fake_bucket(['PMC2', 'PMC6', 'PMC8'])(url, params, headers, timeout)
    if 'PMC8.1/' in url:     # PMC8 only has a version 2
      return R(404)
    if 'prefix=PMC8.' in url:
      return R(200, text='<Prefix>PMC8.2/</Prefix>')
    pmcid = url.split('/')[-1].split('.')[0]
    return R(200, {'license_code': licenses[pmcid]} if licenses[pmcid] else {'is_manuscript': True})
  monkeypatch.setattr(bf.requests, 'get', get)
  downloader.collect_pmids()
  downloader.prefetch()
  assert downloader.check_licenses(workers=2) == {'PMC2': 'CC BY', 'PMC6': 'CC BY-NC-ND', 'PMC8': 'author_manuscript'}
  seen = []
  downloader.crd._process_article = lambda pmid, m, metadata=None: (seen.append(m['pmcid']) or ('ok', ok_record(m['pmcid'])))
  downloader.download()
  assert seen == ['PMC2']


def test_open_access_list_is_read_once_and_then_from_one_file(downloader, monkeypatch):
  monkeypatch.setattr(bf.requests, 'get', fake_bucket(['PMC2', 'PMC6', 'PMC8']))
  assert downloader.list_open_access() == {'PMC2', 'PMC6', 'PMC8'}
  combined = os.path.join(downloader.folder, 'open_access', 'all_pmcids.txt.gz')
  fresh = bf.BackfillDownloader.__new__(bf.BackfillDownloader)   # a new runtime: nothing in memory
  fresh.folder = downloader.folder
  if not os.path.exists(combined):
    fresh._open_access_ids()                                     # the first full read writes the combined file
  assert os.path.exists(combined)
  for path in glob.glob(os.path.join(downloader.folder, 'open_access', 'pmcids_*.txt')):
    os.remove(path)                                              # pages no longer needed
  fresh._open_access_cache = None
  assert fresh._open_access_ids() == {'PMC2', 'PMC6', 'PMC8'}
  opened = []
  monkeypatch.setattr(bf.gzip, 'open', lambda *a, **k: opened.append(a) or (_ for _ in ()).throw(AssertionError))
  assert fresh._open_access_ids() == {'PMC2', 'PMC6', 'PMC8'} and opened == []   # then from memory


def test_batched_writer_syncs_rarely_but_keeps_everything(tmp_path, monkeypatch):
  syncs = []
  monkeypatch.setattr(bf.os, 'fsync', lambda fd: syncs.append(fd))
  w = bf._PartWriter(str(tmp_path), 'licenses', 1000, sync_seconds=60)
  for i in range(500):
    w.write({'pmcid': f'PMC{i}', 'license': 'CC BY'})
  assert len(syncs) <= 1                                   # not once per line
  w.close()
  assert len(list(bf._read_jsonl(os.path.join(str(tmp_path), 'licenses_*.jsonl')))) == 500
  syncs.clear()
  w = bf._PartWriter(str(tmp_path), 'articles', 1000)      # default: every line, as before
  for i in range(5):
    w.write({'pmid': str(i)})
  assert len(syncs) >= 5
  w.close()


def make_archive(names):
  import io, tarfile
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for name in names:
      data = f'<collection><document><id>{name[3:]}</id></document></collection>'.encode()
      info = tarfile.TarInfo(name + '.xml')
      info.size = len(data)
      tar.addfile(info, io.BytesIO(data))
  return buf.getvalue()


def fake_bulk(archives, requested, break_after=None, support_range=True):
  """A fake NCBI server. break_after: cut every response after that many bytes (like a broken connection)."""
  import io, urllib3
  def get(url, stream=False, timeout=None, headers=None, params=None):
    if params is not None:                                   # the open-access listing
      return fake_bucket(['PMC2', 'PMC6', 'PMC8'])(url, params, headers, timeout)
    name = url.rsplit('/', 1)[-1]
    requested.append((name, (headers or {}).get('Range')))
    data = archives[name]
    start = 0
    rng = (headers or {}).get('Range')
    if rng and support_range:
      start = int(rng.split('=')[1].rstrip('-'))
    class Raw:
      def __init__(self, body):
        self.body, self.sent = io.BytesIO(body), 0
      def read(self, size=-1):
        if break_after is not None and self.sent >= break_after:
          raise urllib3.exceptions.ProtocolError('Connection broken: IncompleteRead')
        n = size if size and size > 0 else 1 << 30
        if break_after is not None:
          n = min(n, break_after - self.sent)
        chunk = self.body.read(n)
        self.sent += len(chunk)
        return chunk
    class R:
      def __init__(self):
        self.status_code = 206 if start else 200
        self.raw = Raw(data[start:])
        self.headers = {'Content-Length': str(len(data) - start)}
      def raise_for_status(self):
        pass
      def close(self):
        pass
    return R()
  return get


def test_bulk_archive_names():
  assert bf._bulk_archive('PMC2') == 'PMC000XXXXX_xml_ascii.tar.gz'
  assert bf._bulk_archive('PMC2999999') == 'PMC000XXXXX_xml_ascii.tar.gz'
  assert bf._bulk_archive('PMC3000000') == 'PMC030XXXXX_xml_ascii.tar.gz'
  assert bf._bulk_archive('PMC12008858') == 'PMC120XXXXX_xml_ascii.tar.gz'
  assert bf._bulk_archive('PMC13512345') == 'PMC135XXXXX_xml_ascii.tar.gz'


def test_bulk_keeps_only_candidates_and_does_not_read_finished_archives_again(downloader, monkeypatch):
  requested = []
  archive = make_archive(['PMC1', 'PMC2', 'PMC5', 'PMC6'])  # PMC8 is missing; PMC1 and PMC5 are not candidates
  monkeypatch.setattr(bf.requests, 'get', fake_bulk({'PMC000XXXXX_xml_ascii.tar.gz': archive}, requested))
  downloader.collect_pmids()
  downloader.prefetch()
  seen = []
  def process(pmid, mapping, metadata=None, bioc_xml=None):
    seen.append((mapping['pmcid'], bioc_xml))
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  assert downloader.download_from_bulk(workers=0) == {'ok': 2}
  assert sorted(p for p, _ in seen) == ['PMC2', 'PMC6']
  assert all(b'<id>' in xml for _, xml in seen)            # the archive's XML is passed on, not downloaded again
  records = list(bf._read_jsonl(os.path.join(downloader.folder, 'articles', 'articles_*.jsonl')))
  assert all(r['source'] == 'bulk' for r in records)
  requested.clear()
  downloader.download_from_bulk(workers=0)
  assert requested == []                                     # finished archive: not read again
  left = []
  downloader.crd._process_article = lambda pmid, m, metadata=None, bioc_xml=None: (left.append((m['pmcid'], bioc_xml)) or ('ok', ok_record(m['pmcid'])))
  downloader.download()                                      # the missing one comes from the API
  assert left == [('PMC8', None)]


def test_bulk_resumes_after_interruption_inside_an_archive(downloader, monkeypatch):
  requested = []
  archive = make_archive(['PMC2', 'PMC6', 'PMC8'])
  monkeypatch.setattr(bf.requests, 'get', fake_bulk({'PMC000XXXXX_xml_ascii.tar.gz': archive}, requested))
  downloader.collect_pmids()
  downloader.prefetch()
  def process(pmid, mapping, metadata=None, bioc_xml=None):
    if mapping['pmcid'] == 'PMC6':
      raise KeyboardInterrupt
    return 'ok', ok_record(mapping['pmcid'])
  downloader.crd._process_article = process
  with pytest.raises(KeyboardInterrupt):
    downloader.download_from_bulk(workers=0)
  assert downloader._done_pmids() == {'102'}                # PMC2 was saved before the stop
  seen = []
  downloader.crd._process_article = lambda pmid, m, metadata=None, bioc_xml=None: (seen.append(m['pmcid']) or ('ok', ok_record(m['pmcid'])))
  downloader.download_from_bulk(workers=0)
  assert sorted(seen) == ['PMC6', 'PMC8'] and len(requested) == 2   # same archive read again, PMC2 skipped


def test_bulk_text_processing_in_worker_processes(downloader, monkeypatch):
  requested = []
  archive = make_archive(['PMC2', 'PMC6', 'PMC8'])
  monkeypatch.setattr(bf.requests, 'get', fake_bulk({'PMC000XXXXX_xml_ascii.tar.gz': archive}, requested))
  downloader.collect_pmids()
  downloader.prefetch()
  stats = downloader.download_from_bulk(workers=2)           # the real processing code, in 2 processes
  assert sum(stats.values()) == 3                            # every article recorded (these tiny files have no cases)


def big_archive(n=400):
  import io, os as _os, tarfile
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for name in ['PMC2', 'PMC6', 'PMC8'] + [f'PMC{1000 + i}' for i in range(n)]:
      data = f'<collection><document><id>{name[3:]}</id></document></collection>'.encode() + _os.urandom(200)
      info = tarfile.TarInfo(name + '.xml')
      info.size = len(data)
      tar.addfile(info, io.BytesIO(data))
  return buf.getvalue()


@pytest.mark.parametrize('support_range', [True, False])
def test_broken_connection_continues_where_it_stopped(downloader, monkeypatch, support_range):
  requested = []
  archive = big_archive()
  cut = len(archive) // 4
  monkeypatch.setattr(bf.time, 'sleep', lambda s: None)
  monkeypatch.setattr(bf.requests, 'get', fake_bulk({'PMC000XXXXX_xml_ascii.tar.gz': archive}, requested,
                                                    break_after=cut, support_range=support_range))
  downloader.collect_pmids()
  downloader.prefetch()
  downloader.crd._process_article = lambda pmid, m, metadata=None, bioc_xml=None: ('ok', ok_record(m['pmcid']))
  if not support_range:   # every response breaks after `cut` bytes from its start, so skipping cannot get further
    with pytest.raises(Exception):
      downloader.download_from_bulk(workers=0)
    return
  assert downloader.download_from_bulk(workers=0) == {'ok': 3}
  ranges = [r for _, r in requested if r]
  assert len(ranges) >= 3 and ranges[0] == f'bytes={cut}-'  # each reconnect asks only for the rest of the file


def test_server_without_range_support_skips_what_was_read(monkeypatch):
  import io
  data = bytes(range(256)) * 100
  calls = []
  class R:
    def __init__(self, headers):
      calls.append(headers.get('Range'))
      self.status_code = 200                                 # ignores Range: sends the whole file
      self.raw = io.BytesIO(data)
      self.headers = {'Content-Length': str(len(data))}
      self.first = len(calls) == 1
    def raise_for_status(self):
      pass
    def close(self):
      pass
  responses = []
  def get(url, stream=False, timeout=None, headers=None):
    r = R(headers)
    if r.first:   # the first connection breaks after 1,000 bytes
      raw = r.raw
      class Broken:
        sent = 0
        def read(self, size=-1):
          if Broken.sent >= 1000:
            raise bf.urllib3.exceptions.ProtocolError('broken')
          chunk = raw.read(min(size if size > 0 else 1000, 1000 - Broken.sent))
          Broken.sent += len(chunk)
          return chunk
      r.raw = Broken()
    responses.append(r)
    return r
  monkeypatch.setattr(bf.requests, 'get', get)
  monkeypatch.setattr(bf.time, 'sleep', lambda s: None)
  stream = bf._ResumableStream('https://example.org/x.tar.gz')
  out = b''
  while True:
    chunk = stream.read(700)
    if not chunk:
      break
    out += chunk
  assert out == data and calls == [None, 'bytes=1000-']
