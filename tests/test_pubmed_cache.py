import datetime
import glob
import json
import os
from unittest import mock

import pytest

import multiversity.backfill as bf
import multiversity.pubmed_cache as pc

YEARS = {2005: ['101', '102', '103'], 2006: ['104', '105', '106', '107', '108']}
PMC = {'102': 'PMC2', '103': 'PMC3', '104': 'PMC_OLD', '106': 'PMC6', '108': 'PMC8'}   # PMC3 is not open access
LICENSES = {'PMC2': 'https://creativecommons.org/licenses/by/4.0/', 'PMC6': 'CC BY-NC-ND', 'PMC8': 'All rights reserved'}


class FakeId(str):
  def __new__(cls, value, id_type):
    obj = super().__new__(cls, value)
    obj.attributes = {'IdType': id_type}
    return obj


class FakeResponse:
  def __init__(self, text):
    self.text = text
  def raise_for_status(self):
    pass


@pytest.fixture
def world(tmp_path, monkeypatch):
  '''Fake PubMed and S3 that count every request.'''
  calls = {'search': 0, 'efetch': [], 'listing': 0, 'license': []}
  monkeypatch.setattr(bf, '_pubmed', mock.Mock(article_metadata=lambda art, m: {'pmcid': m['pmcid'], 'year': '2006'}))

  def efetch(db, id, rettype):
    calls['efetch'].extend(id.split(','))
    return id
  def read(handle):
    return {'PubmedArticle': [{'MedlineCitation': {'PMID': p}, 'PubmedData': {'ArticleIdList':
            [FakeId(p, 'pubmed')] + ([FakeId(PMC[p], 'pmc')] if p in PMC else [])}} for p in handle.split(',')]}
  def bucket(url, params, headers, timeout):
    calls['listing'] += 1
    body = ''.join(f'<CommonPrefixes><Prefix>{p}.1/</Prefix></CommonPrefixes>' for p in ['PMC2', 'PMC6', 'PMC8', 'PMC_OLD'])
    return FakeResponse(body + '<IsTruncated>false</IsTruncated>')
  monkeypatch.setattr(bf.Entrez, 'efetch', efetch)
  monkeypatch.setattr(bf.Entrez, 'read', read)
  monkeypatch.setattr(bf.requests, 'get', bucket)

  def make(run, previous=('PMC_OLD',), cache=True):
    d = bf.BackfillDownloader('me@example.org', 'KEY', str(tmp_path / run), 2005, 2006, previous_pmcids=set(previous),
                              batch_size=2, part_size=2, cache_folder=str(tmp_path / 'cache') if cache else None)
    def search():
      calls['search'] += 1
      return YEARS[int(d.crd.start_year)]
    d.crd._get_pmids = search
    def read_license(pmcid):
      calls['license'].append(pmcid)
      return {'pmcid': pmcid, 'license': LICENSES.get(pmcid)}
    d._read_license = read_license
    return d
  return make, calls, tmp_path


def statuses(d):
  return {r['pmid']: r['status'] for r in bf._read_jsonl(os.path.join(d.folder, 'prefetch', 'prefetch_*.jsonl'))}


def run_until_licenses(d):
  d.collect_pmids()
  d.prefetch()
  d.list_open_access()
  return d.check_licenses()


def test_a_second_run_asks_pubmed_and_pmc_nothing(world):
  make, calls, _ = world
  first = make('run1')
  run_until_licenses(first)
  assert calls['search'] == 2 and len(calls['efetch']) == 8 and calls['listing'] == 1
  assert sorted(calls['license']) == ['PMC2', 'PMC6', 'PMC8']

  for k in calls:
    calls[k] = 0 if isinstance(calls[k], int) else []
  second = make('run2')
  licenses = run_until_licenses(second)
  assert calls == {'search': 0, 'efetch': [], 'listing': 0, 'license': []}
  assert statuses(second) == statuses(first)
  assert licenses == LICENSES
  # the candidates from the cache carry their metadata, as if read from PubMed
  candidate = next(r for r in bf._read_jsonl(os.path.join(second.folder, 'prefetch', 'prefetch_*.jsonl')) if r['pmid'] == '106')
  assert candidate['metadata'] == {'pmcid': 'PMC6', 'year': '2006'} and candidate['id_mapping']['pmcid'] == 'PMC6'


def test_the_previous_version_of_each_run_decides_the_status(world):
  make, calls, _ = world
  run_until_licenses(make('run1'))
  calls['efetch'] = []
  later = make('run2', previous=('PMC_OLD', 'PMC6'))   # PMC6 is now in the dataset
  later.collect_pmids()
  later.prefetch()
  assert statuses(later)['106'] == 'in_previous' and calls['efetch'] == []
  # PMC_OLD left the dataset: it was cached without metadata, so only that record is read again
  again = make('run3', previous=())
  again.collect_pmids()
  again.prefetch()
  assert calls['efetch'] == ['104'] and statuses(again)['104'] == 'candidate'


def test_old_records_licenses_and_lists_are_read_again(world, monkeypatch):
  make, calls, _ = world
  run_until_licenses(make('run1'))
  for k in calls:
    calls[k] = 0 if isinstance(calls[k], int) else []
  monkeypatch.setattr(pc, '_today', lambda: datetime.date.today() + datetime.timedelta(days=400))
  later = make('run2')
  run_until_licenses(later)
  assert calls['search'] == 2                    # year lists older than 180 days
  assert len(calls['efetch']) == 8               # records older than 180 days
  assert calls['listing'] == 1                   # open-access list older than 30 days
  assert sorted(calls['license']) == ['PMC2', 'PMC6', 'PMC8']   # licenses older than 365 days


def test_recent_years_are_always_searched_again(world, monkeypatch):
  make, calls, tmp_path = world
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  this_year = datetime.date.today().year
  cache.save_year_pmids(this_year - 1, ['1'])
  cache.save_year_pmids(this_year - 2, ['2'])
  assert cache.year_pmids(this_year - 1) is None and cache.year_pmids(this_year - 2) == ['2']


def test_runs_without_cache_work_as_before(world):
  make, calls, _ = world
  d = make('plain', cache=False)
  run_until_licenses(d)
  assert len(calls['efetch']) == 8 and not os.path.exists(os.path.join(os.path.dirname(d.folder), 'cache'))


def test_add_run_fills_the_cache_from_an_earlier_run(world):
  make, calls, tmp_path = world
  run_until_licenses(make('old', cache=False))
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  counts = cache.add_run(str(tmp_path / 'old'))
  assert counts['years'] == 2 and counts['records'] == 8 and counts['licenses'] == 3 and counts['open_access_list']
  for k in calls:
    calls[k] = 0 if isinstance(calls[k], int) else []
  run_until_licenses(make('new'))
  assert calls == {'search': 0, 'efetch': [], 'listing': 0, 'license': []}


def test_prune_drops_metadata_of_licenses_that_are_not_useful(world):
  make, calls, tmp_path = world
  run_until_licenses(make('run1'))
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  result = cache.prune()
  assert result == {'records': 8, 'metadata_dropped': 2}        # PMC8 (all rights reserved) and PMC3 (not open access); PMC6 (ND) keeps it
  assert len(glob.glob(str(tmp_path / 'cache' / 'records' / 'records_*.jsonl'))) == 1
  records = {r['pmid']: r for r in pc._read_jsonl(str(tmp_path / 'cache' / 'records' / 'records_*.jsonl'))}
  assert 'metadata' not in records['108'] and records['108']['pmcid'] == 'PMC8'
  assert 'metadata' not in records['103'] and records['103']['pmcid'] == 'PMC3'
  assert 'metadata' in records['106'] and 'metadata' in records['102']   # ND, and CC BY written as a URL
  # a pruned record that is a candidate is read again when a run needs it
  calls['efetch'] = []
  d = make('run2')
  d.collect_pmids()
  d.prefetch()
  assert calls['efetch'] == ['103', '108']


def test_a_run_with_its_own_list_keeps_it_when_the_cache_is_added(world):
  make, calls, _ = world
  plain = make('run1', cache=False)
  plain.list_open_access()
  calls['listing'] = 0
  resumed = make('run1')   # the same run, now with a cache
  resumed._open_access_cache = None
  assert resumed.list_open_access() == {'PMC2', 'PMC6', 'PMC8'} and calls['listing'] == 0


def test_a_run_is_added_to_the_cache_only_once(world):
  make, calls, tmp_path = world
  run_until_licenses(make('old', cache=False))
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  cache.add_run(str(tmp_path / 'old'))
  files = len(glob.glob(str(tmp_path / 'cache' / 'records' / '*.jsonl')))
  assert cache.add_run(str(tmp_path / 'old'))['skipped'] and len(glob.glob(str(tmp_path / 'cache' / 'records' / '*.jsonl'))) == files
  assert cache.add_run(str(tmp_path / 'missing'))['skipped']


def test_add_run_copies_one_combined_file_not_the_pages(world):
  make, calls, tmp_path = world
  run_until_licenses(make('old', cache=False))
  source = tmp_path / 'old' / 'open_access'
  if (source / 'all_pmcids.txt.gz').exists():
    (source / 'all_pmcids.txt.gz').unlink()   # only the page files, as a run keeps them before its first full read
  for k in range(3):
    (source / f'pmcids_9{k:05d}.txt').write_text(f'PMC{900 + k}\n')
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  cache.add_run(str(tmp_path / 'old'))
  target = tmp_path / 'cache' / 'open_access'
  assert sorted(os.listdir(target)) == ['all_pmcids.txt.gz', 'state.json']
  assert {'PMC2', 'PMC6', 'PMC8', 'PMC900', 'PMC902'} <= cache._open_access_ids()


def test_a_half_copied_list_is_never_used(world):
  make, calls, tmp_path = world
  target = tmp_path / 'cache' / 'open_access'
  target.mkdir(parents=True)
  (target / 'state.json').write_text(json.dumps({'complete': True, 'pages': 5, 'listed_on': datetime.date.today().isoformat()}))
  (target / 'pmcids_000000.txt').write_text('PMC2\n')   # 1 of 5 pages, no combined file
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  assert cache._open_access_ids() is None
  folder = cache.open_access_folder()   # set aside, so a run makes or copies a whole one
  assert os.listdir(folder) == [] and os.path.exists(str(target) + '_previous')
  calls['listing'] = 0
  d = make('run1')
  assert d.list_open_access() == {'PMC2', 'PMC6', 'PMC8'} and calls['listing'] == 1


def test_a_whole_list_without_the_combined_file_is_kept(world):
  make, calls, tmp_path = world
  target = tmp_path / 'cache' / 'open_access'
  target.mkdir(parents=True)
  (target / 'state.json').write_text(json.dumps({'complete': True, 'pages': 2, 'listed_on': datetime.date.today().isoformat()}))
  (target / 'pmcids_000000.txt').write_text('PMC2\n')
  (target / 'pmcids_000001.txt').write_text('PMC6\n')
  cache = pc.PubMedCache(str(tmp_path / 'cache'))
  assert cache._open_access_ids() == {'PMC2', 'PMC6'}
  assert cache.open_access_folder() == str(target)
