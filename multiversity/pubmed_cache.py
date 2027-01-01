"""A cache shared by every backfill or update run, so that each run only asks PubMed and PMC for what is new.

It keeps, in one folder (e.g. on Google Drive):
- pmids/: the PubMed IDs found for each publication year. Reused for years at least two years old that were searched in
  the last `recheck_days`; the current and the previous year are always searched again.
- records/: one short line per PubMed ID with its PMC ID (or none) and, for articles with a PMC version, the PubMed
  metadata and ID mapping that the download needs. IDs without a PMC version are read again after `recheck_days`
  (they may get one); every record is read again after that time too, so metadata such as MeSH terms catches up.
- licenses/: the license of each PMC article, read again after `license_days`.
- open_access/: the list of PMC's open-access articles, made again after `open_access_days` (articles become open access).

`prune()` keeps the metadata only of articles in the open-access list with a license that could be used: CC BY,
BY-NC, BY-NC-SA and CC0 (MultiCaRe), BY-ND and BY-NC-ND (for a table of ND articles), and BY-SA. Other articles keep
only their short line, so that the cache stays small without forgetting what was checked.
`add_run(folder)` fills the cache from the folder of an earlier run.
"""
import datetime
import glob
import json
import os
import shutil
import tempfile
import time

# Licenses whose articles keep their metadata in prune(), as named by multiversity.backfill._normalize_license
KEEP_METADATA_LICENSES = {'CC BY', 'CC BY-NC', 'CC BY-NC-SA', 'CC0', 'CC BY-ND', 'CC BY-NC-ND', 'CC BY-SA'}


def _list_is_complete(folder):
  '''True if an open-access list folder holds a whole list: marked complete, and with its combined file or every page.
  A half-copied folder (state.json copied, pages missing) is not complete.'''
  state_path = os.path.join(folder, 'state.json')
  if not os.path.exists(state_path):
    return False
  try:
    state = json.load(open(state_path))
  except ValueError:
    return False
  if not state.get('complete'):
    return False
  if os.path.exists(os.path.join(folder, 'all_pmcids.txt.gz')):
    return True
  return len(glob.glob(os.path.join(folder, 'pmcids_*.txt'))) >= int(state.get('pages') or 0)


def _read_list(folder):
  '''The PMC IDs of an open-access list folder (its combined file, or its pages read in parallel).'''
  import gzip
  from concurrent.futures import ThreadPoolExecutor
  combined = os.path.join(folder, 'all_pmcids.txt.gz')
  if os.path.exists(combined):
    with gzip.open(combined, 'rt') as fh:
      return {line.strip() for line in fh if line.strip()}
  def read(path):
    with open(path) as fh:
      return [line.strip() for line in fh if line.strip()]
  ids = set()
  with ThreadPoolExecutor(32) as pool:   # Drive opens many small files faster in parallel
    for chunk in pool.map(read, sorted(glob.glob(os.path.join(folder, 'pmcids_*.txt')))):
      ids.update(chunk)
  return ids


def _today():
  return datetime.date.today()


def _age_days(date_string, today=None):
  try:
    return ((today or _today()) - datetime.date.fromisoformat(date_string)).days
  except (TypeError, ValueError):
    return 10 ** 6


def _read_jsonl(pattern):
  for path in sorted(glob.glob(pattern)):
    with open(path) as fh:
      for line in fh:
        line = line.strip()
        if line:
          try:
            yield json.loads(line)
          except json.JSONDecodeError:
            continue   # a line cut by an interruption


class PubMedCache:

  def __init__(self, folder, recheck_days=180, license_days=365, open_access_days=30):
    self.folder = folder
    self.recheck_days, self.license_days, self.open_access_days = recheck_days, license_days, open_access_days
    for sub in ('pmids', 'records', 'licenses'):
      os.makedirs(os.path.join(folder, sub), exist_ok=True)

  # ---------- Writing ----------

  def _append(self, sub, records):
    '''Appends lines to a new file of `sub` (one file per call, so that runs never write to the same file).'''
    records = list(records)
    if not records:
      return
    path = os.path.join(self.folder, sub, f'{sub}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}_{time.time_ns() % 10**9:09d}.jsonl')
    with open(path + '.tmp', 'w') as fh:
      fh.write(''.join(json.dumps(r) + '\n' for r in records))
    os.replace(path + '.tmp', path)

  # ---------- PubMed IDs per year ----------

  def _pmids_dates(self):
    path = os.path.join(self.folder, 'pmids', 'checked.json')
    return json.load(open(path)) if os.path.exists(path) else {}

  def year_pmids(self, year):
    '''The cached PubMed IDs of a year, or None if they must be searched again.'''
    if int(year) >= _today().year - 1:
      return None
    checked = self._pmids_dates().get(str(year))
    path = os.path.join(self.folder, 'pmids', f'{year}.json')
    if checked is None or _age_days(checked) > self.recheck_days or not os.path.exists(path):
      return None
    with open(path) as fh:
      return json.load(fh)

  def save_year_pmids(self, year, pmids, checked=None):
    path = os.path.join(self.folder, 'pmids', f'{year}.json')
    with open(path + '.tmp', 'w') as fh:
      json.dump(sorted(set(pmids), key=int), fh)
    os.replace(path + '.tmp', path)
    dates = self._pmids_dates()
    dates[str(year)] = checked or _today().isoformat()
    dates_path = os.path.join(self.folder, 'pmids', 'checked.json')
    with open(dates_path + '.tmp', 'w') as fh:
      json.dump(dates, fh)
    os.replace(dates_path + '.tmp', dates_path)

  # ---------- PubMed records ----------

  def _record_index(self):
    '''{pmid: (pmcid, checked, has_metadata)} for the latest record of each PubMed ID (no metadata kept in memory).'''
    index = {}
    for r in _read_jsonl(os.path.join(self.folder, 'records', 'records_*.jsonl')):
      old = index.get(r['pmid'])
      if old is None or r.get('checked', '') >= old[1]:
        index[r['pmid']] = (r.get('pmcid'), r.get('checked', ''), bool(r.get('metadata') and r.get('id_mapping')))
    return index

  def split_prefetch(self, pmids, previous_pmcids):
    '''(PubMed IDs to read from PubMed, prefetch lines made from the cache) for a run's pending IDs.'''
    index = self._record_index()
    to_fetch, lines, need_metadata = [], [], {}
    for pmid in pmids:
      cached = index.get(pmid)
      if cached is None or _age_days(cached[1]) > self.recheck_days:
        to_fetch.append(pmid)
        continue
      pmcid, _, has_metadata = cached
      if not pmcid:
        lines.append({'pmid': pmid, 'status': 'no_pmc'})
      elif pmcid in previous_pmcids:
        lines.append({'pmid': pmid, 'pmcid': pmcid, 'status': 'in_previous'})
      elif has_metadata:
        need_metadata[pmid] = pmcid
      else:
        to_fetch.append(pmid)   # a candidate now, but its metadata was not kept
    if need_metadata:
      found = {}
      for r in _read_jsonl(os.path.join(self.folder, 'records', 'records_*.jsonl')):
        if r['pmid'] in need_metadata and r.get('metadata') and r.get('id_mapping') and r.get('checked', '') >= found.get(r['pmid'], {}).get('checked', ''):
          found[r['pmid']] = r
      for pmid, pmcid in need_metadata.items():
        r = found.get(pmid)
        if r is None:
          to_fetch.append(pmid)
        else:
          lines.append({'pmid': pmid, 'pmcid': pmcid, 'status': 'candidate', 'id_mapping': r['id_mapping'], 'metadata': r['metadata']})
    return to_fetch, lines

  def add_prefetch_lines(self, lines, checked=None):
    '''Saves the records of prefetch lines (as written by BackfillDownloader.prefetch). IDs that PubMed did not return are not saved.'''
    checked = checked or _today().isoformat()
    records = []
    for line in lines:
      if line.get('status') == 'not_returned':
        continue
      record = {'pmid': line['pmid'], 'pmcid': line.get('pmcid'), 'checked': checked}
      if line.get('status') == 'candidate' and line.get('metadata'):
        record['id_mapping'], record['metadata'] = line.get('id_mapping'), line['metadata']
      records.append(record)
    self._append('records', records)

  # ---------- Licenses ----------

  def licenses(self):
    '''{pmcid: license} of the licenses read in the last `license_days`.'''
    out, dates = {}, {}
    for r in _read_jsonl(os.path.join(self.folder, 'licenses', 'licenses_*.jsonl')):
      if _age_days(r.get('checked')) <= self.license_days and r.get('checked', '') >= dates.get(r['pmcid'], ''):
        out[r['pmcid']], dates[r['pmcid']] = r.get('license'), r.get('checked', '')
    return out

  def add_licenses(self, records, checked=None):
    '''Saves license records ({'pmcid', 'license'}); records with an error are not saved, so they are read again.'''
    checked = checked or _today().isoformat()
    self._append('licenses', ({'pmcid': r['pmcid'], 'license': r.get('license'), 'checked': checked}
                              for r in records if not r.get('error')))

  # ---------- Open-access list ----------

  def open_access_folder(self):
    '''The folder of the open-access list. A complete list older than `open_access_days` is set aside, so that a new one is made.'''
    folder = os.path.join(self.folder, 'open_access')
    state_path = os.path.join(folder, 'state.json')
    if os.path.exists(state_path):
      state = json.load(open(state_path))
      half_copied = state.get('complete') and not _list_is_complete(folder)
      too_old = state.get('complete') and _age_days(state.get('listed_on')) > self.open_access_days
      if half_copied or too_old:
        old = folder + '_previous'
        shutil.rmtree(old, ignore_errors=True)
        os.replace(folder, old)
    os.makedirs(folder, exist_ok=True)
    return folder

  # ---------- Filling and cleaning ----------

  def add_run(self, run_folder, force=False):
    '''Fills the cache from the folder of an earlier run (its PubMed IDs, PubMed records and licenses, dated by their files).
    Its open-access list is copied too if the cache has none. A folder already added is skipped unless force=True.'''
    registry_path = os.path.join(self.folder, 'added_runs.json')
    registry = json.load(open(registry_path)) if os.path.exists(registry_path) else []
    key = os.path.abspath(run_folder)
    if key in registry and not force:
      print(f'{run_folder} was already added to the cache.')
      return {'years': 0, 'records': 0, 'licenses': 0, 'skipped': True}
    if not os.path.isdir(run_folder):
      print(f'{run_folder} does not exist; nothing added.')
      return {'years': 0, 'records': 0, 'licenses': 0, 'skipped': True}
    def file_date(path):
      return datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
    counts = {'years': 0, 'records': 0, 'licenses': 0}
    dates = self._pmids_dates()
    for path in glob.glob(os.path.join(run_folder, 'pmids', '*.json')):
      year = os.path.basename(path)[:-5]
      if year.isdigit() and file_date(path) > dates.get(year, ''):
        with open(path) as fh:
          self.save_year_pmids(year, json.load(fh), checked=file_date(path))
        counts['years'] += 1
    for path in sorted(glob.glob(os.path.join(run_folder, 'prefetch', 'prefetch_*.jsonl'))):
      lines = list(_read_jsonl(path))
      self.add_prefetch_lines(lines, checked=file_date(path))
      counts['records'] += sum(l.get('status') != 'not_returned' for l in lines)
    for path in sorted(glob.glob(os.path.join(run_folder, 'licenses', 'licenses_*.jsonl'))):
      lines = list(_read_jsonl(path))
      self.add_licenses(lines, checked=file_date(path))
      counts['licenses'] += sum(not l.get('error') for l in lines)
    source_oa, target_oa = os.path.join(run_folder, 'open_access'), os.path.join(self.folder, 'open_access')
    if _list_is_complete(source_oa) and not _list_is_complete(target_oa):
      # Only one combined file is copied (not thousands of page files, which Drive copies very slowly), and the list is
      # marked complete last, so that an interrupted copy is never taken for a whole list.
      import gzip
      state = json.load(open(os.path.join(source_oa, 'state.json')))
      ids = _read_list(source_oa)
      shutil.rmtree(target_oa, ignore_errors=True)
      os.makedirs(target_oa)
      local = os.path.join(tempfile.gettempdir(), f'all_pmcids_{os.getpid()}.txt.gz')
      with gzip.open(local, 'wt') as fh:
        fh.write('\n'.join(sorted(ids)))
      shutil.copyfile(local, os.path.join(target_oa, 'all_pmcids.txt.gz.tmp'))
      os.replace(os.path.join(target_oa, 'all_pmcids.txt.gz.tmp'), os.path.join(target_oa, 'all_pmcids.txt.gz'))
      os.remove(local)
      state['listed_on'] = state.get('listed_on') or file_date(os.path.join(source_oa, 'state.json'))
      with open(os.path.join(target_oa, 'state.json.tmp'), 'w') as fh:
        json.dump(state, fh)
      os.replace(os.path.join(target_oa, 'state.json.tmp'), os.path.join(target_oa, 'state.json'))
      counts['open_access_list'] = True
    with open(registry_path + '.tmp', 'w') as fh:
      json.dump(sorted(set(registry) | {key}), fh)
    os.replace(registry_path + '.tmp', registry_path)
    print(f"From {run_folder}: {counts['years']} years of PubMed IDs, {counts['records']:,} records, {counts['licenses']:,} licenses"
          + (', and the open-access list.' if counts.get('open_access_list') else '.'))
    return counts

  def _open_access_ids(self):
    '''The cache's open-access list, or None if it is not complete.'''
    folder = os.path.join(self.folder, 'open_access')
    return _read_list(folder) if _list_is_complete(folder) else None

  def prune(self):
    '''Rewrites the records with one line per PubMed ID (the latest). Metadata is kept only for articles in the open-access
    list (when the cache has a complete one) whose license is known and in KEEP_METADATA_LICENSES. The other articles keep
    their short line, so they are not read again before `recheck_days`; if one is needed later, its record is read again.'''
    from multiversity.backfill import _normalize_license
    licenses = self.licenses()
    open_access = self._open_access_ids()
    latest = {}
    for r in _read_jsonl(os.path.join(self.folder, 'records', 'records_*.jsonl')):
      if r['pmid'] not in latest or r.get('checked', '') >= latest[r['pmid']].get('checked', ''):
        latest[r['pmid']] = r
    dropped = 0
    for r in latest.values():
      if 'metadata' not in r:
        continue
      pmcid = r.get('pmcid')
      not_open = open_access is not None and pmcid not in open_access
      not_useful = pmcid in licenses and _normalize_license(licenses[pmcid]) not in KEEP_METADATA_LICENSES
      unknown = open_access is not None and pmcid in open_access and pmcid not in licenses
      if not_open or not_useful or unknown:
        r.pop('metadata', None)
        r.pop('id_mapping', None)
        dropped += 1
    old_files = glob.glob(os.path.join(self.folder, 'records', 'records_*.jsonl'))
    path = os.path.join(self.folder, 'records', 'records_pruned.jsonl')
    with open(path + '.tmp', 'w') as fh:
      fh.write(''.join(json.dumps(r) + '\n' for r in latest.values()))
    os.replace(path + '.tmp', path)   # the new file is complete before the old ones are removed
    for old in old_files:
      if os.path.abspath(old) != os.path.abspath(path):
        os.remove(old)
    print(f'{len(latest):,} PubMed IDs kept; metadata dropped for {dropped:,} articles (not open access, or a license that is not useful).')
    return {'records': len(latest), 'metadata_dropped': dropped}

  def stats(self):
    index = self._record_index()
    stats = {'records': len(index), 'with_pmc': sum(1 for v in index.values() if v[0]),
             'with_metadata': sum(1 for v in index.values() if v[2]), 'licenses': len(self.licenses()),
             'years': sorted(self._pmids_dates())}
    print(stats)
    return stats
