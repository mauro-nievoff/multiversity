"""Applies the case rules (case_rules.py) to the articles of a published version, and adds the images it was missing.

The published version is changed as little as possible: an article only changes because of a rule, and every change is written
to a table with its reason. Everything goes to one folder (on Google Drive in Colab), so any step can be stopped and continued.

1. plan(): reads the published texts and decides, without downloading anything, which articles are about animals, about no patient
   or about a group. It writes removed_articles.csv, where articles can be marked to stay as they are.
2. get_texts(): gets the full texts of the articles that may improve, from NCBI's bulk files: articles with the case of one patient
   (their case may be incomplete) and articles left out before because of "review" or "study" in the title.
3. decide(): compares them with the published texts, and writes the figures to download and the new texts.
4. The images are downloaded, cropped and classified by MulticareCreator, as in any update.
5. merge(): builds the new version.
"""
import csv
import glob
import json
import os
import re
from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from multiversity.backfill import BackfillDownloader, _PartWriter, _read_jsonl
from multiversity.case_rules import GROUP_ID, animal_cases, whom_about

PARQUETS = ('abstracts', 'metadata', 'case_images', 'cases')
PLAN_VERSION = 2   # a plan made with older rules is made again (the articles marked to stay are kept)
KEEP_COLUMN = 'Keep as it is? (yes)'
_LINK = 'https://pmc.ncbi.nlm.nih.gov/articles/'


def _rows(folder, name, columns=None, batch_size=5000):
  for batch in pq.ParquetFile(os.path.join(folder, f'{name}.parquet')).iter_batches(batch_size=batch_size, columns=columns):
    yield from batch.to_pylist()


def _write_json(path, value):
  with open(path + '.tmp', 'w') as fh:
    json.dump(value, fh)
  os.replace(path + '.tmp', path)


def _pmcid(patient_id):
  return patient_id.split('_')[0]


def _stem_has_dot(file_name):
  return '.' in file_name.rsplit('.', 1)[0]


def has_review_title(title):
  """Titles that made an article be left out before the rule changed."""
  title = (title or '').lower()
  return ('review' in title or 'study' in title) and 'case' not in title


class _Texts(BackfillDownloader):
  """The downloader of the backfill, for a list of articles that is already known (they were open access before)."""

  def _remaining_candidates(self, open_access_only=True):
    return super()._remaining_candidates(open_access_only=False)


class ReExtraction:

  def __init__(self, email, api_key, folder, previous, backfill_folder=None):
    """folder: where every result is written. previous: folder with the files of the published version.
    backfill_folder: folder of the backfill, which lists the articles left out before (optional)."""
    self.folder, self.previous, self.backfill_folder = folder, previous, backfill_folder
    os.makedirs(folder, exist_ok=True)
    self.texts = _Texts(email, api_key, folder, 2005, 2025)

  def _path(self, name):
    return os.path.join(self.folder, name)

  def _previous_images(self):
    return pd.read_csv(os.path.join(self.previous, 'captions_and_labels.csv'), usecols=['file', 'main_image', 'patient_id', 'image_type'], low_memory=False)

  # ---------- 1. What changes because of the published text ----------

  def plan(self):
    """Applies the rules to the published texts. Returns the plan: {article_id: {'action', 'cases'}} for the articles that change,
    and the list of articles whose case may be incomplete."""
    path = self._path('plan.json')
    if os.path.exists(path):
      plan = json.load(open(path))
      if plan.get('version', 1) == PLAN_VERSION:
        return plan
      print('The rules changed since the last time: applying them again.')
    images = self._previous_images()
    pmcids = images['patient_id'].map(_pmcid)
    not_charts = pmcids[images['image_type'] != 'chart'].value_counts().to_dict()
    total = pmcids.value_counts().to_dict()
    per_case = images['patient_id'].value_counts().to_dict()
    with_rows = set(images['main_image'])
    pending = Counter()  # figures lost because of the dot in their name: they may give images to a group article
    for row in _rows(self.previous, 'case_images'):
      pending[row['article_id']] = sum(_stem_has_dot(f['file']) and f['image_id'] not in with_rows for c in row['case_images'] or [] for f in c['case_image_list'] or [])
    info = {r['article_id']: (r['article_metadata'].get('title') or '', r['article_metadata'].get('mesh_terms') or []) for r in _rows(self.previous, 'metadata')}

    changes, single, removed = {}, [], []
    for row in _rows(self.previous, 'cases'):
      article, cases = row['article_id'], row['cases'] or []
      title, mesh = info.get(article, ('', []))
      animals = [c['case_id'] for c, animal in zip(cases, animal_cases([c['case_text'] or '' for c in cases], title, mesh)) if animal]
      action = lost = None
      if animals:
        action, lost = ('animal', total.get(article, 0)) if len(animals) == len(cases) else ('some animal cases', sum(per_case.get(c, 0) for c in animals))
        changes[article] = {'action': action, 'cases': animals}
      elif len(cases) == 1:
        about = whom_about(cases[0]['case_text'] or '')
        if about == 'one patient':
          single.append(article)
        elif about == 'no patient':
          action, lost = 'no patient', total.get(article, 0)
          changes[article] = {'action': action, 'cases': [cases[0]['case_id']]}
        else:
          changes[article] = {'action': 'group', 'cases': [cases[0]['case_id']]}
          if not not_charts.get(article) and not pending[article]:
            action, lost = 'group of patients, without images', total.get(article, 0)
      if action:
        removed.append({'article': f'{_LINK}{article}/', 'title': title, 'reason': action, 'images removed': lost, 'text': (cases[0]['case_text'] or '')[:500], KEEP_COLUMN: ''})
    marked = self.kept_by_hand()  # never lose the marks
    for r in removed:
      if r['article'].split('/')[-2] in marked:
        r[KEEP_COLUMN] = 'yes'
    pd.DataFrame(removed, columns=['article', 'title', 'reason', 'images removed', 'text', KEEP_COLUMN]).sort_values(['reason', 'images removed'], ascending=[True, False]).to_csv(self._path('removed_articles.csv'), index=False)
    plan = {'version': PLAN_VERSION, 'changes': changes, 'single': single}
    _write_json(path, plan)
    print('Changes from the published texts: ' + ', '.join(f'{k} {v:,}' for k, v in Counter(c['action'] for c in changes.values()).most_common()))
    print(f'Articles with the case of one patient, which may be incomplete: {len(single):,}')
    return plan

  def kept_by_hand(self):
    """Articles marked "yes" in removed_articles.csv."""
    path = self._path('removed_articles.csv')
    if not os.path.exists(path):
      return set()
    df = pd.read_csv(path, dtype=str).fillna('')
    marked = df[df[KEEP_COLUMN].str.strip().str.lower().isin(['yes', 'y', 'si', 'sí', 'x'])]
    return set(marked['article'].str.extract(r'(PMC\d+)')[0].dropna())

  # ---------- 2. Full texts ----------

  def _write_candidates(self):
    folder = self._path('prefetch')
    if os.path.exists(self._path('candidates.json')):
      return json.load(open(self._path('candidates.json')))
    for old in glob.glob(os.path.join(folder, 'prefetch_*.jsonl')):  # an interrupted list
      os.remove(old)
    single, counts = set(self.plan()['single']), Counter()
    writer = _PartWriter(folder, 'prefetch', 20000, sync_seconds=30)

    def add(metadata, mapping, kind):
      counts[kind] += 1
      pmid = str(metadata.get('pmid') or metadata['pmcid'])
      writer.write({'pmid': pmid, 'pmcid': metadata['pmcid'], 'status': 'candidate', 'id_mapping': mapping, 'metadata': metadata})
    abstracts = {r['article_id']: r['abstract'] for r in _rows(self.previous, 'abstracts') if r['article_id'] in single}
    published = set()
    for r in _rows(self.previous, 'metadata'):
      published.add(r['article_id'])
      if r['article_id'] in single:
        m = dict(r['article_metadata'], abstract=abstracts.get(r['article_id']), pmcid=r['article_id'])
        add(m, {k: m.get(k) for k in ('pmid', 'pmcid', 'doi')}, 'published')
    if self.backfill_folder:
      empty = {r['pmcid'] for r in self._statuses() if r['status'] == 'empty'} - published
      for r in _read_jsonl(os.path.join(self.backfill_folder, 'prefetch', 'prefetch_*.jsonl')):
        if r.get('pmcid') in empty and r.get('metadata') and has_review_title(r['metadata'].get('title')):
          empty.discard(r['pmcid'])
          add(r['metadata'], r['id_mapping'], 'review or study')
    writer.close()
    _write_json(self._path('candidates.json'), dict(counts))
    return dict(counts)

  def _statuses(self):
    for path in sorted(glob.glob(os.path.join(self.backfill_folder, 'articles', 'articles_*.jsonl'))):
      with open(path) as fh:
        for line in fh:
          if '"empty"' in line[:300]:  # the other lines hold whole articles and are not needed
            try:
              yield json.loads(line)
            except json.JSONDecodeError:
              continue

  def get_texts(self, workers=None):
    """Gets the texts from NCBI's bulk files (see BackfillDownloader.download_from_bulk). Articles that are not there keep their published text."""
    if os.path.exists(self._path('texts_done.json')):
      print('The texts are complete:', json.load(open(self._path('texts_done.json'))))
      return
    print('Articles to read again:', self._write_candidates())
    stats = self.texts.download_from_bulk(workers=workers)
    _write_json(self._path('texts_done.json'), stats)

  # ---------- 3. What to change ----------

  def decide(self):
    """Writes new_texts.jsonl (articles with a longer case, and articles that are new in MultiCaRe), new_figures.json (what MulticareCreator
    has to download) and changed_cases.csv (to look through)."""
    if os.path.exists(self._path('decided.json')):
      summary = json.load(open(self._path('decided.json')))
      print(json.dumps(summary, indent=2))
      return summary
    plan = self.plan()
    single, changes = set(plan['single']), plan['changes']
    old_text = {r['article_id']: r['cases'][0]['case_text'] or '' for r in _rows(self.previous, 'cases') if r['article_id'] in single}
    with_rows = set(self._previous_images()['main_image'])
    old_figures, dots = {}, {}
    for r in _rows(self.previous, 'case_images'):
      figures = [f for c in r['case_images'] or [] for f in c['case_image_list'] or []]
      if r['article_id'] in single:
        old_figures[r['article_id']] = {f['file'] for f in figures}
      if any(_stem_has_dot(f['file']) and f['image_id'] not in with_rows for f in figures):
        dots[r['article_id']] = r['case_images']

    lines = lambda t: [re.sub(r'\s+', ' ', l).strip() for l in t.split('\n') if l.strip()]
    counts, table, to_download, seen = Counter(), [], {}, set()
    with open(self._path('new_texts.jsonl.tmp'), 'w') as out:
      for r in _read_jsonl(self._path('articles/articles_*.jsonl')):
        article, record = r['pmcid'], r.get('record')
        if article in seen:
          continue
        seen.add(article)
        if article not in single:
          if r['status'] == 'ok':
            counts['new articles'] += 1
            out.write(json.dumps({'kind': 'new', 'record': record}) + '\n')
            to_download[article] = record
            for c in record['cases']:
              table.append({'article': f'{_LINK}{article}/', 'change': 'new article', 'words before': 0, 'words now': len(c['case_text'].split()), 'new figures': len(c['case_image_list']), 'text added': c['case_text'][:3000]})
          continue
        if r['status'] != 'ok' or len(record['cases']) != 1 or record['cases'][0].get('about_group'):
          counts['kept as published: the extraction is different now'] += 1
          continue
        before, now = lines(old_text[article]), lines(record['cases'][0]['case_text'])
        if before == now:
          counts['same text'] += 1
          continue
        if not set(before) <= set(now):  # it does not only add text: PMC's file changed, so the published text stays
          counts['kept as published: the text changed in PMC'] += 1
          continue
        counts['longer cases'] += 1
        case = record['cases'][0]
        new = [f for f in case['case_image_list'] if f['file'] not in old_figures.get(article, set())]
        out.write(json.dumps({'kind': 'longer', 'record': record}) + '\n')
        if new:
          to_download[article] = dict(record, cases=[dict(case, case_image_list=new)])
        added = [l for l in now if l not in set(before)]
        table.append({'article': f'{_LINK}{article}/', 'change': 'longer case', 'words before': len(' '.join(before).split()), 'words now': len(' '.join(now).split()), 'new figures': len(new), 'text added': '\n'.join(added)[:3000]})
    os.replace(self._path('new_texts.jsonl.tmp'), self._path('new_texts.jsonl'))
    counts['kept as published: not in the bulk files'] = len(single - seen)

    # Figures with a dot in their name, lost by a bug until 2.4.5
    wanted = {a for a in dots if changes.get(a, {}).get('action') not in ('animal', 'no patient')}
    metadata = {r['article_id']: r['article_metadata'] for r in _rows(self.previous, 'metadata') if r['article_id'] in wanted}
    for article in sorted(wanted):
      change = changes.get(article, {'action': None, 'cases': []})
      record = to_download.setdefault(article, {'article_id': article, 'article_metadata': dict(metadata[article], abstract=None), 'cases': []})
      for c in dots[article]:
        lost = [f for f in c['case_image_list'] or [] if _stem_has_dot(f['file']) and f['image_id'] not in with_rows]
        if not lost or (change['action'] == 'some animal cases' and c['case_id'] in change['cases']):
          continue
        counts['figures with a dot in the name'] += len(lost)
        case_id = c['case_id']
        if change['action'] == 'group':
          case_id = f'{article}_{GROUP_ID}'
          lost = [dict(f, image_id=f"{case_id}_{f['file']}", text_references=[]) for f in lost]
        same = next((x for x in record['cases'] if x['case_id'] == case_id), None)
        if same is None:
          record['cases'].append({'case_id': case_id, 'case_text': '', 'case_image_list': lost, **({'about_group': True} if change['action'] == 'group' else {})})
        else:
          same['case_image_list'] = same['case_image_list'] + lost
    records = [r for r in to_download.values() if any(c['case_image_list'] for c in r['cases'])]
    counts['figures to download'] = sum(len(c['case_image_list']) for r in records for c in r['cases'])
    _write_json(self._path('new_figures.json'), records)
    pd.DataFrame(table, columns=['article', 'change', 'words before', 'words now', 'new figures', 'text added']).to_csv(self._path('changed_cases.csv'), index=False)
    _write_json(self._path('decided.json'), dict(counts))
    print(json.dumps(dict(counts), indent=2))
    return dict(counts)

  # ---------- 5. The new version ----------

  def merge(self, creator):
    """Builds the new version in creator.main_folder, from the published version (with its images unzipped) and the new images, which
    creator.download_dataset() left there. Returns the changes, which release_check needs."""
    out = creator.main_folder
    creator.previous_version_directory = self.previous
    kept = self.kept_by_hand()
    changes = {a: c for a, c in self.plan()['changes'].items() if a not in kept}
    drop_article = {a for a, c in changes.items() if c['action'] in ('animal', 'no patient')}
    drop_case = {x for c in changes.values() if c['action'] == 'some animal cases' for x in c['cases']}
    group = {a for a, c in changes.items() if c['action'] == 'group'}

    # Images: published rows keep their file_id
    old = pd.read_csv(os.path.join(self.previous, 'captions_and_labels.csv'), low_memory=False)
    pmcids = old['patient_id'].map(_pmcid)
    in_group = pmcids.isin(group)
    gone = pmcids.isin(drop_article) | old['patient_id'].isin(drop_case) | (in_group & (old['image_type'] == 'chart'))
    rows = old[~gone].copy()
    new = creator.caption_df.copy()
    new_pmcids = new['patient_id'].map(_pmcid)
    new = new[~new['file'].isin(set(old['file'])) & ~new['file'].map(lambda f: os.path.splitext(f)[0] + '.webp').isin(set(old['file']))
              & ~new_pmcids.isin(drop_article | (kept & set(self.plan()['changes'])))].reset_index(drop=True)
    creator._prepare_image_folders()
    print(f'Copying {len(rows):,} published images ({int(gone.sum()):,} are left out).')
    missing = creator._copy_previous_images(rows)
    if missing:
      raise FileNotFoundError(f'{len(missing)} published images were not found in {self.previous}, e.g. {missing[:3]}.')
    print(f'Converting {len(new):,} new images to webp.')
    new, unreadable = creator._convert_new_images(new)
    if unreadable:
      print(f'{len(unreadable)} new images could not be read and were left out, e.g. {unreadable[:3]}')
    first = int(old['file_id'].str.replace('file_', '', regex=False).astype(int).max()) + 1
    new['file_id'] = [f'file_{i:07d}' for i in range(first, first + len(new))]
    lacking = [c for c in old.columns if c not in new.columns]
    if lacking and len(new):
      raise ValueError(f'The new images lack these columns: {lacking}')
    new = new.reindex(columns=list(old.columns))
    for c in old.columns:
      if pd.api.types.is_integer_dtype(old[c]) and new[c].notna().all():
        new[c] = new[c].astype(old[c].dtype)
    for c in ('case_substring', 'ml_labels_for_supervised_classification', 'gt_labels_for_semisupervised_classification'):
      if c in new:
        new[c] = new[c].map(creator._list_to_string)
    rows = pd.concat([rows, new], ignore_index=True)
    in_group = rows['patient_id'].map(_pmcid).isin(group)
    numbers = rows[in_group].groupby(rows['patient_id'].map(_pmcid)).cumcount() + 1
    names = rows.loc[in_group, 'patient_id'].map(_pmcid)
    rows.loc[in_group, 'main_image'] = [f"{p}_{GROUP_ID}_{m.split('_', 2)[2]}" for p, m in zip(names, rows.loc[in_group, 'main_image'])]
    rows.loc[in_group, 'case_substring'] = '[]'  # their text is not in the dataset
    rows.loc[in_group, 'patient_id'] = names + '_' + GROUP_ID + numbers.map('{:02d}'.format)
    rows.to_csv(os.path.join(out, 'captions_and_labels.csv'), index=False)
    drop_article |= group - set(rows['patient_id'].map(_pmcid))  # group articles without images

    # Texts
    longer, added = {}, []
    for r in _read_jsonl(self._path('new_texts.jsonl')):
      (longer.__setitem__(r['record']['article_id'], r['record']) if r['kind'] == 'longer' else added.append(r['record']))
    count = Counter()

    def changed(name, row):
      article = row['article_id']
      if article in longer:
        record = longer[article]
        if name == 'cases':
          return {'article_id': article, 'cases': [{k: v for k, v in c.items() if k != 'case_image_list'} for c in record['cases']]}
        if name == 'case_images':
          return {'article_id': article, 'case_images': [{'case_id': c['case_id'], 'case_image_list': c['case_image_list']} for c in record['cases']]}
      elif article in group:
        if name == 'cases':
          return {'article_id': article, 'cases': []}
        if name == 'case_images':
          figures = [dict(f, image_id=f"{article}_{GROUP_ID}_{f['file']}", text_references=[]) for c in row['case_images'] or [] for f in c['case_image_list'] or []]
          return {'article_id': article, 'case_images': [{'case_id': f'{article}_{GROUP_ID}', 'case_image_list': figures}]}
        if name == 'metadata':
          return {'article_id': article, 'article_metadata': dict(row['article_metadata'], case_amount=0)}
      elif changes.get(article, {}).get('action') == 'some animal cases':
        if name in ('cases', 'case_images'):
          return {'article_id': article, name: [c for c in row[name] if c['case_id'] not in drop_case]}
        if name == 'metadata':
          m = row['article_metadata']
          return {'article_id': article, 'article_metadata': dict(m, case_amount=(m.get('case_amount') or len(changes[article]['cases'])) - len(changes[article]['cases']))}
      return row

    for name in PARQUETS:
      schema = pq.read_schema(os.path.join(self.previous, f'{name}.parquet')).remove_metadata()
      path = os.path.join(out, f'{name}.parquet')
      with pq.ParquetWriter(path + '.tmp', schema) as writer:
        block = []
        for row in _rows(self.previous, name):
          if row['article_id'] not in drop_article:
            block.append(changed(name, row))
          if len(block) >= 20000:
            writer.write_table(pa.Table.from_pylist(block, schema=schema))
            block = []
        for r in added:
          block.append({'abstracts': lambda: {'article_id': r['article_id'], 'abstract': r['article_metadata'].get('abstract')},
                        'metadata': lambda: {'article_id': r['article_id'], 'article_metadata': r['article_metadata']},
                        'cases': lambda: {'article_id': r['article_id'], 'cases': [{k: v for k, v in c.items() if k != 'case_image_list'} for c in r['cases'] if not c.get('about_group')]},
                        'case_images': lambda: {'article_id': r['article_id'], 'case_images': [{'case_id': c['case_id'], 'case_image_list': c['case_image_list']} for c in r['cases']]}}[name]())
        if block:
          writer.write_table(pa.Table.from_pylist(block, schema=schema))
      os.replace(path + '.tmp', path)
    if os.path.exists(os.path.join(self.previous, 'data_dictionary.csv')):
      with open(os.path.join(self.previous, 'data_dictionary.csv'), 'rb') as src, open(os.path.join(out, 'data_dictionary.csv'), 'wb') as dst:
        dst.write(src.read())
    creator.caption_df = rows
    result = {'removed_articles': sorted(drop_article), 'changed_articles': sorted((group - drop_article) | set(longer) | {_pmcid(c) for c in drop_case}),
              'removed_files': sorted(old.loc[gone, 'file'])}
    _write_json(os.path.join(out, 'changes.json'), result)
    count.update(longer=len(longer), added=len(added))
    print(f"New version: {len(drop_article):,} articles removed, {count['longer']:,} cases completed, {len(group - drop_article):,} group articles, {count['added']:,} new articles, {len(rows):,} images ({len(new):,} new).")
    return result
