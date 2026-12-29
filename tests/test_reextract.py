"""The rules applied to a small, made-up published version: from its files to a new version that passes the release checks."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import multiversity.multicare_creator as mcc
from conftest import image_path, write_image, write_parquets
from multiversity import reextract
from multiversity.release_check import validate
from test_case_rules import CASE, DISCUSSION, TREATMENT, bioc

ONE = CASE[1][2]
GROUP = 'Twenty patients were included. Most patients were women, and the patients were 40 years old on average (Figures 1, 2 and 3).'
ARTICLES = {   # id: (title, texts, {case number: [(figure file, image type or None if it was lost)]})
  'PMC1000001': ('A rare mass', [ONE], {1: [('f1.jpg', 'radiology')]}),                                         # its case gets longer
  'PMC1000002': ('A mass', [ONE], {1: [('f1.jpg', 'radiology')]}),                                              # nothing to add
  'PMC1000003': ('A series', [GROUP], {1: [('f1.jpg', 'pathology'), ('f2.jpg', 'chart'), ('f3.jpg', 'pathology')]}),
  'PMC1000004': ('A series', [GROUP], {1: [('f1.jpg', 'chart')]}),                                              # a group without images
  'PMC1000005': ('A mass in a dog', ['A 4-year-old male Labrador retriever had a mass (Figure 1).'], {1: [('f1.jpg', 'radiology')]}),
  'PMC1000006': ('Two cases', ['A 4-year-old male cat had a mass (Figure 1).', 'A 30-year-old woman had a mass (Figure 2).'], {1: [('f1.jpg', 'radiology')], 2: [('f2.jpg', 'radiology')]}),
  'PMC1000007': ('Tea', ['Tea plants were grown (Figure 1).'], {1: [('f1.jpg', 'radiology')]}),
  'PMC1000008': ('Two masses', ['A 45-year-old man had a mass (Figure 1).', 'A 30-year-old woman had a mass (Figure 2).'], {1: [('10.1_x-fig1.jpg', None)], 2: [('f2.jpg', 'radiology')]}),
  'PMC1000009': ('A changed text', ['A 50-year-old man had pain (Figure 1).'], {1: [('f1.jpg', 'radiology')]}),  # PMC's text is different now
  'PMC2000001': ('Kept by hand', ['Rice plants were grown (Figure 1).'], {1: [('f1.jpg', 'radiology')]}),
}
TEXTS = {
  'PMC1000001': ('A rare mass', CASE + TREATMENT + DISCUSSION), 'PMC1000002': ('A mass', CASE + DISCUSSION),
  'PMC1000009': ('A changed text', CASE + TREATMENT), 'PMC3000001': ('Rare mass: a literature review', CASE + DISCUSSION),
}


def metadata(article, title, cases=1):
  return {'title': title, 'authors': ['A'], 'journal': 'J', 'journal_detail': '2024.', 'year': '2024', 'doi': '1', 'pmid': article[3:], 'pmcid': article, 'mesh_terms': [],
          'major_mesh_terms': [], 'keywords': ['k'], 'link': 'l', 'license': 'CC BY', 'case_amount': cases}


@pytest.fixture
def published(tmp_path):
  folder = tmp_path / 'published'
  folder.mkdir()
  articles, rows = [], []
  for a, (title, texts, figures) in ARTICLES.items():
    cases, images = [], []
    for n, text in enumerate(texts, 1):
      case = f'{a}_{n:02d}'
      cases.append({'case_id': case, 'case_text': text, 'age': 45, 'gender': 'Male'})
      images.append({'case_id': case, 'case_image_list': [{'caption': 'CT of the chest.', 'file': f, 'tag': 'F1', 'image_id': f'{case}_{f}', 'text_references': ['(Figure 1).']} for f, _ in figures[n]]})
      for f, kind in figures[n]:
        if kind:
          name = f'{a}_{f[:-4]}_undivided_1_1.webp'
          write_image(image_path(str(folder), name), 'webp')
          rows.append({'file_id': f'file_{len(rows):07d}', 'file': name, 'main_image': f'{case}_{f}', 'image_component': 'undivided', 'patient_id': case, 'license': 'CC BY',
                       'file_size': os.path.getsize(image_path(str(folder), name)), 'caption': 'CT of the chest.', 'case_substring': "['Figure 1']", 'image_type': kind, 'image_subtype': 'ct',
                       'radiology_region': 'thorax', 'radiology_region_granular': 'thorax', 'radiology_view': 'axial', 'ml_labels_for_supervised_classification': f"['{kind}']",
                       'gt_labels_for_semisupervised_classification': '[]', 'main_image_link': 'l'})
    articles.append({'article_id': a, 'article_metadata': metadata(a, title, len(texts)), 'abstract': 'x', 'cases': cases, 'case_images': images})
  articles[0]['article_metadata']['major_mesh_terms'] = articles[0]['article_metadata']['mesh_terms'] = ['Humans']
  write_parquets(str(folder), articles)
  pd.DataFrame(rows).to_csv(folder / 'captions_and_labels.csv', index=False)
  pd.DataFrame({'file': ['captions_and_labels.csv'], 'field': ['file_id']}).to_csv(folder / 'data_dictionary.csv', index=False)
  return str(folder)


@pytest.fixture
def backfill(tmp_path):
  """The backfill folder, with two articles that were left out: one with "review" in the title, and one that must not be read again."""
  folder = tmp_path / 'backfill'
  for sub in ('articles', 'prefetch'):
    (folder / sub).mkdir(parents=True)
  left_out = {'PMC3000001': 'Rare mass: a literature review', 'PMC3000002': 'Trees'}
  with open(folder / 'articles' / 'articles_00001.jsonl', 'w') as fh:
    fh.writelines(json.dumps({'pmid': a[3:], 'pmcid': a, 'status': 'empty', 'record': None}) + '\n' for a in left_out)
  with open(folder / 'prefetch' / 'prefetch_00001.jsonl', 'w') as fh:
    for a, title in left_out.items():
      m = dict(metadata(a, title), abstract='An abstract.')
      fh.write(json.dumps({'pmid': a[3:], 'pmcid': a, 'status': 'candidate', 'id_mapping': {'pmid': a[3:], 'pmcid': a}, 'metadata': m}) + '\n')
  return str(folder)


@pytest.fixture
def result(tmp_path, published, backfill, monkeypatch):
  monkeypatch.chdir(tmp_path)
  asked = []

  def bulk(self, workers=None):   # the bulk files, without the network
    _, candidates = self._remaining_candidates()
    asked.extend(sorted(c['pmcid'] for c in candidates))
    with open(os.path.join(self.folder, 'articles', 'articles_00001.jsonl'), 'w') as fh:
      for c in candidates:
        if c['pmcid'] in TEXTS:
          status, r = self.crd._process_article(c['pmid'], c['id_mapping'], metadata=c['metadata'], bioc_xml=bioc(*TEXTS[c['pmcid']]))
          fh.write(json.dumps({'pmid': c['pmid'], 'pmcid': c['pmcid'], 'status': status, 'record': r}) + '\n')
    return {}
  monkeypatch.setattr(reextract._Texts, 'download_from_bulk', bulk)

  def figures(self, img):
    os.makedirs('supplementary_files', exist_ok=True)
    paths = {}
    for f in img['image_dicts']:
      picture = np.full((400, 400, 3), 255, np.uint8)
      picture[60:340, 60:340] = np.random.default_rng(0).integers(0, 255, (280, 280, 3))
      paths[f['file_name']] = os.path.join('supplementary_files', f"{img['pmcid']}_{f['file_name']}")
      cv2.imwrite(paths[f['file_name']], picture)
    return paths
  monkeypatch.setattr(mcc.ImagePreprocessor, '_download_article_figures', figures)

  def classify(self, df_path=''):
    for column, value in {'image_type': 'radiology', 'image_subtype': 'ct', 'radiology_region': 'thorax', 'radiology_region_granular': 'thorax', 'radiology_view': 'axial'}.items():
      self.caption_df[column] = value
    self.caption_df['ml_labels_for_supervised_classification'] = [['radiology', 'ct']] * len(self.caption_df)
  monkeypatch.setattr(mcc.MulticareCreator, 'classify_medical_images', classify)

  work = str(tmp_path / 'work')
  new = lambda: reextract.ReExtraction('a@b.c', 'key', work, published, backfill)
  new().plan()
  removed = pd.read_csv(f'{work}/removed_articles.csv', dtype=str)
  removed.loc[removed['article'].str.contains('PMC2000001'), reextract.KEEP_COLUMN] = 'yes'
  removed.to_csv(f'{work}/removed_articles.csv', index=False)
  new().get_texts()
  new().decide()
  creator = mcc.MulticareCreator(email='a@b.c', api_key='key', outcome_directory=str(tmp_path / 'new'), image_data_split=2)
  creator.download_dataset(prebuilt_case_reports=f'{work}/new_figures.json')
  changes = new().merge(creator)
  return {'out': str(tmp_path / 'new'), 'work': work, 'asked': asked, 'changes': changes, 'published': published, 'removed': removed}


def read(folder, name):
  return {r['article_id']: r[{'metadata': 'article_metadata', 'abstracts': 'abstract'}.get(name, name)] for r in pq.read_table(f'{folder}/{name}.parquet').to_pylist()}


def test_new_version(result):
  out = result['out']
  # Only the articles that may improve are read again
  assert result['asked'] == ['PMC1000001', 'PMC1000002', 'PMC1000009', 'PMC3000001']
  # Removed: animals, no patient and the group without images; the one marked by hand stays
  assert set(result['removed']['article'].str.extract(r'(PMC\d+)')[0]) == {'PMC1000004', 'PMC1000005', 'PMC1000006', 'PMC1000007', 'PMC2000001'}
  assert result['changes']['removed_articles'] == ['PMC1000004', 'PMC1000005', 'PMC1000007']
  cases = read(out, 'cases')
  assert set(cases) == set(ARTICLES) - {'PMC1000004', 'PMC1000005', 'PMC1000007'} | {'PMC3000001'}
  assert 'The mass was removed (Figure 2).' in cases['PMC1000001'][0]['case_text']
  old = read(result['published'], 'cases')
  for same in ('PMC1000002', 'PMC1000008', 'PMC1000009', 'PMC2000001'):   # PMC1000009: PMC's text changed, so it is not touched
    assert cases[same] == old[same]
  assert cases['PMC1000003'] == [] and [c['case_id'] for c in cases['PMC1000006']] == ['PMC1000006_02']
  assert read(out, 'metadata')['PMC1000006']['case_amount'] == 1 and read(out, 'metadata')['PMC1000003']['case_amount'] == 0
  assert read(out, 'abstracts')['PMC3000001'] == 'An abstract.'

  df = pd.read_csv(f'{out}/captions_and_labels.csv')
  by_patient = df.groupby('patient_id')['file'].apply(list).to_dict()
  assert by_patient == {
    'PMC1000001_01': ['PMC1000001_f1_undivided_1_1.webp', 'PMC1000001_f2_undivided_1_1.webp'],          # the figure of the new section
    'PMC1000002_01': ['PMC1000002_f1_undivided_1_1.webp'],
    'PMC1000003_img01': ['PMC1000003_f1_undivided_1_1.webp'], 'PMC1000003_img02': ['PMC1000003_f3_undivided_1_1.webp'],
    'PMC1000006_02': ['PMC1000006_f2_undivided_1_1.webp'],
    'PMC1000008_01': ['PMC1000008_10.1_x-fig1_undivided_1_1.webp'], 'PMC1000008_02': ['PMC1000008_f2_undivided_1_1.webp'],   # the name with a dot
    'PMC1000009_01': ['PMC1000009_f1_undivided_1_1.webp'], 'PMC2000001_01': ['PMC2000001_f1_undivided_1_1.webp'],
    'PMC3000001_01': ['PMC3000001_f1_undivided_1_1.webp'],
  }
  assert df[df['patient_id'] == 'PMC1000003_img02']['main_image'].tolist() == ['PMC1000003_img_f3.jpg']


def test_new_version_passes_the_release_checks(result):
  failed = lambda changes: [(c, d) for s, c, d in validate(result['published'], result['out'], ['CC BY'], changes).rows if s == 'FAIL']
  assert failed(result['changes']) == []
  assert failed(None)                                                                                  # without the list of changes, they are errors
  fewer = dict(result['changes'], removed_articles=result['changes']['removed_articles'][1:])
  assert any('keeps every previous article' in c for c, _ in failed(fewer))
  summary = validate(result['published'], result['out'], ['CC BY'], result['changes']).summary
  assert summary['articles_removed'] == 3 and summary['articles_added'] == 1 and summary['images_added'] == 3 and summary['images_removed'] == 5
  assert summary['images_without_case'] == 2 and summary['changed_zips'] == ['PMC1', 'PMC3']


def test_every_step_can_run_again(result, published, backfill):
  again = reextract.ReExtraction('a@b.c', 'key', result['work'], published, backfill)
  again.plan(), again.get_texts(), again.decide()
  assert again.kept_by_hand() == {'PMC2000001'}
  plan = json.load(open(f"{result['work']}/plan.json"))
  json.dump(dict(plan, version=1, changes={}), open(f"{result['work']}/plan.json", 'w'))
  assert again.plan()['changes'] == plan['changes']             # a plan made with older rules is made again...
  assert again.kept_by_hand() == {'PMC2000001'}                 # ...and the marks are not lost
