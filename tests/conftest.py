"""Fake MultiCaRe folders with the layout and schema of the published version (3.0.1), for tests without network."""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

CAPTION_COLUMNS = ['file_id', 'file', 'main_image', 'image_component', 'patient_id', 'license', 'file_size', 'caption', 'case_substring',
                   'image_type', 'image_subtype', 'radiology_region', 'radiology_region_granular', 'radiology_view',
                   'ml_labels_for_supervised_classification', 'gt_labels_for_semisupervised_classification', 'main_image_link']


def image_path(root, file_name):
  return os.path.join(root, file_name[:4], file_name[:5], file_name)


def write_image(path, fmt, color=(200, 30, 30)):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  Image.new('RGB', (40, 30), color=color).save(path, fmt)


def article(pmcid, year):
  return {
    'article_id': pmcid,
    'article_metadata': {'title': f'Case {pmcid}', 'authors': ['A. Author'], 'journal': 'J', 'journal_detail': f'{year} Jan', 'year': str(year),
                         'doi': '10.1/x', 'pmid': '1', 'pmcid': pmcid, 'mesh_terms': ['Humans'], 'major_mesh_terms': [], 'keywords': ['case'],
                         'link': f'https://pmc/{pmcid}', 'license': 'CC BY', 'case_amount': 1},
    'abstract': 'Abstract.',
    'cases': [{'case_id': f'{pmcid}_01', 'case_text': 'A 40-year-old man.', 'age': 40, 'gender': 'Male'}],
    'case_images': [{'case_id': f'{pmcid}_01', 'case_image_list': [{'caption': 'cap', 'file': 'img.jpg', 'tag': 'F1', 'image_id': f'{pmcid}_01_img.jpg', 'text_references': ['Figure 1']}]}],
  }


def write_parquets(folder, articles):
  pq.write_table(pa.Table.from_pylist([{'article_id': a['article_id'], 'abstract': a['abstract']} for a in articles]), f'{folder}/abstracts.parquet')
  pq.write_table(pa.Table.from_pylist([{'article_id': a['article_id'], 'article_metadata': a['article_metadata']} for a in articles]), f'{folder}/metadata.parquet')
  pq.write_table(pa.Table.from_pylist([{'article_id': a['article_id'], 'cases': a['cases']} for a in articles]), f'{folder}/cases.parquet')
  pq.write_table(pa.Table.from_pylist([{'article_id': a['article_id'], 'case_images': a['case_images']} for a in articles]), f'{folder}/case_images.parquet')


def caption_row(i, pmcid, ext):
  name = f'{pmcid}_img-g001_undivided_1_1.{ext}'
  return {'file_id': f'file_{i:07d}', 'file': name, 'main_image': f'{pmcid}_01_img-g001.jpg', 'image_component': 'undivided',
          'patient_id': f'{pmcid}_01', 'license': 'CC BY', 'file_size': 0, 'caption': 'MRI of the head.', 'case_substring': "['Figure 1']",
          'image_type': 'radiology', 'image_subtype': 'mri', 'radiology_region': 'head', 'radiology_region_granular': 'head', 'radiology_view': 'axial',
          'ml_labels_for_supervised_classification': "['radiology', 'mri']", 'gt_labels_for_semisupervised_classification': '[]',
          'main_image_link': f'https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/bin/img-g001.jpg'}


PREVIOUS = [('PMC1234567', 2024), ('PMC2345678', 2025), ('PMC12345678', 2025)]


@pytest.fixture
def previous_version(tmp_path):
  """A previous version folder: four parquet files, the 17-column CSV, data dictionary, webp images in PMCn/PMCnm/."""
  folder = tmp_path / 'previous'
  folder.mkdir()
  write_parquets(folder, [article(p, y) for p, y in PREVIOUS])
  rows = []
  for i, (pmcid, _) in enumerate(PREVIOUS):
    row = caption_row(i, pmcid, 'webp')
    write_image(image_path(str(folder), row['file']), 'webp', color=(i * 40, 100, 100))
    row['file_size'] = os.path.getsize(image_path(str(folder), row['file']))
    rows.append(row)
  pd.DataFrame(rows, columns=CAPTION_COLUMNS).to_csv(folder / 'captions_and_labels.csv', index=False)
  pd.DataFrame({'file': 'captions_and_labels.csv', 'field': CAPTION_COLUMNS, 'explanation': 'x'}).to_csv(folder / 'data_dictionary.csv', index=False)
  for n in range(1, 10):
    (folder / f'PMC{n}').mkdir(exist_ok=True)
  return str(folder)
