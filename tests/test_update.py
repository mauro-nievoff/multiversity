import json
import os
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import multiversity.multicare_creator as mcc
from conftest import CAPTION_COLUMNS, PREVIOUS, article, caption_row, image_path, write_image, write_parquets


# ---------- PubMed search ----------

def make_downloader(start, end, year_amount):
  crd = object.__new__(mcc.CaseReportDownloader)
  crd.start_year, crd.end_year, crd.search_string = str(start), str(end), 'X'
  crd.queries = []
  crd._get_result_amount = lambda s, year, month=None, day=None: year_amount if month is None else 500
  crd._get_pmid_list = lambda s, date_string: (crd.queries.append(date_string) or [])
  return crd


def test_month_queries_are_built_fresh():
  crd = make_downloader(2025, 2025, 20000)
  crd._get_pmids()
  assert crd.queries == [f'2025/{m:02d}' for m in range(1, 13)]


def test_small_year_is_one_query():
  crd = make_downloader(2024, 2025, 100)
  crd._get_pmids()
  assert crd.queries == ['2024', '2025']


def test_day_queries_handle_leap_years():
  crd = object.__new__(mcc.CaseReportDownloader)
  crd.start_year = crd.end_year = '2024'
  crd.search_string = 'X'
  queries = []
  crd._get_result_amount = lambda s, year, month=None, day=None: 20000 if day is None and month in (None, '02') else 10
  crd._get_pmid_list = lambda s, date_string: (queries.append(date_string) or [])
  crd._get_pmids()
  feb = [q for q in queries if q.startswith('2024/02/')]
  assert feb == [f'2024/02/{d:02d}' for d in range(1, 30)]
  assert '2024/03' in queries


# ---------- Removing articles already in the previous version ----------

def test_duplicates_removed_from_parquet_files(tmp_path):
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder = str(tmp_path)
  mc.crd = mock.Mock(main_folder=str(tmp_path))
  def raw(pmcid):  # the shape of crd.dataset before it is split into parquet files
    a = article(pmcid, 2025)
    return {'article_id': pmcid, 'article_metadata': dict(a['article_metadata'], abstract='Abstract.'),
            'cases': [dict(a['cases'][0], case_image_list=[])]}
  mc.crd.dataset = [raw(p) for p in ['PMC1', 'PMC2', 'PMC3']]
  mc._filter_duplicated_case_reports(['PMC1', 'PMC2'])
  (tmp_path / 'images' / 'data_splits').mkdir(parents=True)
  mc._manage_dataset_files()
  assert [a['article_id'] for a in json.load(open(tmp_path / 'case_report_dataset.json'))] == ['PMC3']
  for name in ['cases', 'metadata', 'abstracts', 'case_images']:
    assert pq.read_table(tmp_path / f'{name}.parquet').column('article_id').to_pylist() == ['PMC3']


# ---------- Full update, with the download replaced by a stub ----------

NEW = [('PMC13000001', 2026), ('PMC13000002', 2026), ('PMC13000003', 2026)]


def fake_download(mc, include_duplicate=True):
  """What download_dataset leaves behind: new parquet files, new JPGs in PMCn/PMCnm/, and self.caption_df."""
  def _run(start_year, end_year, previous_pmcid_list, remove_temp_files, **kwargs):
    main = mc.main_folder
    mc.crd = mock.Mock(main_folder=main)
    downloaded = [article(p, y) for p, y in NEW] + ([article('PMC12345678', 2025)] if include_duplicate else [])
    write_parquets(main, downloaded)
    rows = []
    for i, (pmcid, _) in enumerate(NEW):
      row = caption_row(i, pmcid, 'jpg')
      path = image_path(main, row['file'])
      if pmcid == 'PMC13000003':
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, 'wb').write(b'not an image')
      else:
        write_image(path, 'jpeg', color=(10, 200, 10))
      row['file_size'] = os.path.getsize(path)
      row['file_path'] = path
      row['image_id'] = f'image_{i:06d}'
      row['case_substring'] = ['Figure 1']
      row['ml_labels_for_supervised_classification'] = [np.str_('radiology'), np.str_('ct')]
      row['gt_labels_for_semisupervised_classification'] = []
      rows.append(row)
    mc.caption_df = pd.DataFrame(rows)
    return True
  return _run


@pytest.fixture
def updated(tmp_path, previous_version):
  main = tmp_path / 'new'
  main.mkdir()
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder = str(main)
  mc.download_dataset = fake_download(mc)
  mc.update_dataset(previous_version_directory=previous_version)
  return mc, str(main), previous_version


def test_search_starts_one_year_back(updated):
  mc, _, _ = updated
  assert mc.start_year == '2024'  # newest previous article is from 2025


def test_captions_keep_the_published_columns(updated):
  _, main, prev = updated
  new_df = pd.read_csv(f'{main}/captions_and_labels.csv')
  assert list(new_df.columns) == CAPTION_COLUMNS


def test_previous_rows_and_ids_unchanged(updated):
  _, main, prev = updated
  old = pd.read_csv(f'{prev}/captions_and_labels.csv')
  new_df = pd.read_csv(f'{main}/captions_and_labels.csv')
  pd.testing.assert_frame_equal(new_df.iloc[:len(old)].reset_index(drop=True), old)
  assert new_df['file_id'].tolist()[len(old):] == ['file_0000003', 'file_0000004']
  assert new_df['file_id'].is_unique and new_df['file'].is_unique


def test_new_images_are_webp_with_real_sizes(updated):
  _, main, _ = updated
  new_df = pd.read_csv(f'{main}/captions_and_labels.csv').iloc[3:]
  for _, row in new_df.iterrows():
    assert row['file'].endswith('.webp')
    path = image_path(main, row['file'])
    assert os.path.getsize(path) == row['file_size']
    assert not os.path.exists(path.replace('.webp', '.jpg'))


def test_unreadable_new_image_left_out(updated):
  _, main, _ = updated
  files = pd.read_csv(f'{main}/captions_and_labels.csv')['file'].tolist()
  assert not any('PMC13000003' in f for f in files)
  folder = os.path.dirname(image_path(main, 'PMC13000003_img-g001_undivided_1_1.jpg'))
  assert not any('PMC13000003' in f for f in os.listdir(folder))


def test_previous_images_copied_byte_for_byte(updated):
  _, main, prev = updated
  for f in pd.read_csv(f'{prev}/captions_and_labels.csv')['file']:
    assert open(image_path(main, f), 'rb').read() == open(image_path(prev, f), 'rb').read()


def test_list_columns_are_plain_strings(updated):
  _, main, _ = updated
  raw = open(f'{main}/captions_and_labels.csv').read()
  assert 'np.str_' not in raw
  assert "['radiology', 'ct']" in raw


def test_parquet_files_keep_schema_and_have_no_duplicates(updated):
  _, main, prev = updated
  for name in ['abstracts', 'metadata', 'cases', 'case_images']:
    assert pq.read_schema(f'{main}/{name}.parquet').remove_metadata().equals(pq.read_schema(f'{prev}/{name}.parquet').remove_metadata())
    ids = pq.read_table(f'{main}/{name}.parquet').column('article_id').to_pylist()
    assert len(ids) == len(set(ids)) == len(PREVIOUS) + len(NEW)


def test_data_dictionary_carried_over(updated):
  _, main, _ = updated
  assert os.path.exists(f'{main}/data_dictionary.csv')


def test_missing_previous_image_stops_the_run(tmp_path, previous_version):
  os.remove(image_path(previous_version, 'PMC1234567_img-g001_undivided_1_1.webp'))
  main = tmp_path / 'new2'
  main.mkdir()
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder = str(main)
  mc.download_dataset = fake_download(mc)
  with pytest.raises(FileNotFoundError, match='were not found'):
    mc.update_dataset(previous_version_directory=previous_version)


@pytest.mark.parametrize('years, correction, expected', [
  ([2024, 2025], -1, '2024'),
  ([2025, 2026, 2027], 0, '2026'),        # a 2027 article in 2026 does not move the start to 2027
  ([2025, 2026, 2027], -1, '2025'),
  (['2026', '2027'], 0, '2026'),          # years as strings
])
def test_search_start_year_ignores_future_years(years, correction, expected):
  assert mcc._search_start_year(years, correction, current_year=2026) == expected
