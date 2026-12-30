import pandas as pd
import pytest

from multiversity.multicare_dataset import MedicalDatasetCreator

# case id -> number of images (PMC4_01 has no image)
IMAGES = {'PMC1_01': 3, 'PMC2_01': 1, 'PMC3_01': 2, 'PMC4_01': 0, 'PMC5_01': 1, 'PMC5_02': 2}


def make_creator(tmp_path):
  mdc = MedicalDatasetCreator.__new__(MedicalDatasetCreator)
  mdc.directory = str(tmp_path)
  pmcids = sorted({c.split('_')[0] for c in IMAGES})
  mdc.full_metadata = pd.DataFrame({'article_metadata': [
    {'pmcid': p, 'year': 2026, 'license': 'CC BY', 'keywords': None, 'mesh_terms': None, 'major_mesh_terms': None,
     'doi': '', 'pmid': '', 'title': '', 'authors': [], 'journal': '', 'journal_detail': '', 'link': ''} for p in pmcids]})
  mdc.full_cases = pd.DataFrame({'cases': [
    [{'case_id': c, 'case_text': 'Text.', 'age': 40, 'gender': 'Female'} for c in IMAGES if c.startswith(p + '_')] for p in pmcids]})
  files = [(c, f'{c.split("_")[0]}_{c.split("_")[1]}_{i}.webp') for c, n in IMAGES.items() for i in range(n)]
  mdc.full_image_metadata_df = pd.DataFrame({
    'file': [f for _, f in files], 'patient_id': [c for c, _ in files], 'caption': ['CT'] * len(files),
    'gt_labels_for_semisupervised_classification': [['ct']] * len(files),
    'ml_labels_for_supervised_classification': [['radiology']] * len(files)})
  return mdc


def run(mdc, name, dataset_type, max_images):
  try:
    mdc.create_dataset(name, [{'field': 'min_year', 'string_list': ['2026']}], dataset_type=dataset_type, max_images=max_images)
  except Exception:
    pass   # steps after choosing the cases need the full dataset; only the choice is tested here
  cases = {c['case_id'] for c in mdc.filtered_cases}
  articles = {m['pmcid'] for m in mdc.filtered_metadata}
  images = mdc.filtered_image_metadata_df
  return cases, articles, images


@pytest.mark.parametrize('dataset_type', ['multimodal', 'case_series'])
@pytest.mark.parametrize('max_images', [1, 2, 3, 4, 6])
def test_capped_subsets_keep_whole_cases_and_only_their_articles(tmp_path, dataset_type, max_images):
  cases, articles, images = run(make_creator(tmp_path), 'a', dataset_type, max_images)
  assert 0 < len(images) <= max_images
  assert set(images['patient_id']) == cases                       # every case has images, every image has its case
  for case in cases:
    assert (images['patient_id'] == case).sum() == IMAGES[case]   # no case loses images
  assert articles == {c.split('_')[0] for c in cases}


def test_multimodal_without_cap_leaves_out_cases_without_images(tmp_path):
  cases, articles, images = run(make_creator(tmp_path), 'a', 'multimodal', None)
  assert cases == {c for c, n in IMAGES.items() if n}
  assert 'PMC4' not in articles
  assert len(images) == sum(IMAGES.values())


def test_the_same_filters_give_the_same_subset(tmp_path):
  first = run(make_creator(tmp_path), 'a', 'multimodal', 3)[0]
  second = run(make_creator(tmp_path), 'b', 'multimodal', 3)[0]
  assert first == second


def test_image_subsets_still_pick_single_images(tmp_path):
  _, _, images = run(make_creator(tmp_path), 'a', 'image', 4)
  assert len(images) == 4


def test_if_no_case_fits_the_smallest_one_is_picked():
  assert MedicalDatasetCreator._pick_whole_cases(['A', 'A', 'B', 'B', 'B'], 1) == {'A'}
