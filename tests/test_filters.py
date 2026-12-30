import numpy as np
import pandas as pd
import pytest

from multiversity.multicare_dataset import MedicalDatasetCreator


def term_match(terms, **flt):
  mdc = MedicalDatasetCreator.__new__(MedicalDatasetCreator)
  flt = {'field': 'keywords', **flt}
  return mdc._get_term_matches({'keywords': terms}, flt)


ARTICLE = ['Diabetes Mellitus', 'Ketoacidosis']


@pytest.mark.parametrize('flt, expected', [
  ({'string_list': ['diabetes mellitus']}, True),
  ({'string_list': ['diabetes']}, False),                                   # full match by default
  ({'string_list': ['diabetes'], 'match_type': 'partial_match'}, True),
  ({'string_list': ['diabetes mellitus', 'ketoacidosis']}, True),
  ({'string_list': ['diabetes mellitus', 'asthma']}, False),
  ({'string_list': ['asthma', 'keto'], 'match_type': 'partial_match'}, False),   # only the last term matched: left out
  ({'string_list': ['asthma', 'ketoacidosis'], 'operator': 'any'}, True),
  ({'string_list': ['asthma', 'copd'], 'operator': 'any'}, False),          # was kept before 2.6.4
  ({'string_list': ['asth', 'keto'], 'operator': 'any', 'match_type': 'partial_match'}, True),
  ({'string_list': ['asth', 'copd'], 'operator': 'any', 'match_type': 'partial_match'}, False),
  ({'string_list': ['asthma'], 'operator': 'none'}, True),
  ({'string_list': ['asthma', 'ketoacidosis'], 'operator': 'none'}, False),
  ({'string_list': ['keto'], 'operator': 'none', 'match_type': 'partial_match'}, False),
])
def test_term_filters(flt, expected):
  assert term_match(ARTICLE, **flt) is expected


def test_terms_from_parquet_arrays_and_missing_terms():
  assert term_match(np.array(ARTICLE, dtype=object), string_list=['ketoacidosis']) is True
  assert term_match(None, string_list=['asthma']) is False
  assert term_match(None, string_list=['asthma'], operator='any') is False
  assert term_match(None, string_list=['asthma'], operator='none') is True


def test_wrong_operator_or_match_type_is_explained():
  with pytest.raises(ValueError, match='operator'):
    term_match(ARTICLE, string_list=['x'], operator='or')
  with pytest.raises(ValueError, match='match_type'):
    term_match(ARTICLE, string_list=['x'], match_type='exact')


def make_creator(tmp_path):
  mdc = MedicalDatasetCreator.__new__(MedicalDatasetCreator)
  mdc.directory = str(tmp_path)
  mdc.full_metadata = pd.DataFrame({'article_metadata': [
    {'pmcid': 'PMC1', 'year': 2020, 'license': 'CC BY', 'keywords': np.array(['Diabetes Mellitus'], dtype=object), 'mesh_terms': None},
    {'pmcid': 'PMC2', 'year': 2021, 'license': 'CC BY', 'keywords': np.array(['Asthma'], dtype=object), 'mesh_terms': None},
    {'pmcid': 'PMC3', 'year': 2022, 'license': 'CC BY', 'keywords': None, 'mesh_terms': None},
  ]})
  mdc.full_cases = pd.DataFrame({'cases': [
    [{'case_id': 'PMC1_01', 'case_text': 'A man with diabetes.', 'age': 50, 'gender': 'Male'}],
    [{'case_id': 'PMC2_01', 'case_text': 'A woman with asthma.', 'age': 30, 'gender': None}],
    [{'case_id': 'PMC3_01', 'case_text': 'A child.', 'age': 5, 'gender': 'Female'}],
  ]})
  mdc.full_image_metadata_df = pd.DataFrame({
    'file': ['PMC1_01_a.webp', 'PMC2_01_a.webp', 'PMC3_01_a.webp'],
    'patient_id': ['PMC1_01', 'PMC2_01', 'PMC3_01'],
    'caption': ['CT of the chest', None, 'MRI of the brain'],
    'gt_labels_for_semisupervised_classification': [['ct'], ['x_ray'], ['mri']],
    'ml_labels_for_supervised_classification': [['radiology'], ['radiology'], ['radiology']],
  })
  return mdc


def filtered_pmcids(mdc, filter_list, tmp_path, name):
  '''Runs create_dataset as far as the filters and returns the pmcids left after the article filters.'''
  try:
    mdc.create_dataset(name, filter_list, dataset_type='text')
  except Exception:
    pass   # steps after the filters need the full dataset; only the filters are tested here
  return sorted(m['pmcid'] for m in mdc.filtered_metadata)


def test_keyword_filters_inside_create_dataset(tmp_path):
  mdc = make_creator(tmp_path)
  assert filtered_pmcids(mdc, [{'field': 'keywords', 'string_list': ['diabetes'], 'match_type': 'partial_match'}], tmp_path, 'a') == ['PMC1']
  assert filtered_pmcids(mdc, [{'field': 'keywords', 'string_list': ['asthma', 'copd'], 'operator': 'any'}], tmp_path, 'b') == ['PMC2']
  assert filtered_pmcids(mdc, [{'field': 'keywords', 'string_list': ['asthma'], 'operator': 'none'}], tmp_path, 'c') == ['PMC1', 'PMC3']


def test_caption_and_gender_filters_do_not_fail(tmp_path):
  mdc = make_creator(tmp_path)
  try:
    mdc.create_dataset('d', [{'field': 'caption', 'string_list': ['CT', 'chest']}, {'field': 'gender', 'string_list': ['male']}], dataset_type='image')
  except (NameError, AttributeError):
    raise
  except Exception:
    pass
  assert list(mdc.filtered_image_metadata_df['file']) == ['PMC1_01_a.webp']
  assert [c['case_id'] for c in mdc.filtered_cases] == ['PMC1_01']
