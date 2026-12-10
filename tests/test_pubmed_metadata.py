import os
from unittest import mock

from Bio import Entrez

import multiversity.multicare_creator as mcc
from multiversity import _pubmed

SAMPLE = os.path.join(os.path.dirname(__file__), 'data', 'pubmed_sample.xml')


def records():
  with open(SAMPLE, 'rb') as fh:
    return Entrez.read(fh)


def ids_of(article):
  return {e.attributes['IdType'].replace('pubmed', 'pmid').replace('pmc', 'pmcid'): str(e) for e in article['PubmedData']['ArticleIdList']}


def test_metadata_fields_and_format():
  online, printed = records()['PubmedArticle']
  m = _pubmed.article_metadata(online, ids_of(online))
  assert set(m) == {'title', 'authors', 'journal', 'journal_detail', 'year', 'doi', 'pmid', 'pmcid', 'mesh_terms',
                    'major_mesh_terms', 'keywords', 'abstract', 'link'}
  assert m['title'].startswith('Acquired EGFR L858R mutation') and '<i>' not in m['title']
  assert m['authors'] == ['Wenying Peng', 'Ruying Duan']
  assert m['journal'] == 'Front Oncol'
  assert m['journal_detail'] == '2026;16:1779992.' and m['year'] == '2026'
  assert m['keywords'] == ['alk-tki resistance', 'case report']
  assert m['mesh_terms'] == [] and m['pmcid'] == 'PMC12999457'
  assert m['link'] == 'https://pubmed.ncbi.nlm.nih.gov/41869647/'

  p = _pubmed.article_metadata(printed, ids_of(printed))
  assert p['journal_detail'] == '2025 Oct;31(5):723-725.' and p['year'] == '2025'
  assert p['authors'] == ['Eef Jacobus Hendriks', 'CSF Study Group']
  assert p['major_mesh_terms'] == ['Cerebrospinal Fluid Leak / diagnostic imaging', 'Fluoroscopy / methods']
  assert p['mesh_terms'][-1] == 'Humans'
  assert p['abstract'] == 'Background: Skull base leaks can be challenging.\nCase presentation: We describe a first technical report.'
  assert p['keywords'] is None


def test_downloader_reuses_the_record_from_the_id_lookup():
  crd = object.__new__(mcc.CaseReportDownloader)
  sample = records()
  with mock.patch.object(mcc.Entrez, 'efetch', return_value=None) as efetch, mock.patch.object(mcc.Entrez, 'read', return_value={'PubmedArticle': [sample['PubmedArticle'][0]]}):
    mapping = crd._get_id_mapping('41869647')
    assert mapping['pmcid'] == 'PMC12999457'
    metadata = crd._get_article_metadata(mapping)
  assert efetch.call_count == 1  # one request per article: the metadata comes from the same record
  assert metadata['title'].startswith('Acquired EGFR') and metadata['pmid'] == '41869647'


def test_metadata_never_loads_the_pubmed_website():
  crd = object.__new__(mcc.CaseReportDownloader)
  sample = records()
  with mock.patch.object(mcc.Entrez, 'efetch', return_value=None), mock.patch.object(mcc.Entrez, 'read', return_value={'PubmedArticle': [sample['PubmedArticle'][1]]}), \
       mock.patch.object(mcc.requests, 'get', side_effect=AssertionError('the PubMed website must not be used')):
    crd._get_id_mapping('41020349')
    crd._get_article_metadata({'pmid': '41020349', 'pmcid': 'PMC12055555', 'doi': None})


def test_split_subfolders_are_recreated_after_a_restore(tmp_path):
  main = tmp_path / 'run'
  (main / 'data_splits' / 'split_2_of_3').mkdir(parents=True)  # restored without its empty subfolders
  with mock.patch.object(mcc, 'Entrez'):
    mcc.CaseReportDownloader('me@example.com', '', str(main), False, None, 'case', '2026', '2027', 3, [])
  for n in range(1, 4):
    assert (main / 'data_splits' / f'split_{n}_of_3' / 'dataset_jsons').is_dir()
    assert (main / 'data_splits' / f'split_{n}_of_3' / 'other_jsons').is_dir()
