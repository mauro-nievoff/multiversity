"""Rules for the case texts: completing a case, articles about a group of patients, and titles with review/study.
All the texts are made up."""
import json
import os
import time
from unittest import mock
from xml.sax.saxutils import escape

import pandas as pd
import pyarrow.parquet as pq
import pytest

import multiversity.multicare_creator as mcc
from conftest import image_path, write_image
from multiversity.case_rules import about_animal, animal_cases, whom_about
from multiversity.multicare_dataset import MedicalDatasetCreator
from multiversity.release_check import validate


# ---------- A small BioC article ----------

def bioc(title, body, figures=3):
  """body: list of (section_type, type, text)."""
  rows = [('TITLE', 'front', title, {'license': 'CC BY', 'kwd': 'a, b'}), ('ABSTRACT', 'abstract', 'A 45-year-old man (Figure 9).', {})]
  rows += [(s, t, x, {}) for s, t, x in body]
  rows += [('FIG', 'fig_caption', f'Caption of figure {n}.', {'file': f'f{n}.jpg', 'id': f'F{n}'}) for n in range(1, figures + 1)]
  passages = ''
  for section, kind, text, extra in rows:
    infons = ''.join(f'<infon key="{k}">{escape(v)}</infon>' for k, v in {'section_type': section, 'type': kind, **extra}.items())
    passages += f'<passage>{infons}<offset>0</offset><text>{escape(text)}</text></passage>'
  return f'<?xml version="1.0"?><collection><document><id>123</id>{passages}</document></collection>'.encode()


def process(title, body, figures=3, mesh=None):
  crd = object.__new__(mcc.CaseReportDownloader)
  crd.license_types = ['CC BY']
  return crd._process_article('1', {'pmcid': 'PMC123'}, metadata={'pmcid': 'PMC123', 'keywords': [], 'abstract': 'x', 'mesh_terms': mesh}, bioc_xml=bioc(title, body, figures))


CASE = [('CASE', 'title_1', 'Case report'), ('CASE', 'paragraph', 'A 45-year-old man presented with pain (Figure 1).')]
TREATMENT = [('METHODS', 'title_1', 'Treatment'), ('METHODS', 'paragraph', 'He had surgery.'), ('METHODS', 'paragraph', 'The mass was removed (Figure 2).')]
OUTCOME = [('RESULTS', 'title_1', 'Outcome'), ('RESULTS', 'paragraph', 'He recovered well.')]
DISCUSSION = [('DISCUSS', 'title_1', 'Discussion'), ('DISCUSS', 'paragraph', 'This is rare (Figure 3).')]


def figures_of(record):
  return [i['file'] for c in record['cases'] for i in c['case_image_list']]


# ---------- Completing a case ----------

def test_sections_that_cite_missing_figures_complete_the_case():
  status, r = process('A rare mass', CASE + TREATMENT + OUTCOME + DISCUSSION)
  text = r['cases'][0]['case_text']
  assert status == 'ok' and 'He had surgery.' in text and 'The mass was removed (Figure 2).' in text
  assert 'recovered well' not in text                       # after the last section with a missing figure
  assert 'This is rare' not in text                         # discussions are never added...
  assert figures_of(r) == ['f1.jpg', 'f2.jpg']              # ...so a figure cited only there stays out


def test_a_case_with_all_its_figures_does_not_change():
  _, r = process('A rare mass', CASE + TREATMENT[:2] + OUTCOME + DISCUSSION, figures=1)
  assert r['cases'][0]['case_text'] == CASE[1][2]


def test_nothing_is_added_after_a_discussion():
  _, r = process('A rare mass', CASE + DISCUSSION + TREATMENT)
  assert r['cases'][0]['case_text'] == CASE[1][2] and figures_of(r) == ['f1.jpg']


def test_headings_decide_when_pmc_marks_the_case_as_introduction():
  body = [('INTRO', 'title_1', 'Introduction'), ('INTRO', 'paragraph', 'Masses are rare.'), ('INTRO', 'title_1', 'Case study'),
          ('INTRO', 'paragraph', 'A 45-year-old man presented with pain (Figure 1).'), ('INTRO', 'title_2', 'Recurrence two years later'),
          ('INTRO', 'paragraph', 'The mass came back (Figure 2).')] + DISCUSSION
  _, r = process('A rare mass', body)
  assert r['cases'][0]['case_text'].split('\n') == [body[3][2], body[5][2]] and figures_of(r) == ['f1.jpg', 'f2.jpg']


def test_a_section_in_the_middle_of_the_case_keeps_its_place():
  body = CASE + [('RESULTS', 'title_1', 'Pathology'), ('RESULTS', 'paragraph', 'Spindle cells (Figure 2).'),
                 ('CASE', 'title_1', 'Follow-up'), ('CASE', 'paragraph', 'He is well.')]
  _, r = process('A rare mass', body, figures=2)
  assert r['cases'][0]['case_text'].split('\n') == [CASE[1][2], 'Spindle cells (Figure 2).', 'He is well.']


def test_results_are_not_added_when_there_are_several_patients():
  body = CASE + [('RESULTS', 'title_1', 'Results'), ('RESULTS', 'paragraph', 'Patients and patients, 30 patients and 40 cases of other patients in women, men, children (Figure 2).' * 2)]
  _, r = process('A rare mass', body)
  assert r['cases'][0]['case_text'] == CASE[1][2]


def test_articles_with_several_cases_do_not_change():
  body = CASE + [('CASE', 'paragraph', 'A 30-year-old woman presented with fever.')] + TREATMENT
  _, r = process('Two masses', body)
  assert len(r['cases']) == 2 and all('surgery' not in c['case_text'] for c in r['cases'])


# ---------- Whom a text is about ----------

@pytest.mark.parametrize('text, expected', [
  ('A 45-year-old man presented with pain. He was treated.', 'one patient'),
  ('Twenty patients were included. Most patients were women. The mean age of the patients was 40.', 'several patients'),
  ('Two-year-old tea plants were grown in the laboratory for two weeks.', 'no patient'),
  ('A 66-year-old woman presented with lesions. Patients with this disease, unlike other patients, are often men. Cases in women and children are rare; patients and cases vary.', 'one patient'),
  # Without the usual words: found in Mauro's review of v3.2
  ('Twenty-one-year-old female patient presented with swelling. No discoloration was noted.', 'one patient'),
  ('65-year-old woman with a tumor undergoing yearly imaging. CT showed a mass.', 'one patient'),
  ('Patient JD, 16 years old, without antecedents, consults for a deformation of the nose.', 'one patient'),
  ('About 80 workers worked there. Among them, 9 male workers complained of itching.', 'several patients'),
  ('We evaluated two individuals from the same family with sequencing.', 'several patients'),
  ('A four-year-old, 39 kg, male Labrador retriever was referred. The dog had a neck swelling.', 'no patient'),
  ('Mrs B.K 52 years old, gravida 6, presented with bilateral axillary masses.', 'one patient'),
  ('A previously well, 64-year-old man was given treatment for dermatitis. MRI was normal.', 'one patient'),
  ('White male patient, sixty-one years old, retired, with a lesion.', 'one patient'),
  ('Twenty years old adult having right knee pain while walking.', 'one patient'),
  ('Two male and female adult siblings presented with keratoderma.', 'several patients'),
  ('The findings and treatment of each patient are in Table 1. An ulcer was seen.', 'several patients'),
  ('Muscle fibers of an adult (around 40 years old) male cadaver were dissected.', 'no patient'),
  # One patient at the start, but one of several, or from another publication
  ('Two patients had seizures after surgery. One of them was a 7-month-old boy with a cyst and the other was a girl. Both patients were well, like other patients, and these patients had no more seizures. Patients and cases vary.', 'several patients'),
  ('Felli et al. described the case of an 86-year-old woman who underwent surgery. Patients in other studies and patients with colitis had few problems; patients recovered. Most patients were women, and few patients were children.', 'several patients'),
])
def test_whom_about(text, expected):
  assert whom_about(text) == expected


GROUP = [('CASE', 'title_1', 'Case series'), ('CASE', 'paragraph', 'Twenty patients were included. The patients were 40 years old on average, and most patients were women (Figures 1 and 2).')]


def test_group_article_keeps_its_images_without_a_case():
  status, r = process('A case series', GROUP)
  assert status == 'ok' and r['article_metadata']['case_amount'] == 0
  assert r['cases'][0]['case_id'] == 'PMC123_img' and r['cases'][0]['about_group']
  assert figures_of(r) == ['f1.jpg', 'f2.jpg'] and all(i['text_references'] == [] for i in r['cases'][0]['case_image_list'])


def test_group_article_without_images_is_empty():
  assert process('A case series', GROUP, figures=0)[0] == 'empty'


def test_article_without_patients_is_empty():
  body = [('METHODS', 'title_1', 'Case study'), ('METHODS', 'paragraph', 'Two-year-old tea plants were grown (Figure 1).'), ('RESULTS', 'title_1', 'Results')]
  assert process('A case study of tea', body)[0] == 'empty'


# ---------- Titles with review/study ----------

def test_case_report_with_review_in_the_title_is_kept():
  assert process('Rare mass: literature review', CASE + DISCUSSION)[0] == 'ok'


@pytest.mark.parametrize('title, body', [
  ('Rare masses: a systematic review', CASE),                                          # "Case report" is not clear enough here
  ('Rare masses: a review', [('RESULTS', 'title_2', 'VZV Case Reports'), ('CASE', 'paragraph', 'One described a mass in a 17-year-old female.')]),
  ('Agreement of reports: a study', [('RESULTS', 'title_2', 'Agreement between case report forms and patient reported data'), ('CASE', 'paragraph', 'A 45-year-old man agreed.')]),
  ('Erratum: rare mass, a review', CASE),
  ('Rare masses: a study', [('METHODS', 'title_1', 'Methods'), ('METHODS', 'paragraph', 'A 45-year-old man took part (Figure 1).')]),
  ('Rare masses: a study', GROUP),
])
def test_other_reviews_and_studies_stay_out(title, body):
  assert process(title, body)[0] == 'empty'


@pytest.mark.parametrize('heading', ['2.1. Case Presentation', 'Illustrative Case', 'Case descriptions', '2.1.1. Case A'])
def test_systematic_review_with_its_own_case_is_kept_without_the_review(heading):
  body = [('CASE', 'title_1', heading), CASE[1], ('METHODS', 'title_1', 'Search strategy'), ('METHODS', 'paragraph', 'The patient data were searched (Figure 2).')]
  status, r = process('Rare masses: a systematic review', body)
  assert status == 'ok' and r['cases'][0]['case_text'] == CASE[1][2] and figures_of(r) == ['f1.jpg']


# ---------- Animals ----------

@pytest.mark.parametrize('text, title, mesh, expected', [
  ('A four-year-old, 39.3 kg, male Labrador retriever was referred.', 'A tumor', None, True),
  ('A 4-year-old spayed female domestic shorthair cat presented with vomiting. The patient had surgery.', '', None, True),
  ('The animal had diarrhea and a fever.', 'Granulomatous colitis in a French dog', None, True),
  ('The patient had diarrhea.', 'Colitis', ['Animals', 'Male'], True),
  ('A 7-year-old girl was bitten by a dog.', 'Infection from a dog bite in a child', ['Humans', 'Animals', 'Dogs'], False),
  ('A 60-year-old man who kept cats and horses presented with fever.', 'Fever', ['Animals'], False),
  ('A 50-year-old male underwent a CAT scan and had a canine tooth removed.', 'A mass', ['Humans'], False),
  ('A 38-year-old female presented with right foot, ankle, and calf pain.', 'A marathon runner', None, False),
  ('A 4-year-old mixed cat presented.', 'In a cat', ['Humans', 'Male'], False),   # MeSH terms come first
  ('A 50-year-old female was unable to bear weight and had a rat bite.', '', None, False),
  ('A 60-year-old female shepherd presented with fever.', '', None, False),
  ('A 10-year-old male neutered Cavalier King Charles spaniel and poodle mix was referred.', '', None, True),
  ('A 2.5 year old Simmental bull weighing 767 kg was admitted.', '', None, True),
  ('A 45-year-old female dog owner presented with fever.', 'Fever', None, False),
])
def test_about_animal(text, title, mesh, expected):
  assert about_animal(text, title, mesh) == expected


def test_all_the_animals_of_an_article_are_found():
  dog, other = 'A 5-year-old female Dachshund was presented with weight loss.', 'A 7-year-old neutered male was presented. The patient was euthanized.'
  owner = 'A 45-year-old woman, the owner of the dog, had the same lesions.'
  assert animal_cases([dog, other]) == [True, True]              # the second one does not name the species
  assert animal_cases([dog, owner]) == [True, False]             # the same infection in a dog and its owner
  assert animal_cases([dog, other], '', ['Animals', 'Humans']) == [True, False]
  assert animal_cases([other, owner]) == [False, False]


def test_rules_are_fast_on_long_and_strange_texts():
  # One of these took minutes with an earlier version of the animal pattern
  texts = ['A 45-year-old, ' + 'x' * 3000, 'A 45-year-old, ' + 'abcdefghij-klmnop ' * 400, 'A 45-year-old, right-handed individual underwent extracorporeal cholecystectomy previously. ' * 20,
           '1 ' * 3000, 'the a ' * 3000, '2-year-old ' * 800, 'patient ' * 3000, '- ' * 3000]
  start = time.perf_counter()
  for text in texts:
    about_animal(text), whom_about(text)
  assert time.perf_counter() - start < 5


def test_animal_cases_are_left_out():
  body = [CASE[0], ('CASE', 'paragraph', 'A 4-year-old male Labrador retriever presented with a mass (Figure 1).')]
  assert process('A rare mass', body)[0] == 'empty'
  assert process('A rare mass', [CASE[0], ('CASE', 'paragraph', 'The patient, 4 years old, had a mass (Figure 1). A 4 year old patient.')], mesh=['Animals'])[0] == 'empty'


# ---------- Group images after cropping and classification ----------

def record(pmcid, group, files):
  case_id = f'{pmcid}_img' if group else f'{pmcid}_01'
  case = {'case_id': case_id, 'case_text': 'Text.', 'age': 45, 'gender': 'Male',
          'case_image_list': [{'caption': 'c', 'file': f, 'tag': 'F1', 'image_id': f'{case_id}_{f}', 'text_references': []} for f in files]}
  metadata = {'title': 'T', 'year': '2025', 'license': 'CC BY', 'pmcid': pmcid, 'abstract': 'A', 'keywords': ['k'], 'mesh_terms': ['m'], 'major_mesh_terms': [],
              'doi': '1', 'pmid': '1', 'authors': ['A'], 'journal': 'J', 'journal_detail': '2025.', 'link': 'l', 'case_amount': int(not group)}
  return {'article_id': pmcid, 'article_metadata': metadata, 'cases': [dict(case, about_group=True) if group else case]}


@pytest.fixture
def finished(tmp_path):
  """One normal article, a group article with two panels, a photo and a chart, and a group article with only a chart."""
  main = tmp_path / 'whole'
  (main / 'images' / 'data_splits').mkdir(parents=True)
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder, mc.crd = str(main), mock.Mock(main_folder=str(main))
  mc.crd.dataset = [record('PMC1000001', False, ['f1.jpg']), record('PMC1000002', True, ['f1.jpg', 'f2.jpg', 'f3.jpg']), record('PMC1000003', True, ['f1.jpg'])]
  mc._manage_dataset_files()
  images = [('PMC1000001_01', 'f1', 'undivided_1_1', 'radiology'), ('PMC1000002_img', 'f1', 'a_1_2', 'pathology'), ('PMC1000002_img', 'f1', 'b_2_2', 'pathology'),
            ('PMC1000002_img', 'f2', 'undivided_1_1', 'chart'), ('PMC1000002_img', 'f3', 'undivided_1_1', 'radiology'), ('PMC1000003_img', 'f1', 'undivided_1_1', 'chart')]
  rows = []
  for i, (patient, figure, part, kind) in enumerate(images):
    file = f"{patient.split('_')[0]}_{figure}_{part}.webp"
    write_image(image_path(str(main), file), 'webp')
    rows.append({'file_id': f'file_{i:07d}', 'file': file, 'file_path': image_path(str(main), file), 'main_image': f'{patient}_{figure}.jpg', 'image_component': part.split('_')[0],
                 'patient_id': patient, 'license': 'CC BY', 'file_size': os.path.getsize(image_path(str(main), file)), 'caption': 'CT.', 'case_substring': '[]', 'image_type': kind,
                 'image_subtype': '', 'radiology_region': '', 'radiology_region_granular': '', 'radiology_view': '',
                 'ml_labels_for_supervised_classification': f"['{kind}']", 'gt_labels_for_semisupervised_classification': '[]', 'main_image_link': 'l'})
  mc.caption_df = pd.DataFrame(rows)
  mc._finish_group_images()
  mc.caption_df.drop(columns='file_path').to_csv(main / 'captions_and_labels.csv', index=False)
  return mc, str(main)


def test_each_group_image_gets_its_own_id_and_charts_are_removed(finished):
  mc, main = finished
  assert mc.caption_df['patient_id'].tolist() == ['PMC1000001_01', 'PMC1000002_img01', 'PMC1000002_img02', 'PMC1000002_img03']
  assert mc.caption_df['main_image'].tolist()[1:3] == ['PMC1000002_img_f1.jpg'] * 2      # panels of one figure can still be found
  assert not os.path.exists(image_path(main, 'PMC1000002_f2_undivided_1_1.webp'))


def test_group_articles_have_no_case_and_disappear_without_images(finished):
  _, main = finished
  cases = pq.read_table(f'{main}/cases.parquet').to_pydict()
  assert cases['article_id'] == ['PMC1000001', 'PMC1000002'] and [len(c) for c in cases['cases']] == [1, 0]
  for name in ('metadata', 'abstracts', 'case_images'):
    assert pq.read_table(f'{main}/{name}.parquet')['article_id'].to_pylist() == cases['article_id']


def creator(finished, tmp_path):
  with open(os.path.join(finished[1], 'zenodo_record.json'), 'w') as fh:
    json.dump({'record_id': '1', 'version': 'test', 'images': 'all'}, fh)
  return MedicalDatasetCreator(directory=str(tmp_path / 'subsets'), master_dataset_path=finished[1], images='all')


def read_ids(tmp_path, name):
  return pd.read_json(tmp_path / 'subsets' / name / 'image_metadata.json', lines=True)['case_id'].tolist()


def test_image_datasets_include_images_without_a_case(finished, tmp_path):
  mdc = creator(finished, tmp_path)
  mdc.create_dataset('all', [], dataset_type='image')
  assert read_ids(tmp_path, 'all') == ['PMC1000001_01', 'PMC1000002_img01', 'PMC1000002_img02', 'PMC1000002_img03']
  assert {r['pmcid'] for r in mdc.reference_list} == {'PMC1000001', 'PMC1000002'}   # the source can always be cited
  mdc.display_example(1)
  mdc.create_dataset('pathology', [{'field': 'label', 'string_list': ['pathology']}], dataset_type='image')
  assert read_ids(tmp_path, 'pathology') == ['PMC1000002_img01', 'PMC1000002_img02']


@pytest.mark.parametrize('kind, filters', [('multimodal', []), ('image', [{'field': 'min_age', 'string_list': ['18']}])])
def test_other_datasets_and_case_filters_leave_them_out(finished, tmp_path, kind, filters):
  mdc = creator(finished, tmp_path)
  mdc.create_dataset('subset', filters, dataset_type=kind)
  assert read_ids(tmp_path, 'subset') == ['PMC1000001_01']


@pytest.mark.parametrize('kind', ['text', 'case_series', 'multimodal'])
def test_cases_are_only_real_cases(finished, tmp_path, kind):
  mdc = creator(finished, tmp_path)
  mdc.create_dataset('subset', [], dataset_type=kind)
  assert pd.read_csv(tmp_path / 'subsets' / 'subset' / 'cases.csv')['case_id'].tolist() == ['PMC1000001_01']


def test_release_check_accepts_them_and_catches_repeated_ids(finished, previous_version, tmp_path):
  _, main = finished
  for n in range(1, 10):
    os.makedirs(f'{main}/PMC{n}', exist_ok=True)
  pd.DataFrame({'file': ['captions_and_labels.csv'], 'field': ['file_id']}).to_csv(f'{main}/data_dictionary.csv', index=False)
  def problems():
    return [c for s, c, _ in validate(previous_version, main, ['CC BY']).rows if s == 'FAIL' and ('without a case' in c or 'has a case' in c)]
  assert problems() == []
  df = pd.read_csv(f'{main}/captions_and_labels.csv')
  df.assign(patient_id=df['patient_id'].replace('PMC1000002_img02', 'PMC1000002_img01')).to_csv(f'{main}/captions_and_labels.csv', index=False)
  assert problems() == ['images without a case have their own id and no case']
  df.assign(patient_id=df['patient_id'].replace('PMC1000002_img02', 'PMC1000002_77')).to_csv(f'{main}/captions_and_labels.csv', index=False)
  assert problems() == ['every new image has a case, or an id of image without case']


def test_captions_of_a_group_article_get_the_group_id(tmp_path):
  _, r = process('A case series', GROUP)
  cp = mcc.CaptionPreprocessor([r])
  cp.create_subcaption_dataset()
  df = object.__new__(mcc.MulticareCreator)._label_dataset_fix(cp.label_dataset)
  assert df['patient_id'].tolist() == ['PMC123_img'] * 2 and df['file'].tolist() == ['PMC123_f1_undivided_1_1.jpg', 'PMC123_f2_undivided_1_1.jpg']


def test_group_articles_fit_the_files_of_the_previous_version(finished, previous_version):
  mc, main = finished
  mc.previous_version_directory = previous_version
  mc._update_parquet_files()
  cases = pq.read_table(f'{main}/cases.parquet').to_pydict()
  assert dict(zip(cases['article_id'], map(len, cases['cases'])))['PMC1000002'] == 0
  assert pq.read_schema(f'{main}/cases.parquet').equals(pq.read_schema(f'{previous_version}/cases.parquet'), check_metadata=False)
