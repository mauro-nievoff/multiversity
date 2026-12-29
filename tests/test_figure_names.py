"""Figure file names with dots, such as 10.1177_03000605231153767-fig1.jpg (SAGE), go from the caption to the saved image."""
import os
import types

import cv2
import numpy as np
import pytest

import multiversity.multicare_creator as mc


def figure(panels, seed):
  rng = np.random.default_rng(seed)
  image = np.full((400, 350 * panels + 50, 3), 255, np.uint8)
  for n in range(panels):
    image[50:350, 50 + 350 * n:350 + 350 * n] = rng.integers(0, 255, (300, 300, 3))
  return cv2.imencode('.png', image)[1].tobytes()


def subcaptions(figures):
  cp = mc.CaptionPreprocessor([{'cases': [{'case_image_list': [{'image_id': f'PMC1_01_{name}', 'caption': caption} for name, caption in figures.items()]}]}])
  cp.create_subcaption_dataset()
  return cp.label_dataset


@pytest.mark.parametrize('name,expected', [
  ('g001.jpg', 'PMC1_g001_undivided_1_1.jpg'), ('a_b_g001.jpg', 'PMC1_a_b_g001_undivided_1_1.jpg'),
  ('10.1177_03-fig1.jpg', 'PMC1_10.1177_03-fig1_undivided_1_1.jpg'), ('g001.webp.jpg', 'PMC1_g001.webp_undivided_1_1.jpg')])
def test_subcaption_id(name, expected):
  assert subcaptions({name: 'A chest scan.'})['subcaption_id'].tolist() == [expected]


def test_figures_without_a_name_are_not_found():
  keys = ['PMC1.1/fig1.jpg', 'PMC1.1/.jpg', 'PMC1.1/.webp.jpg']
  assert mc._match_pmc_cloud_key('.jpg', keys) is None           # this never finished in 2.4.5-2.6.2
  assert mc._match_pmc_cloud_key('..jpg', keys) is None
  assert mc._match_pmc_cloud_key('fig1.webp.jpg', keys) == keys[0]


def test_match_with_dots():
  keys = ['PMC1.1/10.1177_03-fig1.jpg', 'PMC1.1/10.1177_03-fig2.gif', 'PMC1.1/gr1.png', 'PMC1.1/gr3.webp']
  assert mc._match_pmc_cloud_key('10.1177_03-fig1.jpg', keys) == keys[0]
  assert mc._match_pmc_cloud_key('10.1177_03-fig2.jpg', keys) == keys[1]  # other extension, and not the first "10."
  assert mc._match_pmc_cloud_key('10.1177_03-fig9.jpg', keys) is None
  assert mc._match_pmc_cloud_key('gr1.webp.jpg', keys) == keys[2]
  assert mc._match_pmc_cloud_key('gr3.webp.jpg', keys) == keys[3]


def test_figures_with_dots_are_saved(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  figures = {'10.1177_03-fig1.jpg': 'Scan. (A) Before. (B) After.', '10.1177_03-fig2.jpg': 'A chest scan.', 'abc.2020-fig3.jpg': 'A skin photo.', 'g4.jpg': 'A scan.'}
  content = {name: figure(2 if 'fig1' in name else 1, seed) for seed, name in enumerate(figures)}
  requested = []

  def get(url, **kwargs):
    requested.append(url.split('/')[-1])
    return types.SimpleNamespace(status_code=200, content=content[requested[-1]])

  monkeypatch.setattr(mc, '_list_pmc_cloud', lambda pmcid: [f'{pmcid}.1/{name}' for name in figures])
  monkeypatch.setattr(mc, '_http_get', get)
  subcaptions(figures).rename(columns={'subcaption_id': 'file'}).to_csv('labels.csv', index=False)
  ip = mc.ImagePreprocessor('labels.csv', output_folder='out', data_split=1)
  ip.image_processing_workers = 1
  ip.create_image_dataset()
  assert sorted(requested) == sorted(figures)  # each figure once, and the right one
  folder = 'out/data_splits/split_1_of_1'
  assert sorted(os.listdir(f'{folder}/processed_images')) == [
    'PMC1_10.1177_03-fig1_A_1_2.jpg', 'PMC1_10.1177_03-fig1_B_2_2.jpg', 'PMC1_10.1177_03-fig2_undivided_1_1.jpg',
    'PMC1_abc.2020-fig3_undivided_1_1.jpg', 'PMC1_g4_undivided_1_1.jpg']
  assert all(f.endswith('_ok.txt') for f in os.listdir(f'{folder}/progress'))
