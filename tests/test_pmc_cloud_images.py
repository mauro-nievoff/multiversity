import os

import cv2
import numpy as np
import pandas as pd
import requests

import multiversity.multicare_creator as mcc

LISTING = '''<?xml version="1.0" encoding="UTF-8"?><ListBucketResult>
<Contents><Key>PMC111.1/PMC111.1.json</Key></Contents>
<Contents><Key>PMC111.1/gr1.webp</Key></Contents>
<Contents><Key>PMC111.1/cureus-i01.jpg</Key></Contents>
<Contents><Key>PMC111.2/gr1.webp</Key></Contents>
</ListBucketResult>'''


def response(status, content=b''):
  r = requests.Response()
  r.status_code = status
  r._content = content
  return r


def jpeg_bytes():
  img = np.full((300, 300, 3), 255, np.uint8)
  cv2.rectangle(img, (20, 20), (280, 280), (0, 0, 0), 3)
  return cv2.imencode('.jpg', img)[1].tobytes()


def test_match_key_handles_appended_jpg_and_versions():
  keys = ['PMC111.2/gr1.webp', 'PMC111.1/PMC111.1.json', 'PMC111.1/gr1.webp', 'PMC111.1/cureus-i01.jpg']
  assert mcc._match_pmc_cloud_key('gr1.webp.jpg', keys) == 'PMC111.2/gr1.webp'
  assert mcc._match_pmc_cloud_key('cureus-i01.jpg', keys) == 'PMC111.1/cureus-i01.jpg'
  assert mcc._match_pmc_cloud_key('gr1.jpg', keys) == 'PMC111.2/gr1.webp'
  assert mcc._match_pmc_cloud_key('missing.jpg', keys) is None


def test_list_sorts_newest_version_first(monkeypatch):
  monkeypatch.setattr(mcc, '_http_get', lambda url, timeout=60, retries=3: response(200, LISTING.encode()))
  keys = mcc._list_pmc_cloud('PMC111')
  assert keys[0].startswith('PMC111.2/')
  monkeypatch.setattr(mcc, '_http_get', lambda url, timeout=60, retries=3: response(599))
  assert mcc._list_pmc_cloud('PMC111') is None


def make_split(tmp_path):
  folder = tmp_path / 'split_1_of_1'
  (folder / 'progress').mkdir(parents=True)
  (folder / 'processed_images').mkdir()
  files = ['PMC111_gr1.webp_fig1_1_1.jpg', 'PMC111_missing_fig2_1_1.jpg', 'PMC222_a_fig1_1_1.jpg']
  pd.DataFrame({'file': files}).explode('file').reset_index().to_csv(folder / 'labeled_images.csv')
  return folder


def test_run_image_processing_uses_bucket_and_checkpoints(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  folder = make_split(tmp_path)
  calls = []

  def fake_get(url, timeout=60, retries=3):
    calls.append(url)
    if 'list-type=2' in url and 'PMC111' in url:
      return response(200, LISTING.encode())
    if 'list-type=2' in url:
      return response(200, b'<ListBucketResult></ListBucketResult>')
    if url.endswith('/gr1.webp'):
      return response(200, jpeg_bytes())
    return response(404)

  monkeypatch.setattr(mcc, '_http_get', fake_get)
  ip = mcc.ImagePreprocessor.__new__(mcc.ImagePreprocessor)
  ip.gaussian_n, ip.low_canny, ip.high_canny, ip.edge_minimum, ip.min_size, ip.cropping_iterations = 13, 1, 20, 100, 100, 3
  ip.image_download_workers = 2
  ip._run_image_processing(str(folder))

  progress = sorted(os.listdir(folder / 'progress'))
  assert any(p.startswith('PMC111_gr1.webp.jpg_') for p in progress)
  assert 'PMC111_missing.jpg_image-not-found.txt' in progress
  assert 'PMC222_a.jpg_image-not-found.txt' in progress
  assert not any('europepmc' in c for c in calls)  # the slow source was never used
  assert not os.listdir('supplementary_files')      # temporary files cleaned up


def test_falls_back_to_europepmc_only_when_bucket_unreachable(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  folder = make_split(tmp_path)
  calls = []

  def fake_get(url, timeout=60, retries=3):
    calls.append(url)
    return response(599)

  monkeypatch.setattr(mcc, '_http_get', fake_get)
  ip = mcc.ImagePreprocessor.__new__(mcc.ImagePreprocessor)
  ip.image_download_workers = 1
  ip._run_image_processing(str(folder))
  assert any('europepmc' in c for c in calls)
  assert 'PMC222_a.jpg_api-error.txt' in os.listdir(folder / 'progress')


def test_download_status_matches_each_file_once(tmp_path):
  creator = mcc.MulticareCreator.__new__(mcc.MulticareCreator)
  creator.main_folder = str(tmp_path)
  for n in range(1, 10):
    (tmp_path / f'PMC{n}').mkdir()
  (tmp_path / 'PMC1' / 'PMC12').mkdir()
  for f in ['PMC12_a_1_1.jpg', 'PMC12_b_1_1.jpg']:
    (tmp_path / 'PMC1' / 'PMC12' / f).write_bytes(b'x')

  class CP: pass
  creator.cp = CP()
  creator.cp.label_dataset = pd.DataFrame({'file': ['PMC12_a_1_1.jpg', 'PMC12_b_1_1.jpg', 'PMC12_c_1_1.jpg'], 'x': [1, 2, 3]})
  creator._filter_images_dataset_by_download_status()
  assert sorted(creator.cp.label_dataset['file']) == ['PMC12_a_1_1.jpg', 'PMC12_b_1_1.jpg']


def two_panel_jpeg():
  img = np.full((300, 620, 3), 255, np.uint8)
  cv2.rectangle(img, (10, 10), (290, 290), (0, 0, 0), 3)
  cv2.circle(img, (150, 150), 60, (40, 40, 200), -1)
  cv2.rectangle(img, (330, 10), (610, 290), (0, 0, 0), 3)
  cv2.line(img, (340, 280), (600, 20), (200, 40, 40), 4)
  return cv2.imencode('.jpg', img)[1].tobytes()


def run_split(base, monkeypatch, croppers):
  base.mkdir()
  monkeypatch.chdir(base)
  folder = base / 'split_1_of_1'
  (folder / 'progress').mkdir(parents=True)
  (folder / 'processed_images').mkdir()
  files = ['PMC111_gr1.webp_fig1_1_2.jpg', 'PMC111_gr1.webp_fig1_2_2.jpg', 'PMC111_cureus-i01.jpg_fig2_1_1.jpg',
           'PMC222_a_fig1_1_1.jpg']
  pd.DataFrame({'file': files}).to_csv(folder / 'labeled_images.csv')
  listing = LISTING.encode()

  def fake_get(url, timeout=60, retries=3):
    if 'list-type=2' in url:
      return response(200, listing if 'PMC111' in url else b'<ListBucketResult></ListBucketResult>')
    if url.endswith('/gr1.webp'):
      return response(200, two_panel_jpeg())
    if url.endswith('/cureus-i01.jpg'):
      return response(200, jpeg_bytes())
    return response(404)

  monkeypatch.setattr(mcc, '_http_get', fake_get)
  ip = mcc.ImagePreprocessor.__new__(mcc.ImagePreprocessor)
  ip.gaussian_n, ip.low_canny, ip.high_canny, ip.edge_minimum, ip.min_size, ip.cropping_iterations = 13, 1, 20, 100, 100, 3
  ip.image_download_workers = 2
  ip.image_processing_workers = croppers
  ip._run_image_processing(str(folder))
  images = {f: open(folder / 'processed_images' / f, 'rb').read() for f in os.listdir(folder / 'processed_images')}
  return sorted(os.listdir(folder / 'progress')), images


def test_parallel_cropping_gives_exactly_the_same_output(tmp_path, monkeypatch):
  progress_1, images_1 = run_split(tmp_path / 'one', monkeypatch, croppers=1)
  progress_2, images_2 = run_split(tmp_path / 'two', monkeypatch, croppers=2)
  assert progress_1 == progress_2 and images_1 == images_2
  assert len(progress_1) >= 3 and images_1                    # something was really processed
