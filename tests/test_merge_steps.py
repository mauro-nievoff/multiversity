import os

import numpy as np
import pandas as pd
from PIL import Image

import multiversity.multicare_creator as mcc


def creator(tmp_path):
  mc = mcc.MulticareCreator.__new__(mcc.MulticareCreator)
  mc.main_folder = str(tmp_path / 'new')
  mc.previous_version_directory = str(tmp_path / 'prev')
  return mc


def put(mc, root, name, data=b'x'):
  path = mc._image_path(root, name)
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'wb') as fh:
    fh.write(data)
  return path


def test_previous_image_with_a_line_break_is_found_under_the_name_unzip_gave_it(tmp_path):
  mc = creator(tmp_path)
  name = 'PMC13181824_fmed-g001_D)\nE_4_6.webp'
  put(mc, mc.previous_version_directory, name.replace('\n', '^J'), b'image')   # as unzip writes it
  put(mc, mc.previous_version_directory, 'PMC13181825_a_1_1.webp', b'other')
  os.makedirs(os.path.dirname(mc._image_path(mc.main_folder, name)), exist_ok=True)
  missing = mc._copy_previous_images(pd.DataFrame({'file': [name, 'PMC13181825_a_1_1.webp']}))
  assert missing == []
  assert open(mc._image_path(mc.main_folder, name), 'rb').read() == b'image'


def test_conversion_is_parallel_safe_and_resumable(tmp_path):
  mc = creator(tmp_path)
  mc.image_conversion_workers = 3
  names = [f'PMC1234567_f{i}_1_1.jpg' for i in range(6)]
  for n in names:
    path = put(mc, mc.main_folder, n)
    Image.fromarray(np.full((20, 20, 3), 100, np.uint8)).save(path, 'JPEG')
  put(mc, mc.main_folder, 'PMC1234567_broken_1_1.jpg', b'not an image')
  # an earlier run was cut after writing a partial webp for f0, before removing its jpg
  put(mc, mc.main_folder, 'PMC1234567_f0_1_1.webp', b'partial')
  df = pd.DataFrame({'file': names + ['PMC1234567_broken_1_1.jpg'], 'file_size': 0})
  out, unreadable = mc._convert_new_images(df)
  assert unreadable == ['PMC1234567_broken_1_1.jpg']
  assert list(out['file']) == [n.replace('.jpg', '.webp') for n in names]
  for n in out['file']:
    with Image.open(mc._image_path(mc.main_folder, n)) as img:
      assert img.format == 'WEBP'                                   # the partial file was redone
  assert not any(os.path.exists(mc._image_path(mc.main_folder, n)) for n in names)
  out2, unreadable2 = mc._convert_new_images(out.assign(file=[n.replace('.webp', '.jpg') for n in out['file']]))
  assert len(out2) == 6 and unreadable2 == []                       # running again keeps what was converted


def test_download_sizes_come_from_the_record(monkeypatch):
  import multiversity.multicare_dataset as md
  files = [{'key': 'cases.parquet', 'size': 1_200_000_000}, {'key': 'metadata.parquet', 'size': 450_000_000},
           {'key': 'PMC1.zip', 'size': 14_200_000_000}, {'key': 'PMC2.zip', 'size': 10_000_000_000}]
  monkeypatch.setattr(md, 'record_files', lambda record_id: files)
  mdc = md.MedicalDatasetCreator.__new__(md.MedicalDatasetCreator)
  mdc.version_id = '25584158'
  data, images = mdc._record_sizes()
  assert md._size_text(data) == 'about 1.6 GB' and md._size_text(images) == 'about 24 GB'
  monkeypatch.setattr(md, 'record_files', lambda record_id: (_ for _ in ()).throw(OSError('offline')))
  mdc._sizes = None
  assert md._size_text(mdc._record_sizes()[0]) == 'size unknown'
