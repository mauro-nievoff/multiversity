import os
import zipfile

import pytest

import multiversity.multicare_creator as mcc


def make_chunks(folder, names):
  os.makedirs(folder)
  for name in names:
    with zipfile.ZipFile(os.path.join(folder, f'{name}.zip'), 'w') as zf:
      zf.writestr(f'{name}/.done', '')
      zf.writestr(f'{name}/processed_images/a.jpg', name)


def preprocessor(tmp_path):
  mc = mcc.MulticareCreator.__new__(mcc.MulticareCreator)
  mc.main_folder = str(tmp_path / 'run')
  mc.images_folder = str(tmp_path / 'run' / 'images')
  os.makedirs(os.path.join(mc.images_folder, 'data_splits'))
  return mc


def test_drive_drop_during_copy_is_retried(tmp_path, monkeypatch):
  make_chunks(str(tmp_path / 'drive'), ['split_1_of_3', 'split_2_of_3', 'split_3_of_3'])
  mc = preprocessor(tmp_path)
  real_copy = mcc.shutil.copyfile
  calls = []
  def flaky(src, dst, *a, **k):
    calls.append(os.path.basename(src))
    if os.path.basename(src) == 'split_2_of_3.zip' and calls.count('split_2_of_3.zip') == 1:
      raise OSError(107, 'Transport endpoint is not connected')
    return real_copy(src, dst, *a, **k)
  monkeypatch.setattr(mcc.shutil, 'copyfile', flaky)
  monkeypatch.setattr(mcc.time, 'sleep', lambda s: None)
  mc._restore_image_chunks(str(tmp_path / 'drive'))
  for n in (1, 2, 3):
    assert os.path.exists(os.path.join(mc.images_folder, 'data_splits', f'split_{n}_of_3', '.done'))
  assert calls.count('split_2_of_3.zip') == 2


def test_restored_splits_are_kept_when_drive_stays_down(tmp_path, monkeypatch):
  make_chunks(str(tmp_path / 'drive'), ['split_1_of_2', 'split_2_of_2'])
  mc = preprocessor(tmp_path)
  real_copy = mcc.shutil.copyfile
  def down_after_first(src, dst, *a, **k):
    if 'split_2' in src:
      raise OSError(107, 'Transport endpoint is not connected')
    return real_copy(src, dst, *a, **k)
  monkeypatch.setattr(mcc.shutil, 'copyfile', down_after_first)
  monkeypatch.setattr(mcc.time, 'sleep', lambda s: None)
  with pytest.raises(RuntimeError, match='Restart the session'):
    mc._restore_image_chunks(str(tmp_path / 'drive'))
  assert os.path.exists(os.path.join(mc.images_folder, 'data_splits', 'split_1_of_2', '.done'))
  monkeypatch.setattr(mcc.shutil, 'copyfile', real_copy)
  copied = []
  monkeypatch.setattr(mcc.shutil, 'copyfile', lambda s, d, *a, **k: copied.append(os.path.basename(s)) or real_copy(s, d))
  mc._restore_image_chunks(str(tmp_path / 'drive'))
  assert copied == ['split_2_of_2.zip']                      # only the missing one is copied again
