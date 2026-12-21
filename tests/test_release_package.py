import os
import zipfile

import multiversity.release_check as rc


def make_release(root):
  for f in rc.FLAT_FILES:
    with open(os.path.join(root, f), 'w') as fh:
      fh.write('x')
  for n in range(1, 10):
    folder = os.path.join(root, f'PMC{n}', f'PMC{n}0')
    os.makedirs(folder)
    for i in range(3):
      with open(os.path.join(folder, f'PMC{n}0000{i}_a.webp'), 'wb') as fh:
        fh.write(os.urandom(300))


def test_package_can_remove_each_folder_once_zipped(tmp_path):
  new, out = tmp_path / 'new', tmp_path / 'out'
  new.mkdir()
  make_release(str(new))
  rc.package(str(new), str(out), remove_images=True)
  for n in range(1, 10):
    assert not (new / f'PMC{n}').exists()
    with zipfile.ZipFile(out / f'PMC{n}.zip') as z:
      assert sum(1 for i in z.infolist() if not i.is_dir()) == 3
      assert all(name.startswith(f'PMC{n}/') for name in z.namelist())
  assert (out / 'MD5SUMS.txt').exists()
  rc.package(str(new), str(out), remove_images=True)          # running it again keeps the zips already built


def test_package_keeps_images_by_default(tmp_path):
  new, out = tmp_path / 'new', tmp_path / 'out'
  new.mkdir()
  make_release(str(new))
  rc.package(str(new), str(out))
  assert all((new / f'PMC{n}').exists() for n in range(1, 10))


def test_package_removes_folders_by_itself_when_the_disk_is_too_small(tmp_path, monkeypatch):
  new, out = tmp_path / 'new', tmp_path / 'out'
  new.mkdir()
  make_release(str(new))
  monkeypatch.setattr(rc.shutil, 'disk_usage', lambda p: type('U', (), {'free': 10})())
  rc.package(str(new), str(out))
  assert not any((new / f'PMC{n}').exists() for n in range(1, 10))
  assert all((out / f'PMC{n}.zip').exists() for n in range(1, 10))
