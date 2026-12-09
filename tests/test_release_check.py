import json
import os
import subprocess
import sys
import zipfile
from unittest import mock

import multiversity.multicare_creator as mcc
from test_update import fake_download


def run_update(tmp_path, previous_version):
  main = tmp_path / 'new'
  main.mkdir()
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder = str(main)
  mc.download_dataset = fake_download(mc)
  mc.update_dataset(previous_version_directory=previous_version)
  return str(main)


def test_update_output_passes_the_release_check(tmp_path, previous_version):
  main = run_update(tmp_path, previous_version)
  out = tmp_path / 'summary.json'
  r = subprocess.run([sys.executable, '-m', 'multiversity.release_check', 'validate', '--previous', previous_version, '--new', main, '--summary-json', str(out)],
                     capture_output=True, text=True)
  assert r.returncode == 0, r.stdout + r.stderr
  summary = json.load(open(out))['summary']
  assert summary['articles'] == 6 and summary['articles_added'] == 3
  assert summary['patients'] == 6 and summary['images'] == 5 and summary['images_added'] == 2
  assert summary['new_images_per_zip'] == {'PMC1': 2}


def test_release_check_fails_on_duplicates(tmp_path, previous_version):
  main = run_update(tmp_path, previous_version)
  import pyarrow.parquet as pq, pyarrow as pa
  t = pq.read_table(f'{main}/metadata.parquet')
  pq.write_table(pa.concat_tables([t, t.slice(0, 1)]), f'{main}/metadata.parquet')
  r = subprocess.run([sys.executable, '-m', 'multiversity.release_check', 'validate', '--previous', previous_version, '--new', main], capture_output=True, text=True)
  assert r.returncode == 1 and 'metadata.parquet has one row per article' in r.stdout


def test_package_keeps_top_folder_in_zips(tmp_path, previous_version):
  main = run_update(tmp_path, previous_version)
  out = tmp_path / 'release'
  subprocess.run([sys.executable, '-m', 'multiversity.release_check', 'package', '--new', main, '--out', str(out)], check=True, capture_output=True)
  names = zipfile.ZipFile(out / 'PMC1.zip').namelist()
  assert names[0] == 'PMC1/' and all(n.startswith('PMC1/') for n in names)
  assert (out / 'MD5SUMS.txt').exists() and (out / 'data_dictionary.csv').exists()
