import hashlib
import io
import os
import zipfile
from unittest import mock

import pytest

import multiversity.zenodo as zen


def zip_bytes(entries):
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, 'w') as z:
    for name, data in entries.items():
      z.writestr(name, data)
  return buf.getvalue()


CSV = b'file_id,file\nfile_0000000,a.webp\n'
PMC1 = zip_bytes({'PMC1/': b'', 'PMC1/PMC10/': b'', 'PMC1/PMC10/PMC10000323_x_undivided_1_1.webp': b'img'})


class FakeResponse:
  def __init__(self, status, payload=None, content=b''):
    self.status_code, self._payload, self._content = status, payload, content

  def json(self):
    return self._payload

  def iter_content(self, chunk_size):
    yield self._content


def fake_zenodo(files, archive_status=403, corrupt_once=None):
  record = {'id': 20416562, 'files': [{'key': k, 'size': len(v), 'checksum': 'md5:' + hashlib.md5(v).hexdigest()} for k, v in files.items()]}
  served = set()

  def get(url, stream=False, timeout=None):
    if url.endswith('/files-archive'):
      return FakeResponse(archive_status)
    if url.endswith('/api/records/20416562') or url.endswith('/api/records/10079369'):
      return FakeResponse(200, record)
    for key, data in files.items():
      if url.endswith(f'/files/{key}/content'):
        if key == corrupt_once and key not in served:
          served.add(key)
          return FakeResponse(200, content=b'garbage')
        return FakeResponse(200, content=data)
    return FakeResponse(404)
  return get


def test_downloads_files_one_by_one_and_unpacks_zips(tmp_path):
  with mock.patch.object(zen.requests, 'get', side_effect=fake_zenodo({'captions_and_labels.csv': CSV, 'PMC1.zip': PMC1})):
    zen.download_record('20416562', str(tmp_path))
  assert (tmp_path / 'captions_and_labels.csv').read_bytes() == CSV
  assert (tmp_path / 'PMC1' / 'PMC10' / 'PMC10000323_x_undivided_1_1.webp').exists()
  assert not (tmp_path / 'PMC1.zip').exists()


def test_bad_checksum_is_retried(tmp_path):
  with mock.patch.object(zen.requests, 'get', side_effect=fake_zenodo({'captions_and_labels.csv': CSV}, corrupt_once='captions_and_labels.csv')):
    zen.download_record('20416562', str(tmp_path))
  assert (tmp_path / 'captions_and_labels.csv').read_bytes() == CSV


def test_http_error_raises_clear_error(tmp_path):
  with mock.patch.object(zen.requests, 'get', return_value=FakeResponse(403)), mock.patch.object(zen.time, 'sleep'):
    with pytest.raises(zen.ZenodoDownloadError, match='403'):
      zen.download_record('20416562', str(tmp_path))


def test_existing_identical_file_is_not_downloaded_again(tmp_path):
  (tmp_path / 'captions_and_labels.csv').write_bytes(CSV)
  get = fake_zenodo({'captions_and_labels.csv': CSV})
  calls = []
  with mock.patch.object(zen.requests, 'get', side_effect=lambda url, **kw: (calls.append(url), get(url, **kw))[1]):
    zen.download_record('20416562', str(tmp_path), unpack_zips=False)
  assert not any(u.endswith('/content') for u in calls)


def test_dataset_creator_uses_per_file_download(tmp_path):
  from multiversity.multicare_dataset import MedicalDatasetCreator
  mdc = object.__new__(MedicalDatasetCreator)
  mdc.version_id, mdc.whole_dataset_path = '20416562', str(tmp_path)
  with mock.patch('multiversity.multicare_dataset.download_record') as dl:
    mdc._download_dataset()
  dl.assert_called_once_with('20416562', str(tmp_path))
