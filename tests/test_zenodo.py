import json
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

  def get(url, stream=False, timeout=None, headers=None):
    if not (headers or {}).get('User-Agent', '').startswith('multiversity/'):
      return FakeResponse(403)  # like Zenodo since Dec 2026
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
  for images, skip in [('on_demand', True), ('all', False)]:
    mdc.images = images
    with mock.patch('multiversity.multicare_dataset.download_record') as dl:
      mdc._download_dataset()
    dl.assert_called_once_with('20416562', str(tmp_path), skip_zips=skip)
    assert json.load(open(tmp_path / 'zenodo_record.json'))['record_id'] == '20416562'


def test_new_version_draft_replaces_only_named_files(tmp_path):
  (tmp_path / 'PMC1.zip').write_bytes(PMC1)
  (tmp_path / 'captions_and_labels.csv').write_bytes(CSV)
  calls = []

  class R:
    def __init__(self, status, payload=None):
      self.status_code, self._payload, self.text = status, payload or {}, ''
    def json(self):
      return self._payload

  def handler(method):
    def _call(url, **kw):
      calls.append((method, url.replace(zen.ZENODO_API, ''), kw.get('json')))
      if method == 'post' and url.endswith('/20416562/versions'):
        return R(201, {'id': 999})
      if url.endswith('/actions/files-import'):
        return R(201, {'entries': [{'key': k} for k in ['PMC1.zip', 'PMC2.zip', 'captions_and_labels.csv']]})
      if url.endswith('/commit'):
        key = url.split('/files/')[1].split('/')[0]
        return R(200, {'checksum': 'md5:' + hashlib.md5((tmp_path / key).read_bytes()).hexdigest()})
      if method == 'get' and url.endswith('/draft/files'):
        return R(200, {'entries': [{'key': k, 'size': 1000, 'status': 'completed', 'checksum': 'md5:old'}
                                   for k in ['PMC1.zip', 'PMC2.zip', 'captions_and_labels.csv']]})
      if method == 'get':
        return R(200, {'metadata': {'title': 'MultiCaRe', 'version': '3.0.1'}, 'access': {'record': 'public'}, 'files': {'enabled': True}})
      return R(204 if method == 'delete' else 200)
    return _call

  session = mock.Mock()
  session.headers = {}
  for m in ['post', 'put', 'get', 'delete']:
    setattr(session, m, handler(m))
  with mock.patch.object(zen.requests, 'Session', return_value=session):
    url = zen.create_new_version_draft('TOKEN', '20416562', str(tmp_path), ['PMC1.zip', 'captions_and_labels.csv'], '3.1', '2026-12-14')

  assert url == 'https://zenodo.org/uploads/999'
  assert session.headers['Authorization'] == 'Bearer TOKEN'
  deleted = [u for m, u, _ in calls if m == 'delete']
  assert deleted == ['/999/draft/files/PMC1.zip', '/999/draft/files/captions_and_labels.csv']
  assert not any('PMC2.zip' in u for m, u, _ in calls if m != 'post' or 'files-import' not in u)
  final_put = [j for m, u, j in calls if m == 'put' and u == '/999/draft'][0]
  assert final_put['metadata']['version'] == '3.1' and final_put['metadata']['publication_date'] == '2026-12-14'
  assert not any(u.endswith('/actions/publish') for _, u, _ in calls)


def test_checksum_mismatch_after_upload_raises(tmp_path):
  (tmp_path / 'captions_and_labels.csv').write_bytes(CSV)
  session = mock.Mock(headers={})
  ok = lambda payload=None, status=200: mock.Mock(status_code=status, json=lambda: payload or {}, text='')
  session.post.side_effect = lambda url, **kw: ok({'id': 1}, 201) if url.endswith('/versions') else ok({'entries': []}, 201) if 'files-import' in url else ok({'checksum': 'md5:0000'}) if url.endswith('/commit') else ok(status=201)
  session.put.return_value = ok()
  session.get.side_effect = lambda url, **kw: ok({'entries': []})
  with mock.patch.object(zen.requests, 'Session', return_value=session):
    with pytest.raises(zen.ZenodoDownloadError, match='does not match'):
      zen.create_new_version_draft('T', '5', str(tmp_path), ['captions_and_labels.csv'], '3.1', '2026-12-14')


def test_requests_send_multiversity_user_agent():
  # Zenodo answers 403 to the default python-requests User-Agent (Dec 2026).
  seen = []
  def get(url, **kw):
    seen.append(kw.get('headers', {}).get('User-Agent', ''))
    return FakeResponse(200, {'id': 25170474})
  with mock.patch.object(zen.requests, 'get', side_effect=get):
    zen.latest_record_id()
  assert seen and seen[0].startswith('multiversity/')


def test_403_error_explains_what_to_do():
  with mock.patch.object(zen.requests, 'get', return_value=FakeResponse(403)), mock.patch.object(zen.time, 'sleep'):
    try:
      zen.latest_record_id()
      assert False
    except zen.ZenodoDownloadError as e:
      assert 'try again later' in str(e) and 'pip install -U' in str(e)


def test_remote_images_session_sends_user_agent(tmp_path):
  from multiversity.remote_images import RemoteImages
  assert RemoteImages('1', str(tmp_path)).session.headers['User-Agent'].startswith('multiversity/')


def test_display_example_before_create_dataset_explains(capsys):
  from multiversity.multicare_dataset import MedicalDatasetCreator
  mdc = MedicalDatasetCreator.__new__(MedicalDatasetCreator)
  mdc.display_example()
  assert 'create_dataset' in capsys.readouterr().out


def fake_draft_session(tmp_path, entries, calls):
  class R:
    def __init__(self, status, payload=None):
      self.status_code, self._payload, self.text = status, payload or {}, ''
    def json(self):
      return self._payload
  def handler(method):
    def _call(url, **kw):
      calls.append((method, url.replace(zen.ZENODO_API, '')))
      if method == 'post' and url.endswith('/versions'):
        return R(201, {'id': 999})
      if url.endswith('/actions/files-import'):
        return R(201, {'entries': entries})
      if method == 'get' and url.endswith('/draft/files'):
        return R(200, {'entries': entries})
      if url.endswith('/commit'):
        key = url.split('/files/')[1].split('/')[0]
        return R(200, {'checksum': 'md5:' + hashlib.md5((tmp_path / key).read_bytes()).hexdigest()})
      if method == 'get':
        return R(200, {'metadata': {'title': 'MultiCaRe'}, 'access': {}, 'files': {'enabled': True}})
      return R(204 if method == 'delete' else 200)
    return _call
  session = mock.Mock()
  session.headers = {}
  for m in ['post', 'put', 'get', 'delete']:
    setattr(session, m, handler(m))
  return session


def test_draft_larger_than_its_quota_uploads_nothing_and_says_what_to_do(tmp_path, capsys):
  (tmp_path / 'PMC1.zip').write_bytes(PMC1)
  entries = [{'key': 'PMC1.zip', 'size': 10, 'status': 'completed', 'checksum': 'md5:old'},
             {'key': 'PMC2.zip', 'size': 60 * 10 ** 9, 'status': 'completed', 'checksum': 'md5:x'}]   # 60 GB kept
  calls = []
  with mock.patch.object(zen.requests, 'Session', return_value=fake_draft_session(tmp_path, entries, calls)):
    url = zen.create_new_version_draft('T', '5', str(tmp_path), ['PMC1.zip'], '3.2', '2026-12-22')
  out = capsys.readouterr().out
  assert url == 'https://zenodo.org/uploads/999'
  assert "draft_id=999" in out and 'quota_gb=62' in out
  assert not any(m in ('put', 'delete') for m, _ in calls)                 # nothing uploaded or deleted


def test_resumed_draft_skips_files_already_uploaded(tmp_path):
  (tmp_path / 'PMC1.zip').write_bytes(PMC1)
  (tmp_path / 'captions_and_labels.csv').write_bytes(CSV)
  done_md5 = hashlib.md5(PMC1).hexdigest()
  entries = [{'key': 'PMC1.zip', 'size': len(PMC1), 'status': 'completed', 'checksum': 'md5:' + done_md5},
             {'key': 'captions_and_labels.csv', 'size': 5, 'status': 'completed', 'checksum': 'md5:old'}]
  calls = []
  with mock.patch.object(zen.requests, 'Session', return_value=fake_draft_session(tmp_path, entries, calls)):
    zen.create_new_version_draft('T', '5', str(tmp_path), ['PMC1.zip', 'captions_and_labels.csv'], '3.2', '2026-12-22',
                                 draft_id=999, quota_gb=100)
  uploads = [u for m, u in calls if m == 'put' and u.endswith('/content')]
  assert uploads == ['/999/draft/files/captions_and_labels.csv/content']    # PMC1.zip was already there
  assert not any(u.endswith('/versions') for _, u in calls)                 # the same draft, not a new one


def test_broken_download_continues_from_where_it_stopped(tmp_path, monkeypatch):
  import io
  data = bytes(range(256)) * 4000
  info = {'key': 'PMC8.zip', 'size': len(data), 'md5': hashlib.md5(data).hexdigest()}
  calls = []
  class R:
    def __init__(self, start, cut):
      self.status_code = 206 if start else 200
      self.body, self.cut = data[start:], cut
    def iter_content(self, chunk_size=1):
      sent = 0
      while sent < len(self.body):
        if self.cut is not None and sent >= self.cut:
          raise zen.requests.exceptions.ChunkedEncodingError('Response ended prematurely')
        block = self.body[sent:sent + 50000]
        sent += len(block)
        yield block
    def close(self):
      pass
  def get(url, stream=False, timeout=None, headers=None):
    start = int(headers['Range'].split('=')[1].rstrip('-')) if headers and 'Range' in headers else 0
    calls.append(start)
    return R(start, 300000 if len(calls) < 3 else None)       # the first two connections break
  monkeypatch.setattr(zen.requests, 'get', get)
  monkeypatch.setattr(zen.time, 'sleep', lambda s: None)
  path = zen.download_file('5', info, str(tmp_path))
  assert open(path, 'rb').read() == data
  assert calls[0] == 0 and calls[1] > 0 and calls[2] > calls[1]   # each reconnect asks only for the rest
