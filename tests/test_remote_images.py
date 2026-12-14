import io
import os
import random
import zipfile

import requests

import multiversity.remote_images as ri


def make_zip(n=60, seed=0):
  """A zip laid out like the release: PMC1/PMC12/<file>.webp, some stored, some deflated, of varied sizes."""
  rng = random.Random(seed)
  buf = io.BytesIO()
  files = {}
  with zipfile.ZipFile(buf, 'w') as zf:
    for i in range(n):
      name = f'PMC12{i:06d}_fig{i}_undivided_1_1.webp'
      content = bytes(rng.getrandbits(8) for _ in range(rng.randint(200, 30000)))
      if i % 3 == 0:
        content = b'A' * 5000 + content  # compressible
      files[name] = content
      zf.writestr(f'PMC1/PMC12/{name}', content, compress_type=zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)
  return buf.getvalue(), files


class FakeZenodo:
  def __init__(self, blobs):
    self.blobs = blobs  # key -> bytes
    self.calls = []

  def get(self, url, headers=None, timeout=None):
    key = url.split('/files/')[1].split('/content')[0]
    data = self.blobs[key]
    start, end = (int(x) for x in headers['Range'].split('=')[1].split('-'))
    self.calls.append((key, start, end))
    r = requests.Response()
    r.status_code = 206
    r._content = data[start:end + 1]
    return r


def make_remote(tmp_path, monkeypatch, n=60, **kw):
  blob, files = make_zip(n)
  fake = FakeZenodo({'PMC1.zip': blob})
  monkeypatch.setattr(ri, 'record_files', lambda rid: [{'key': 'PMC1.zip', 'size': len(blob), 'md5': None},
                                                       {'key': 'cases.parquet', 'size': 10, 'md5': None}])
  remote = ri.RemoteImages('123', str(tmp_path), min_interval=0, session=fake, **kw)
  return remote, fake, files, blob


def test_fetches_only_the_requested_images(tmp_path, monkeypatch):
  remote, fake, files, blob = make_remote(tmp_path, monkeypatch, max_gap=0)
  wanted = sorted(files)[::7]
  assert remote.fetch(wanted + ['PMC12999999_missing.webp']) == ['PMC12999999_missing.webp']
  for name in wanted:
    with open(remote.local_path(name), 'rb') as fh:
      assert fh.read() == files[name]
  not_wanted = sorted(set(files) - set(wanted))
  assert not any(os.path.exists(remote.local_path(n)) for n in not_wanted)
  image_bytes = sum(end - start + 1 for key, start, end in fake.calls[2:])
  assert image_bytes < 0.6 * len(blob)  # far less than the whole zip


def test_neighbours_share_one_request_and_index_is_cached(tmp_path, monkeypatch):
  remote, fake, files, blob = make_remote(tmp_path, monkeypatch, max_gap=1 << 30, whole_zip_share=2)
  first = sorted(files)[:5]
  remote.fetch(first)
  index_calls = len([c for c in fake.calls if c[1] >= len(blob) - (8 << 20) or c[1] == 0])
  assert len(fake.calls) - index_calls <= 1 or len(fake.calls) <= 3
  # A new object reuses the table of contents saved on disk instead of reading it again.
  remote2, fake2, _, _ = make_remote(tmp_path, monkeypatch, max_gap=1 << 30, whole_zip_share=2)
  remote2._shared_session = fake
  calls_before = len(fake.calls)
  remote2.fetch(sorted(files)[5:8])
  assert len(fake.calls) - calls_before == 1
  assert remote2.fetch(first) == [] and len(fake.calls) - calls_before == 1  # already there: nothing fetched


def test_whole_zip_when_most_of_it_is_needed(tmp_path, monkeypatch):
  remote, fake, files, blob = make_remote(tmp_path, monkeypatch)
  used = []

  def fake_download(record_id, info, folder):
    used.append(info['key'])
    path = os.path.join(folder, info['key'])
    with open(path, 'wb') as fh:
      fh.write(blob)
    return path

  monkeypatch.setattr(ri, 'download_file', fake_download)
  remote.fetch(sorted(files))
  assert used == ['PMC1.zip']
  assert all(open(remote.local_path(n), 'rb').read() == files[n] for n in files)


def test_retries_when_zenodo_asks_to_slow_down(tmp_path, monkeypatch):
  remote, fake, files, blob = make_remote(tmp_path, monkeypatch, max_gap=0)
  real_get = fake.get
  state = {'n': 0}

  def flaky(url, headers=None, timeout=None):
    state['n'] += 1
    if state['n'] == 3:
      r = requests.Response(); r.status_code = 429; r.headers['Retry-After'] = '0'; r._content = b''
      return r
    return real_get(url, headers=headers, timeout=timeout)

  fake.get = flaky
  monkeypatch.setattr(ri.time, 'sleep', lambda s: None)
  name = sorted(files)[10]
  remote.fetch([name])
  assert open(remote.local_path(name), 'rb').read() == files[name]


def test_dataset_fetches_only_missing_images_of_a_subset(tmp_path, monkeypatch):
  import multiversity.multicare_dataset as md
  asked = []

  class StubRemote:
    def __init__(self, record_id, folder):
      self.record_id = record_id
    def fetch(self, names):
      asked.append((self.record_id, list(names)))
      return []

  monkeypatch.setattr(md, 'RemoteImages', StubRemote)
  mdc = md.MedicalDatasetCreator.__new__(md.MedicalDatasetCreator)
  mdc.whole_dataset_path, mdc.version_id, mdc._remote = str(tmp_path), '25170474', None
  have = 'PMC12000001_a_1_1.webp'
  os.makedirs(tmp_path / 'PMC1' / 'PMC12')
  (tmp_path / 'PMC1' / 'PMC12' / have).write_bytes(b'x')
  mdc._ensure_images([have, 'PMC13000002_b_1_1.webp', 'PMC13000002_b_1_1.webp'])
  assert asked == [('25170474', ['PMC13000002_b_1_1.webp'])]


def test_data_files_only_download(tmp_path, monkeypatch):
  import multiversity.zenodo as zen
  got = []
  monkeypatch.setattr(zen, 'record_files', lambda rid: [{'key': 'cases.parquet', 'size': 1, 'md5': None},
                                                        {'key': 'PMC1.zip', 'size': 1, 'md5': None}])
  monkeypatch.setattr(zen, 'download_file', lambda rid, f, folder, bar=None: got.append(f['key']))
  zen.download_record('1', str(tmp_path), skip_zips=True)
  assert got == ['cases.parquet']


def test_parallel_workers_fetch_everything_correctly(tmp_path, monkeypatch):
  remote, fake, files, blob = make_remote(tmp_path, monkeypatch, n=120, max_gap=0, workers=4, whole_zip_share=2)
  wanted = sorted(files)[::2]
  assert remote.fetch(wanted) == []
  assert all(open(remote.local_path(n), 'rb').read() == files[n] for n in wanted)
