"""Fetch individual images from the image zips of a Zenodo record, without downloading whole zips.

Zenodo serves byte ranges of a file (HTTP 206), so the zip's table of contents (central directory) is read once,
and then only the bytes of the images a subset needs are requested. Images that sit close together in the zip are
fetched in one request, and requests are spaced out (Zenodo limits how many requests a visitor may make), so a
subset of a few thousand images takes a few dozen to a few hundred requests. When a subset needs most of a zip,
the whole zip is downloaded instead.
"""
import io
import json
import os
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import zipfile
import zlib
from urllib.parse import quote

import requests
from tqdm.auto import tqdm

from multiversity.zenodo import ZENODO_API, ZenodoDownloadError, download_file, record_files
from multiversity._http import new_session

LOCAL_HEADER = struct.Struct('<IHHHHHIIIHH')  # 30 bytes
LOCAL_HEADER_SIGNATURE = 0x04034b50
HEADER_MARGIN = 1024  # room for the local header's name and extra field, which can differ from the central directory


class _RangeReader(io.RawIOBase):
  """A seekable, read-only file over HTTP range requests, used only to let zipfile read the central directory."""

  def __init__(self, fetch, size, block = 8 << 20):
    self._fetch, self.size, self.block, self.pos, self._cache = fetch, size, block, 0, {}

  def readable(self):
    return True

  def seekable(self):
    return True

  def tell(self):
    return self.pos

  def seek(self, offset, whence = 0):
    self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
    return self.pos

  def read(self, n = -1):
    if n is None or n < 0:
      n = self.size - self.pos
    end = min(self.pos + n, self.size)
    out = bytearray()
    while self.pos < end:
      index = self.pos // self.block
      if index not in self._cache:
        start = index * self.block
        self._cache[index] = self._fetch(start, min(start + self.block, self.size) - 1)
      data = self._cache[index]
      offset = self.pos - index * self.block
      chunk = data[offset:offset + (end - self.pos)]
      out += chunk
      self.pos += len(chunk)
    return bytes(out)


class RemoteImages:
  """Image files of a MultiCaRe Zenodo record, fetched on demand into folder (as folder/PMCn/PMCnm/<file>)."""

  def __init__(self, record_id, folder, min_interval = 1.0, max_gap = 1 << 20, whole_zip_share = 0.35, workers = 4, session = None):
    self.record_id, self.folder = str(record_id), folder
    self.min_interval, self.max_gap, self.whole_zip_share, self.workers = min_interval, max_gap, whole_zip_share, workers
    self._shared_session = session
    self._local = threading.local()
    self._pace = threading.Lock()
    self._last_request = 0.0
    self._zips = None
    self._indexes = {}

  # ---- HTTP ----

  @property
  def session(self):
    if self._shared_session is not None:
      return self._shared_session
    if not hasattr(self._local, 'session'):
      self._local.session = new_session()
    return self._local.session

  def _url(self, key):
    return f"{ZENODO_API}/{self.record_id}/files/{quote(key)}/content"

  def _get_range(self, key, start, end, retries = 6):
    """Bytes start..end (inclusive) of a file of the record, paced and retried."""
    last = None
    for attempt in range(retries):
      with self._pace:  # requests start at least min_interval apart, whatever the number of workers
        wait = self.min_interval - (time.time() - self._last_request)
        if wait > 0:
          time.sleep(wait)
        self._last_request = time.time()
      try:
        r = self.session.get(self._url(key), headers = {'Range': f'bytes={start}-{end}'}, timeout = 300)
        if r.status_code == 206 and len(r.content) == end - start + 1:
          return r.content
        last = f'HTTP {r.status_code}'
        if r.status_code == 429:  # too many requests: wait as Zenodo asks, or back off
          time.sleep(float(r.headers.get('Retry-After', 2 ** (attempt + 2))))
          continue
        if r.status_code in (401, 403, 404):
          break
      except requests.RequestException as e:
        last = f'{type(e).__name__}: {e}'
      time.sleep(2 ** attempt)
    raise ZenodoDownloadError(f'Could not read bytes {start}-{end} of {key}: {last}')

  # ---- zip tables of contents ----

  def zips(self):
    if self._zips is None:
      self._zips = {f['key']: f for f in record_files(self.record_id) if f['key'].lower().endswith('.zip')}
    return self._zips

  def _index_path(self, key):
    return os.path.join(self.folder, '.remote_index', f'{self.record_id}_{key}.json')

  def index(self, key):
    """{file name: [header_offset, compress_size, compress_type, crc]} for one zip, read once and cached on disk."""
    if key in self._indexes:
      return self._indexes[key]
    path = self._index_path(key)
    if os.path.exists(path):
      with open(path) as fh:
        self._indexes[key] = json.load(fh)
      return self._indexes[key]
    size = self.zips()[key]['size']
    reader = _RangeReader(lambda s, e: self._get_range(key, s, e), size)
    with zipfile.ZipFile(reader) as zf:
      entries = {os.path.basename(zi.filename): [zi.header_offset, zi.compress_size, zi.compress_type, zi.CRC]
                 for zi in zf.infolist() if not zi.is_dir()}
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path, 'w') as fh:
      json.dump(entries, fh)
    self._indexes[key] = entries
    return entries

  # ---- fetching ----

  @staticmethod
  def zip_for(file_name):
    return f'{file_name[:4]}.zip'

  def local_path(self, file_name):
    return os.path.join(self.folder, file_name[:4], file_name[:5], file_name)

  def missing(self, file_names):
    return [f for f in dict.fromkeys(file_names) if not os.path.exists(self.local_path(f))]

  def _spans(self, entries):
    """Group (name, offset, size) entries sorted by offset into requests, joining neighbours closer than max_gap."""
    spans = []
    for name, (offset, csize, ctype, crc) in sorted(entries, key = lambda e: e[1][0]):
      end = offset + 30 + HEADER_MARGIN + csize
      if spans and offset - spans[-1]['end'] <= self.max_gap:
        spans[-1]['end'] = max(spans[-1]['end'], end)
        spans[-1]['members'].append((name, offset, csize, ctype, crc))
      else:
        spans.append({'start': offset, 'end': end, 'members': [(name, offset, csize, ctype, crc)]})
    return spans

  def _extract(self, data, base, name, offset, csize, ctype, crc):
    pos = offset - base
    sig, _, _, _, _, _, _, _, _, n, m = LOCAL_HEADER.unpack_from(data, pos)
    if sig != LOCAL_HEADER_SIGNATURE:
      raise ZenodoDownloadError(f'{name}: unexpected zip header.')
    start = pos + 30 + n + m
    raw = data[start:start + csize]
    if len(raw) != csize:
      return None  # the local header was longer than expected; fetched again on its own
    content = raw if ctype == zipfile.ZIP_STORED else zlib.decompress(raw, -15) if ctype == zipfile.ZIP_DEFLATED else None
    if content is None:
      raise ZenodoDownloadError(f'{name}: unsupported compression ({ctype}).')
    if zlib.crc32(content) & 0xffffffff != crc:
      raise ZenodoDownloadError(f'{name}: checksum mismatch.')
    return content

  def _save(self, name, content):
    path = self.local_path(name)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path + '.part', 'wb') as fh:
      fh.write(content)
    os.replace(path + '.part', path)

  def _download_whole_zip(self, key):
    info = self.zips()[key]
    tqdm.write(f'   📦 {key}: this subset needs a large part of it, so the whole file is downloaded ({info["size"] / 1e9:.1f} GB).')
    path = download_file(self.record_id, info, self.folder)
    shutil.unpack_archive(path, self.folder)
    os.remove(path)

  def fetch(self, file_names):
    """Make sure every image in file_names is in folder; returns the names that are not in the record."""
    missing = self.missing(file_names)
    if not missing:
      return []
    by_zip = {}
    for name in missing:
      by_zip.setdefault(self.zip_for(name), []).append(name)
    not_found = []
    bar = tqdm(total = len(missing), unit = 'image', desc = 'Fetching images')
    for key, names in sorted(by_zip.items()):
      if key not in self.zips():
        not_found += names
        continue
      index = self.index(key)
      entries = [(n, index[n]) for n in names if n in index]
      not_found += [n for n in names if n not in index]
      bar.update(len(names) - len(entries))
      if not entries:
        continue
      spans = self._spans(entries)
      wanted = sum(s['end'] - s['start'] for s in spans)
      if wanted > self.whole_zip_share * self.zips()[key]['size']:
        self._download_whole_zip(key)
        bar.update(len(entries))
        continue
      size = self.zips()[key]['size']

      def get_span(span):
        data = self._get_range(key, span['start'], min(span['end'], size) - 1)
        for name, offset, csize, ctype, crc in span['members']:
          content = self._extract(data, span['start'], name, offset, csize, ctype, crc)
          if content is None:
            single = self._get_range(key, offset, min(offset + 30 + (64 << 10) + csize, size) - 1)
            content = self._extract(single, offset, name, offset, csize, ctype, crc)
          self._save(name, content)
        return len(span['members'])

      with ThreadPoolExecutor(max_workers = max(1, self.workers)) as pool:
        for done in pool.map(get_span, spans):
          bar.update(done)
    bar.close()
    if not_found:
      print(f'⚠️ {len(not_found)} images are not in this version of the dataset, e.g. {not_found[:3]}')
    return not_found
