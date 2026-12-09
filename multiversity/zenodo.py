"""Download a Zenodo record file by file, with MD5 checks and retries.

Zenodo's whole-record archive endpoint (/api/records/<id>/files-archive) now answers
403 Forbidden for this dataset, so files are fetched one at a time from
/api/records/<id>/files/<name>/content instead.
"""
import hashlib
import os
import shutil
import time
from urllib.parse import quote

import requests
from tqdm import tqdm

ZENODO_API = "https://zenodo.org/api/records"
CONCEPT_RECORD_ID = "10079369"


class ZenodoDownloadError(RuntimeError):
  pass


def _get(url, stream=False, timeout=60, retries=3):
  last_error = None
  for attempt in range(retries):
    try:
      response = requests.get(url, stream=stream, timeout=timeout)
      if response.status_code == 200:
        return response
      last_error = f"HTTP {response.status_code} for {url}"
      if response.status_code in (401, 403, 404):
        break  # retrying will not help
    except requests.RequestException as e:
      last_error = f"{type(e).__name__}: {e}"
    time.sleep(2 ** attempt)
  raise ZenodoDownloadError(last_error)


def latest_record_id(concept_id=CONCEPT_RECORD_ID):
  """Return the id of the newest version, given the concept record id."""
  return str(_get(f"{ZENODO_API}/{concept_id}").json()["id"])


def record_files(record_id):
  """Return [{'key', 'size', 'md5'}] for every file in the record."""
  files = _get(f"{ZENODO_API}/{record_id}").json().get("files", [])
  if not files:
    raise ZenodoDownloadError(f"Zenodo record {record_id} lists no files.")
  out = []
  for f in files:
    checksum = f.get("checksum", "")
    out.append({"key": f["key"], "size": f.get("size"), "md5": checksum.split(":", 1)[1] if checksum.startswith("md5:") else None})
  return out


def md5sum(path, chunk=1 << 20):
  h = hashlib.md5()
  with open(path, "rb") as fh:
    for block in iter(lambda: fh.read(chunk), b""):
      h.update(block)
  return h.hexdigest()


def download_file(record_id, file_info, folder, retries=3):
  """Download one file to folder, skipping it if an identical copy is already there."""
  target = os.path.join(folder, file_info["key"])
  if os.path.exists(target) and file_info["md5"] and md5sum(target) == file_info["md5"]:
    return target
  url = f"{ZENODO_API}/{record_id}/files/{quote(file_info['key'])}/content"
  partial = target + ".part"
  for attempt in range(retries):
    response = _get(url, stream=True, timeout=120)
    with open(partial, "wb") as fh, tqdm(total=file_info["size"], unit="B", unit_scale=True, desc=file_info["key"], leave=False) as bar:
      for block in response.iter_content(chunk_size=1 << 20):
        fh.write(block)
        bar.update(len(block))
    if not file_info["md5"] or md5sum(partial) == file_info["md5"]:
      os.replace(partial, target)
      return target
    os.remove(partial)
  raise ZenodoDownloadError(f"{file_info['key']} failed its MD5 check {retries} times.")


def download_record(record_id, folder, unpack_zips=True):
  """Download every file of a Zenodo record into folder and unpack the image zips there."""
  os.makedirs(folder, exist_ok=True)
  files = record_files(record_id)
  print(f"Downloading {len(files)} files from Zenodo record {record_id}.")
  for f in files:
    download_file(record_id, f, folder)
  if unpack_zips:
    for f in files:
      if f["key"].lower().endswith(".zip"):
        path = os.path.join(folder, f["key"])
        shutil.unpack_archive(path, folder)
        os.remove(path)
  return [f["key"] for f in files]
