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
from tqdm.auto import tqdm

from multiversity._http import HEADERS, new_session

ZENODO_API = "https://zenodo.org/api/records"
CONCEPT_RECORD_ID = "10079369"


class ZenodoDownloadError(RuntimeError):
  pass


def _get(url, stream=False, timeout=60, retries=3):
  last_error = None
  for attempt in range(retries):
    try:
      response = requests.get(url, stream=stream, timeout=timeout, headers=HEADERS)
      if response.status_code == 200:
        return response
      last_error = f"HTTP {response.status_code} for {url}"
      if response.status_code == 403:
        last_error += (". Zenodo refused the request. If this keeps happening, try again later, and make sure"
                       " multiversity is up to date: pip install -U git+https://github.com/mauro-nievoff/multiversity")
      if response.status_code in (401, 403, 404):
        break  # retrying will not help
    except requests.RequestException as e:
      last_error = f"{type(e).__name__}: {e}"
    time.sleep(2 ** attempt)
  raise ZenodoDownloadError(last_error)


def latest_record_id(concept_id=CONCEPT_RECORD_ID):
  """Return the id of the newest version, given the concept record id."""
  return str(_get(f"{ZENODO_API}/{concept_id}").json()["id"])


def record_version(record_id):
  """The version label of a record (e.g. '3.1'), or None."""
  try:
    return _get(f"{ZENODO_API}/{record_id}").json().get("metadata", {}).get("version")
  except ZenodoDownloadError:
    return None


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


def download_file(record_id, file_info, folder, retries=3, bar=None, reconnects=20):
  """Download one file to folder, skipping it if an identical copy is already there.
  bar: an existing tqdm bar to advance (one bar for several files); without it the file gets its own bar.
  A broken connection does not start the file again: the download continues from the byte where it stopped
  (up to `reconnects` times); `retries` is how many times a finished file may fail its MD5 check."""
  target = os.path.join(folder, file_info["key"])
  if os.path.exists(target) and file_info["md5"] and md5sum(target) == file_info["md5"]:
    if bar is not None:
      bar.update(file_info["size"] or 0)
    return target
  url = f"{ZENODO_API}/{record_id}/files/{quote(file_info['key'])}/content"
  partial = target + ".part"
  total = file_info["size"] or None
  for attempt in range(retries):
    if os.path.exists(partial):
      os.remove(partial)
    own_bar = bar is None
    progress = tqdm(total=total, unit="B", unit_scale=True, desc=file_info["key"], leave=False) if own_bar else bar
    written, broken = 0, 0
    while True:
      try:
        if written:
          response = requests.get(url, stream=True, timeout=120, headers={**HEADERS, "Range": f"bytes={written}-"})
          if response.status_code != 206:  # the server ignored Range: start this file again
            getattr(response, "close", lambda: None)()
            progress.update(-written)
            written = 0
            response = _get(url, stream=True, timeout=120)
        else:
          response = _get(url, stream=True, timeout=120)
        with open(partial, "ab" if written else "wb") as fh:
          for block in response.iter_content(chunk_size=1 << 20):
            fh.write(block)
            written += len(block)
            progress.update(len(block))
        if total is None or written >= total:
          break
        raise requests.exceptions.ChunkedEncodingError(f"connection closed at byte {written:,} of {total:,}")
      except (requests.RequestException, ZenodoDownloadError) as e:
        broken += 1
        if broken > reconnects:
          raise ZenodoDownloadError(f"{file_info['key']}: the download kept breaking ({e}).") from e
        time.sleep(min(60, 5 * broken))
    if own_bar:
      progress.close()
    elif not (not file_info["md5"] or md5sum(partial) == file_info["md5"]):
      progress.update(-written)
    if not file_info["md5"] or md5sum(partial) == file_info["md5"]:
      os.replace(partial, target)
      return target
  os.remove(partial)
  raise ZenodoDownloadError(f"{file_info['key']} failed its MD5 check {retries} times.")


def download_record(record_id, folder, unpack_zips=True, skip_zips=False):
  """Download every file of a Zenodo record into folder and unpack the image zips there.
  skip_zips=True downloads only the data files (the images can then be fetched on demand, see remote_images)."""
  os.makedirs(folder, exist_ok=True)
  files = record_files(record_id)
  if skip_zips:
    files = [f for f in files if not f["key"].lower().endswith(".zip")]
  with tqdm(total=sum(f["size"] or 0 for f in files), unit="B", unit_scale=True, desc="Downloading") as bar:
    for f in files:
      download_file(record_id, f, folder, bar=bar)
  if unpack_zips:
    for f in files:
      if f["key"].lower().endswith(".zip"):
        path = os.path.join(folder, f["key"])
        shutil.unpack_archive(path, folder)
        os.remove(path)
  return [f["key"] for f in files]


# ---------- Creating a new version (for maintainers) ----------

def _check(response, step):
  if not 200 <= response.status_code < 300:
    raise ZenodoDownloadError(f"{step} failed: HTTP {response.status_code} {response.text[:500]}")
  return response


def create_new_version_draft(token, record_id, upload_dir, files_to_replace, version, publication_date, description=None,
                             draft_id=None, quota_gb=50):
  """Create a draft of a new version of a published record, without publishing it.

  The draft starts with the files of record_id (imported, not re-uploaded); the files named in
  files_to_replace are deleted from it and uploaded again from upload_dir, and their MD5 is checked.
  The version and publication date (and optionally the description) are updated.
  Returns the draft's web address, where it can be reviewed and published by hand.
  token needs the deposit:write and deposit:actions scopes.

  Records hold 50 GB by default. If the new version is larger than quota_gb, nothing is uploaded: the draft is
  created, the size it needs is printed, and you give the draft more storage on its Zenodo page; then call again
  with draft_id (the number printed) and quota_gb (the storage you assigned). With draft_id, files already uploaded
  with the right checksum are skipped, so an interrupted upload continues where it stopped.
  """
  session = new_session()
  session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})

  if draft_id is None:
    draft = _check(session.post(f"{ZENODO_API}/{record_id}/versions", timeout=120), "Creating the new version").json()
    draft_id = draft["id"]
    print(f"Draft {draft_id} created.")
    draft_api = f"{ZENODO_API}/{draft_id}/draft"
    imported = _check(session.post(f"{draft_api}/actions/files-import", timeout=600), "Importing the previous files").json()
    print(f"Imported {len(imported.get('entries', []))} files from version {record_id}.")
  draft_api = f"{ZENODO_API}/{draft_id}/draft"
  url = f"https://zenodo.org/uploads/{draft_id}"
  entries = {e["key"]: e for e in _check(session.get(f"{draft_api}/files", timeout=120), "Listing the draft files").json().get("entries", [])}

  # Size of the new version: the files kept from the previous version plus the new ones
  local_sizes = {key: os.path.getsize(os.path.join(upload_dir, key)) for key in files_to_replace}
  kept = sum(e.get("size", 0) for key, e in entries.items() if key not in local_sizes)
  total_gb = (kept + sum(local_sizes.values())) / 1e9
  print(f"The new version needs {total_gb:.1f} GB.")
  if total_gb > quota_gb:
    need = int(total_gb) + 2
    print(f"That is more than this draft's {quota_gb} GB, so nothing was uploaded yet.\n"
          f"1. Open {url}\n"
          f"2. In the Files section, give the draft more storage quota: at least {need} GB.\n"
          f"3. Run this again with draft_id={draft_id!r} and quota_gb={need} (the storage you assigned).")
    return url

  local_md5 = {}
  for key in files_to_replace:
    entry = entries.get(key)
    if entry is not None and entry.get("status") == "completed":
      local_md5[key] = md5sum(os.path.join(upload_dir, key))
      if str(entry.get("checksum", "")).replace("md5:", "") == local_md5[key]:
        print(f"{key} is already uploaded.")
        continue
    if entry is not None:
      _check(session.delete(f"{draft_api}/files/{quote(key)}", timeout=120), f"Deleting {key}")
    _check(session.post(f"{draft_api}/files", json=[{"key": key}], timeout=120), f"Registering {key}")
    path = os.path.join(upload_dir, key)
    print(f"Uploading {key} ({local_sizes[key] / 1e6:.1f} MB)...")
    with open(path, "rb") as fh:
      _check(session.put(f"{draft_api}/files/{quote(key)}/content", data=fh, headers={"Content-Type": "application/octet-stream"}, timeout=3600 * 6), f"Uploading {key}")
    committed = _check(session.post(f"{draft_api}/files/{quote(key)}/commit", timeout=600), f"Finishing {key}").json()
    remote_md5 = str(committed.get("checksum", "")).replace("md5:", "")
    if remote_md5 and remote_md5 != (local_md5.get(key) or md5sum(path)):
      raise ZenodoDownloadError(f"{key}: Zenodo's checksum {remote_md5} does not match the local file.")

  record = _check(session.get(draft_api, timeout=120), "Reading the draft").json()
  metadata = record["metadata"]
  metadata["version"] = version
  metadata["publication_date"] = publication_date
  if description:
    metadata["description"] = description
  body = {key: record[key] for key in ("access", "files", "pids", "custom_fields") if key in record}
  body["metadata"] = metadata
  # Zenodo sometimes answers this update with an internal error (HTTP 500); retry, then try with the metadata alone.
  response = None
  for attempt, payload in enumerate([body, body, {"access": body.get("access"), "files": body.get("files"), "metadata": metadata}]):
    if attempt:
      time.sleep(10 * attempt)
    response = session.put(draft_api, json={k: v for k, v in payload.items() if v is not None}, timeout=120)
    if 200 <= response.status_code < 300:
      break
  if not 200 <= response.status_code < 300:
    print(f"The files are uploaded, but Zenodo did not accept the new version and date (HTTP {response.status_code}). "
          f"Set them by hand on the draft: {url}")
    return url
  print(f"Draft ready, not published: {url}")
  return url
