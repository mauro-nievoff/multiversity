"""Videos from the supplementary material of MultiCaRe case reports.

Each video gets its link in PMC's open-access bucket, the case it belongs to (cited in that case's text, or the only case
of its article), its caption, format, size, duration and resolution, class labels from frames classified with the
MultiCaRe classifier, and one sample frame. Videos with any frame classified as a medical photograph are left out,
because they may show the patient's face, and so are videos whose frames are mostly charts. The sample frames are kept
in one folder per class (radiology: one per radiology class), so that they can be browsed by class. The videos are not published, only their links; to get the frames, ffmpeg
reads them from the URL without downloading the whole file (a video is downloaded only when that fails).

Every step saves its progress in `folder` (e.g. on Google Drive) and resumes where it stopped:

  vc = VideoCollector(folder)
  vc.scan(article_ids)                        # list each article's files; read the XML of the articles with videos
  vc.process()                                # frames, classification, sample frames (a GPU makes it much faster)
  vc.build(output_dir, cases_parquet, metadata_parquet)   # videos.parquet and sample_video_frames.zip
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from multiversity._http import HEADERS

BUCKET = 'https://pmc-oa-opendata.s3.amazonaws.com'
VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.wmv', '.mpg', '.mpeg', '.m4v', '.webm', '.flv', '.3gp', '.mkv', '.ogv', '.qt')
XLINK = '{http://www.w3.org/1999/xlink}href'
SAMPLE_FRAMES = 'sample_video_frames'

# Radiology classes of the videos, from the classifier's subtypes
RADIOLOGY_CLASS = {'ct': 'ct', 'mri': 'mri', 'x_ray': 'x_ray', 'ultrasound': 'ultrasound', 'tractography': 'tractography',
                   'pet': 'nuclear_medicine', 'spect': 'nuclear_medicine', 'scintigraphy': 'nuclear_medicine',
                   'nuclear_medicine': 'nuclear_medicine'}
EXCLUDED_TYPE = 'medical_photograph'   # in any frame: may show the patient's face
EXCLUDED_MAJORITY = {'chart'}           # as the video's type: not images of the patient

VIDEO_COLUMNS = ['video_id', 'article_id', 'case_id', 'file_name', 'video_link', 'article_link', 'caption', 'image_type',
                 'radiology_class', 'format', 'size_mb', 'duration_s', 'width', 'height', 'license', 'sample_frame']


# ---------- Finding the videos of an article ----------

def is_video_name(name):
  return str(name).lower().split('?')[0].endswith(VIDEO_EXTENSIONS)


def parse_listing(xml_text):
  '''(key, size) of every file in an S3 listing.'''
  out = []
  for block in re.findall(r'<Contents>(.*?)</Contents>', xml_text, re.S):
    key = re.search(r'<Key>([^<]+)</Key>', block)
    size = re.search(r'<Size>(\d+)</Size>', block)
    if key:
      out.append((key.group(1), int(size.group(1)) if size else None))
  return out


def newest_version(files):
  '''(prefix, {file name: (key, size)}) of the newest version of an article.'''
  def version(key):
    try:
      return int(key.split('/')[0].rsplit('.', 1)[-1])
    except ValueError:
      return 0
  if not files:
    return '', {}
  newest = max(version(k) for k, _ in files)
  chosen = [(k, s) for k, s in files if version(k) == newest]
  return chosen[0][0].split('/')[0], {k.split('/')[-1]: (k, s) for k, s in chosen}


def _text(element):
  return ' '.join(' '.join(element.itertext()).split()) if element is not None else ''


def videos_in_xml(xml_bytes):
  '''One dict per video file mentioned in an article's JATS XML: href, mimetype, label, caption, element id and the texts of the references to it.'''
  from lxml import etree
  root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True))
  if root is None:
    return []
  xrefs = {}
  for xref in root.iter('xref'):
    for rid in (xref.get('rid') or '').split():
      xrefs.setdefault(rid, []).append(xref)
  videos, seen = [], set()
  for element in root.iter('media', 'supplementary-material'):
    href = element.get(XLINK) or ''
    mimetype = (element.get('mimetype') or '').lower()
    if not href or href in seen or not (is_video_name(href) or mimetype == 'video'):
      continue
    seen.add(href)
    label, caption, element_id = _text(element.find('label')), _text(element.find('caption')), element.get('id') or ''
    parent = element.getparent()
    if parent is not None and parent.tag == 'supplementary-material' and element.tag == 'media':
      label = label or _text(parent.find('label'))
      caption = caption or _text(parent.find('caption'))
      element_id = element_id or parent.get('id') or ''
    refs = xrefs.get(element_id, []) if element_id else []
    videos.append({'href': href, 'mimetype': mimetype, 'label': label, 'caption': caption, 'element_id': element_id,
                   'xref_texts': sorted({_text(x) for x in refs if _text(x)}), 'in_xml': True})
  return videos


# ---------- Linking a video to a case ----------

_MENTION = re.compile(r'\b(?:video|movie|clip)s?\b\.?\s*((?:S?\d+[a-z]?\b(?:\s*(?:,|;|and|&|-|–|—|to)\s*(?=S?\d))?)+)', re.I)
_NUMBER_IN_NAME = re.compile(r'(?:\b|_)(?:video|movie|clip)[\s_-]*S?(\d+)(?!\d)', re.I)


def video_number(video):
  '''The video's own number: from its label or caption ("Video 1", "Movie S2"), from a reference that is only a number
  or "Video N", or from its file name ("Video2.mp4", "movie_S1.avi"). None if there is none.'''
  for text in (video.get('label') or '', video.get('caption') or ''):
    m = _NUMBER_IN_NAME.search(text)
    if m:
      return int(m.group(1))
  for ref in video.get('xref_texts') or []:
    m = re.fullmatch(r'\s*(?:(?:supplementa(?:ry|l)\s+)?(?:video|movie|clip)\s*)?S?(\d+)[a-z]?\s*', ref, re.I)
    if m:
      return int(m.group(1))
  m = _NUMBER_IN_NAME.search(os.path.basename(video.get('href') or ''))
  return int(m.group(1)) if m else None


def cited_numbers(case_text):
  '''Every video number a case text cites: "Supplementary Videos 1, 2", "Videos 3-5", "video 1", "Movie S1 and S2".'''
  numbers = set()
  for m in _MENTION.finditer(case_text or ''):
    previous, in_range = None, False
    for number, dash in re.findall(r'S?(\d+)|(-|–|—|to)', m.group(1), re.I):
      if dash:
        in_range = True
        continue
      n = int(number)
      if in_range and previous is not None and 0 < n - previous <= 50:
        numbers.update(range(previous, n + 1))
      numbers.add(n)
      previous, in_range = n, False
  return numbers


def _cites_phrase(case_text, video):
  '''For references with words that are not "Video N", e.g. "Additional file 2".'''
  strings = set(video.get('xref_texts') or []) | ({video['label'].rstrip('.:')} if video.get('label') else set())
  for s in strings:
    if re.search(r'[A-Za-z]', s) and len(s) >= 4 and re.search(r'(?<![\w])' + re.escape(s) + r'(?![\w])', case_text or '', re.I):
      return True
  return False


def link_case(video, cases):
  '''case_id of the case that cites the video, or of the only case of the article; None if neither (several cases and
  no citation, several cases citing it, or no case). cases: list of {'case_id', 'case_text'}.'''
  n = video_number(video)
  cited = [c['case_id'] for c in cases if n is not None and n in cited_numbers(c.get('case_text'))]
  if not cited:
    cited = [c['case_id'] for c in cases if _cites_phrase(c.get('case_text'), video)]
  if len(cited) == 1:
    return cited[0]
  if not cited and len(cases) == 1:
    return cases[0]['case_id']
  return None


# ---------- Classes from the frames ----------

def _norm(value):
  return str(value).strip().lower().replace(' ', '_') if value is not None and str(value) not in ('', 'None', 'nan') else None


def _majority(values):
  values = [v for v in values if v]
  return Counter(values).most_common(1)[0][0] if values else None


def summarize_frames(frame_types, frame_subtypes):
  '''(status, image_type, radiology_class) of a video, from the classes of its frames. status is 'ok',
  'excluded_medical_photograph' (any frame is a medical photograph) or 'excluded_chart' (the video's type is chart).
  The type is the most common type of the frames; the radiology class, the most common class among its radiology frames.'''
  types = [_norm(t) for t in frame_types]
  if EXCLUDED_TYPE in types:
    return 'excluded_medical_photograph', None, None
  image_type = _majority(types)
  if image_type in EXCLUDED_MAJORITY:
    return f'excluded_{image_type}', image_type, None
  radiology_class = None
  if image_type == 'radiology':
    radiology_class = _majority([RADIOLOGY_CLASS.get(_norm(s)) for t, s in zip(types, frame_subtypes) if t == 'radiology'])
  return 'ok', image_type, radiology_class


def pick_sample_frame(frame_types, frame_subtypes, image_type, radiology_class=None):
  '''Index of the sample frame: one of the classified frames, with the video's type (and radiology class), the one
  closest to the middle of the video.'''
  candidates = [i for i, t in enumerate(frame_types) if _norm(t) == image_type
                and (radiology_class is None or RADIOLOGY_CLASS.get(_norm(frame_subtypes[i])) == radiology_class)]
  if not candidates:
    return None
  middle = (len(frame_types) - 1) / 2
  return min(candidates, key=lambda i: (abs(i - middle), i))


def sample_frame_path(video_id, image_type, radiology_class=None):
  '''One folder per type; radiology has one folder per radiology class ('other' if it has none).'''
  if image_type == 'radiology':
    return f'{SAMPLE_FRAMES}/radiology/{radiology_class or "other"}/{video_id}.webp'
  return f'{SAMPLE_FRAMES}/{image_type}/{video_id}.webp'


def _old_sample_frame_path(video_id):
  '''Where 2.7.0 saved sample frames (nested by id), to move them to the class folders.'''
  return f'{SAMPLE_FRAMES}/{video_id[:4]}/{video_id[:5]}/{video_id}.webp'


# ---------- ffmpeg ----------

def probe(source, timeout=120):
  '''Duration, resolution and format of a video (a URL or a file), or None if ffprobe can't read it.'''
  try:
    r = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', source],
                       capture_output=True, text=True, timeout=timeout)
    info = json.loads(r.stdout or '{}')
  except (subprocess.TimeoutExpired, ValueError):
    return None
  video = next((s for s in info.get('streams', []) if s.get('codec_type') == 'video'), None)
  if not video:
    return None
  duration = float(info.get('format', {}).get('duration') or video.get('duration') or 0)
  return {'duration_s': round(duration, 2), 'width': video.get('width'), 'height': video.get('height')}


def extract_frames(source, duration, out_paths, timeout=120):
  '''One frame per output path, spread over the video (the middle of each of len(out_paths) equal parts). Returns the paths written.'''
  n = len(out_paths)
  times = [duration * (k + 0.5) / n for k in range(n)] if duration > 0 else [0] * n
  written = []
  for t, path in zip(times, out_paths):
    try:
      subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.2f}', '-i', source, '-frames:v', '1', '-q:v', '2', path],
                     capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
      continue
    if os.path.exists(path) and os.path.getsize(path) > 0:
      written.append(path)
  return written


# ---------- The collector ----------

class VideoCollector:

  def __init__(self, folder):
    self.folder = folder
    os.makedirs(folder, exist_ok=True)
    self.scan_path = os.path.join(folder, 'scan.jsonl')
    self.processed_path = os.path.join(folder, 'processed.jsonl')
    self.frames_folder = os.path.join(folder, SAMPLE_FRAMES)
    self._local = threading.local()

  # --- HTTP ---

  def _get(self, url, timeout=60):
    if not hasattr(self._local, 'session'):
      self._local.session = requests.Session()
      self._local.session.headers.update(HEADERS)
    for attempt in range(4):
      try:
        r = self._local.session.get(url, timeout=timeout)
        if r.status_code not in (429, 500, 502, 503, 504):
          return r
      except requests.RequestException:
        pass
      time.sleep(3 * (attempt + 1))
    raise IOError(f'No answer from {url}')

  def _source(self, video):
    return f"{BUCKET}/{video['s3_key']}"

  # --- 1. Scan ---

  def scan_article(self, pmcid):
    try:
      r = self._get(f'{BUCKET}/?list-type=2&prefix={pmcid}.')
      if r.status_code != 200:
        return {'article_id': pmcid, 'status': 'error', 'error': f'listing HTTP {r.status_code}'}
      prefix, files = newest_version(parse_listing(r.text))
      if not files:
        return {'article_id': pmcid, 'status': 'not_in_bucket'}
      video_files = [n for n in files if is_video_name(n)]
      if not video_files:
        return {'article_id': pmcid, 'status': 'no_video'}
      xml_name = f'{prefix}.xml' if f'{prefix}.xml' in files else next((n for n in files if n.endswith('.xml')), None)
      videos = videos_in_xml(self._get(f'{BUCKET}/{files[xml_name][0]}').content) if xml_name else []
      in_xml = {os.path.basename(v['href']).lower() for v in videos}
      for n in sorted(video_files):   # video files in the bucket that the XML doesn't mention
        if n.lower() not in in_xml:
          videos.append({'href': n, 'mimetype': '', 'label': '', 'caption': '', 'element_id': '', 'xref_texts': [], 'in_xml': False})
      by_name = {n.lower(): ks for n, ks in files.items()}
      for i, v in enumerate(videos, 1):
        v['video_id'] = f'{pmcid}_vid{i:02d}'
        v['s3_key'], v['size_bytes'] = by_name.get(os.path.basename(v['href']).lower(), (None, None))
      return {'article_id': pmcid, 'status': 'video', 'videos': videos}
    except Exception as e:
      return {'article_id': pmcid, 'status': 'error', 'error': str(e)[:200]}

  def _scanned(self):
    if not os.path.exists(self.scan_path):
      return []
    out = []
    with open(self.scan_path) as fh:
      for line in fh:
        try:
          record = json.loads(line)
        except ValueError:
          continue   # a line cut by a crash
        if record.get('status') != 'error':
          out.append(record)
    return out

  def scan(self, article_ids, workers=16, batch_size=1000):
    '''Lists each article's files in the bucket (one request) and reads the XML of the articles with videos. Resumable;
    articles that failed are tried again on the next run.'''
    done = {r['article_id'] for r in self._scanned()}
    pending = [a for a in article_ids if a not in done]
    print(f'Scanning {len(pending):,} articles for videos ({len(done):,} already scanned).')
    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
      for start in range(0, len(pending), batch_size):
        results = list(pool.map(self.scan_article, pending[start:start + batch_size]))
        with open(self.scan_path, 'a') as fh:
          fh.write(''.join(json.dumps(r) + '\n' for r in results if r['status'] != 'error'))
        errors = sum(r['status'] == 'error' for r in results)
        print(f'  {min(start + batch_size, len(pending)):,}/{len(pending):,} · {errors} errors in this batch · {time.time() - started:.0f} s')
    return self.scan_stats()

  def scan_stats(self):
    scanned = self._scanned()
    videos = [v for r in scanned if r['status'] == 'video' for v in r['videos']]
    stats = {'articles_scanned': len(scanned), 'articles_with_videos': sum(r['status'] == 'video' for r in scanned),
             'videos': len(videos), 'videos_in_bucket': sum(v['s3_key'] is not None for v in videos)}
    print(stats)
    return stats

  def _videos(self):
    return [v for r in self._scanned() if r['status'] == 'video' for v in r['videos'] if v.get('s3_key')]

  # --- 2. Frames, classes and sample frames ---

  def _setup_classifier(self, classifier_dir):
    from huggingface_hub import snapshot_download
    from multiversity.multicare_creator import _patch_classifier_pipeline, _gpu_available
    if not os.path.exists(os.path.join(classifier_dir, 'pipeline.py')):
      snapshot_download(repo_id='mauro-nievoff/MultiCaReClassifier', local_dir=classifier_dir)
      _patch_classifier_pipeline(os.path.join(classifier_dir, 'pipeline.py'))
    self.classifier_dir = classifier_dir
    print('The classifier runs on ' + ('GPU.' if _gpu_available() else 'CPU (slow: a GPU runtime is much faster).'))

  def _classify(self, paths):
    '''{file name: (image_type, image_subtype)} for frames (all in one folder). A batch that fails is split in halves,
    so that a frame the classifier can't read is left out instead of stopping the run.'''
    if not paths:
      return {}
    batch = tempfile.mkdtemp(dir=self.classifier_dir)
    for p in paths:
      os.symlink(os.path.abspath(p), os.path.join(batch, os.path.basename(p)))
    output = os.path.join(self.classifier_dir, 'video_frames.json')
    result = subprocess.run([sys.executable, '-m', 'multiversity._classify_batch', batch, 'MultiCaReClassifier/models', output,
                             self.classifier_dir], capture_output=True, text=True, cwd=self.classifier_dir)
    shutil.rmtree(batch, ignore_errors=True)
    if result.returncode != 0:
      if len(paths) == 1:
        return {}
      half = len(paths) // 2
      return {**self._classify(paths[:half]), **self._classify(paths[half:])}
    with open(output) as fh:
      records = json.load(fh)
    os.remove(output)
    return {r['file']: (r.get('image_type'), r.get('image_subtype')) for r in records}

  def _frames_of(self, video, work_dir, n_frames, max_download_mb):
    '''Probe and frames of one video, read from its URL; the video is downloaded only if that fails.'''
    names = [os.path.join(work_dir, f"{video['video_id']}_f{k}.jpg") for k in range(n_frames)]
    out = {'video_id': video['video_id']}
    source = self._source(video)
    info = probe(source)
    frames = extract_frames(source, info['duration_s'], names) if info else []
    if len(frames) < n_frames and (video.get('size_bytes') or 0) <= max_download_mb * 1e6:
      local = os.path.join(work_dir, video['video_id'] + os.path.splitext(video['href'])[1].lower())
      try:
        if source.startswith('http'):
          with requests.get(source, stream=True, timeout=300, headers=HEADERS) as r:
            r.raise_for_status()
            with open(local, 'wb') as fh:
              for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        else:
          shutil.copyfile(source, local)
        info = probe(local) or info
        if info:
          frames = extract_frames(local, info['duration_s'], names)
      except Exception:
        pass
      finally:
        if os.path.exists(local):
          os.remove(local)
    out.update(info or {})
    out['frames'] = [os.path.basename(f) for f in frames]
    return out

  def _processed(self):
    if not os.path.exists(self.processed_path):
      return {}
    out = {}
    with open(self.processed_path) as fh:
      for line in fh:
        try:
          record = json.loads(line)
        except ValueError:
          continue
        out[record['video_id']] = record
    return out

  def process(self, chunk_size=500, frames_per_video=5, workers=8, max_download_mb=1500,
              classifier_dir='/content/video_classifier', work_dir='/content/video_work'):
    '''Frames of every video, their classes, and one sample frame per video kept in folder/sample_video_frames.
    Works in chunks of videos and saves each finished chunk, so it resumes after a disconnection.'''
    from PIL import Image
    done = self._processed()
    pending = [v for v in self._videos() if v['video_id'] not in done]
    print(f'{len(pending):,} videos to process ({len(done):,} already done).')
    if not pending:
      return self.process_stats()
    os.makedirs(classifier_dir, exist_ok=True)
    self._setup_classifier(classifier_dir)
    started = time.time()
    for start in range(0, len(pending), chunk_size):
      chunk = pending[start:start + chunk_size]
      shutil.rmtree(work_dir, ignore_errors=True)
      os.makedirs(work_dir)
      with ThreadPoolExecutor(workers) as pool:
        infos = list(pool.map(lambda v: self._frames_of(v, work_dir, frames_per_video, max_download_mb), chunk))
      predictions = self._classify(sorted(os.path.join(work_dir, f) for i in infos for f in i['frames']))
      lines = []
      for info in infos:
        frames = [f for f in info['frames'] if f in predictions]
        record = {k: info.get(k) for k in ('video_id', 'duration_s', 'width', 'height')}
        if not frames:
          record['status'] = 'no_frames'
        else:
          types = [predictions[f][0] for f in frames]
          subtypes = [predictions[f][1] for f in frames]
          status, image_type, radiology_class = summarize_frames(types, subtypes)
          record.update({'frame_types': [_norm(t) for t in types], 'frame_subtypes': [_norm(t) for t in subtypes],
                         'image_type': image_type, 'radiology_class': radiology_class, 'status': status})
          if status == 'ok':
            chosen = frames[pick_sample_frame(types, subtypes, image_type, radiology_class)]
            record['sample_frame'] = sample_frame_path(info['video_id'], image_type, radiology_class)
            target = os.path.join(self.folder, record['sample_frame'])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with Image.open(os.path.join(work_dir, chosen)) as img:
              img = img.convert('RGB')
              img.thumbnail((1280, 1280))
              img.save(target + '.tmp', 'WEBP', quality=80)
            os.replace(target + '.tmp', target)
        lines.append(record)
      with open(self.processed_path, 'a') as fh:
        fh.write(''.join(json.dumps(r) + '\n' for r in lines))
      statuses = Counter(r['status'] for r in lines)
      print(f'  {min(start + chunk_size, len(pending)):,}/{len(pending):,} videos · {dict(statuses)} · {time.time() - started:.0f} s')
    shutil.rmtree(work_dir, ignore_errors=True)
    return self.process_stats()

  def process_stats(self):
    processed = list(self._processed().values())
    stats = {'videos_processed': len(processed), 'status': dict(Counter(r['status'] for r in processed)),
             'image_type': dict(Counter(r.get('image_type') for r in processed if r['status'] == 'ok')),
             'radiology_class': dict(Counter(r.get('radiology_class') for r in processed if r['status'] == 'ok' and r.get('radiology_class')))}
    print(json.dumps(stats, indent=2))
    return stats

  # --- 3. Release files ---

  def _zip_frames(self, paths, zip_path, workers=32):
    '''Zips the sample frames. They are copied in parallel to a local folder, zipped there and the zip is copied in one
    go: reading thousands of small files one by one from Google Drive, or writing a zip on it, is very slow.'''
    from tqdm.auto import tqdm
    local_dir = tempfile.mkdtemp(prefix='video_frames_')
    try:
      def copy(path):
        target = os.path.join(local_dir, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(self.folder, path), target)
      with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(copy, paths), total=len(paths), desc='Copying sample frames', unit='frame'))
      local_zip = os.path.join(local_dir, 'frames.zip')
      with zipfile.ZipFile(local_zip, 'w', zipfile.ZIP_STORED) as zf:   # webp is already compressed
        for path in paths:
          zf.write(os.path.join(local_dir, path), path)
      shutil.copyfile(local_zip, zip_path + '.tmp')
      os.replace(zip_path + '.tmp', zip_path)
    finally:
      shutil.rmtree(local_dir, ignore_errors=True)

  def _sample_frame(self, record):
    '''Path of a processed video's sample frame. Frames saved by 2.7.0 (nested by id) are moved to their class folder.'''
    path = record.get('sample_frame') or sample_frame_path(record['video_id'], record['image_type'], record.get('radiology_class'))
    target = os.path.join(self.folder, path)
    if not os.path.exists(target):
      old = os.path.join(self.folder, _old_sample_frame_path(record['video_id']))
      if not os.path.exists(old):
        return None
      os.makedirs(os.path.dirname(target), exist_ok=True)
      shutil.move(old, target)
    return path

  def build(self, output_dir, cases_parquet, metadata_parquet):
    '''Writes videos.parquet and sample_video_frames.zip to output_dir, for the articles of the release (cases_parquet
    and metadata_parquet are the release's files). Returns a summary.'''
    cases_table = pd.read_parquet(cases_parquet, columns=['article_id', 'cases'])
    cases = {a: [{'case_id': c['case_id'], 'case_text': c['case_text']} for c in (cs if cs is not None else [])]
             for a, cs in zip(cases_table['article_id'], cases_table['cases'])}
    meta = pd.read_parquet(metadata_parquet, columns=['article_id', 'article_metadata'])
    licenses = {a: (m or {}).get('license') for a, m in zip(meta['article_id'], meta['article_metadata'])}
    processed = self._processed()
    rows = []
    for v in self._videos():
      article = v['video_id'].rsplit('_vid', 1)[0]
      record = processed.get(v['video_id'])
      if article not in cases or not record or record['status'] != 'ok' or record['image_type'] in EXCLUDED_MAJORITY:
        continue
      frame = self._sample_frame(record)
      if frame is None:
        continue
      name = os.path.basename(v['href'])
      rows.append({'video_id': v['video_id'], 'article_id': article, 'case_id': link_case(v, cases[article]), 'file_name': name,
                   'video_link': f"{BUCKET}/{v['s3_key']}", 'article_link': f'https://pmc.ncbi.nlm.nih.gov/articles/{article}/',
                   'caption': v.get('caption') or '', 'image_type': record['image_type'], 'radiology_class': record.get('radiology_class'),
                   'format': os.path.splitext(name)[1].lower().lstrip('.'),
                   'size_mb': round(v['size_bytes'] / 1e6, 2) if v.get('size_bytes') else None,
                   'duration_s': record.get('duration_s'), 'width': record.get('width'), 'height': record.get('height'),
                   'license': licenses.get(article), 'sample_frame': frame})
    df = pd.DataFrame(rows, columns=VIDEO_COLUMNS)
    os.makedirs(output_dir, exist_ok=True)
    df.to_parquet(os.path.join(output_dir, 'videos.parquet'), index=False)
    zip_path = os.path.join(output_dir, f'{SAMPLE_FRAMES}.zip')
    self._zip_frames(list(df['sample_frame']), zip_path)
    summary = {'videos': len(df), 'with_case': int(df['case_id'].notna().sum()), 'articles': int(df['article_id'].nunique()),
               'image_type': dict(Counter(df['image_type'])), 'radiology_class': dict(Counter(df['radiology_class'].dropna())),
               'zip_mb': round(os.path.getsize(zip_path) / 1e6, 1)}
    print(json.dumps(summary, indent=2))
    return summary
