import json
import os
import shutil
import subprocess
import zipfile

import pandas as pd
import pytest

from multiversity import videos as mv

XML = b'''<?xml version="1.0"?>
<!DOCTYPE article PUBLIC "-//NLM//DTD JATS" "JATS-archivearticle1.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
<sec><title>Case presentation</title><p>Echo showed a mass (Supplementary Videos <xref rid="M1">1</xref>, <xref rid="M2">2</xref>).</p></sec>
</body><back><app-group>
<supplementary-material id="M1"><caption><p>Click here for additional data file.</p></caption><media xlink:href="v1.mp4"/></supplementary-material>
<supplementary-material id="M2"><label>Additional file 2</label><caption><p>Video 2. Transthoracic echocardiography.</p></caption>
<media xlink:href="v2.MOV" mimetype="video"/></supplementary-material>
<media id="M3" xlink:href="movie3.avi"><label>Movie S3</label></media>
<supplementary-material id="T1"><label>Table S1</label><media xlink:href="table.docx"/></supplementary-material>
</app-group></back></article>'''

needs_ffmpeg = pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='ffmpeg not installed')


# ---------- Finding videos ----------

def test_videos_in_xml():
  found = mv.videos_in_xml(XML)
  assert [v['href'] for v in found] == ['v1.mp4', 'v2.MOV', 'movie3.avi']
  assert found[0]['xref_texts'] == ['1'] and found[0]['caption'] == 'Click here for additional data file.'
  assert found[1]['label'] == 'Additional file 2' and found[1]['mimetype'] == 'video'
  assert found[2]['label'] == 'Movie S3' and found[2]['xref_texts'] == []


def test_listing_keeps_the_newest_version():
  listing = ('<R><Contents><Key>PMC1.1/PMC1.1.xml</Key><Size>10</Size></Contents>'
             '<Contents><Key>PMC1.2/PMC1.2.xml</Key><Size>11</Size></Contents><Contents><Key>PMC1.2/v1.mp4</Key><Size>2048</Size></Contents></R>')
  prefix, files = mv.newest_version(mv.parse_listing(listing))
  assert prefix == 'PMC1.2' and files['v1.mp4'] == ('PMC1.2/v1.mp4', 2048) and 'PMC1.1.xml' not in files


def test_scan_article_reads_the_listing_and_the_xml(tmp_path):
  vc = mv.VideoCollector(str(tmp_path))
  listing = ('<R><Contents><Key>PMC7.1/PMC7.1.xml</Key><Size>10</Size></Contents><Contents><Key>PMC7.1/v1.mp4</Key><Size>5000000</Size></Contents>'
             '<Contents><Key>PMC7.1/v2.mov</Key><Size>1</Size></Contents><Contents><Key>PMC7.1/extra.webm</Key><Size>1</Size></Contents></R>')
  class R:
    def __init__(self, text=b''):
      self.status_code, self.content, self.text = 200, text, text.decode() if isinstance(text, bytes) else text
  vc._get = lambda url, timeout=60: R(listing.encode()) if 'list-type' in url else R(XML)
  record = vc.scan_article('PMC7')
  assert record['status'] == 'video'
  ids = {v['href']: (v['video_id'], v['s3_key']) for v in record['videos']}
  assert ids['v1.mp4'] == ('PMC7_vid01', 'PMC7.1/v1.mp4')
  assert ids['v2.MOV'] == ('PMC7_vid02', 'PMC7.1/v2.mov')        # names match without case
  assert ids['movie3.avi'][1] is None                            # in the XML, not in the bucket
  assert ids['extra.webm'] == ('PMC7_vid04', 'PMC7.1/extra.webm')  # in the bucket, not in the XML


# ---------- Linking to cases ----------

@pytest.mark.parametrize('video, expected', [
  ({'caption': 'Click here', 'xref_texts': ['2']}, 2),
  ({'caption': 'Supplementary Material 1: Video 1: CMR 1.', 'xref_texts': ['1']}, 1),
  ({'label': 'Additional file 4', 'caption': 'Movie S3. TTE'}, 3),
  ({'label': 'Additional file 2', 'xref_texts': ['Additional file 2']}, None),
  ({'href': 'Video2.mp4'}, 2),
  ({'href': '12345_2020_movie_S1.avi'}, 1),
  ({'href': '12345_2020_1_MOESM1_ESM.mp4'}, None),
])
def test_video_number(video, expected):
  assert mv.video_number(video) == expected


def test_cited_numbers():
  text = ('vegetation (Figure 1; Supplementary Videos 1, 2). Day 36: Supplementary Videos 3, 4. '
          'Day 50: Supplementary Videos 7, 8; Day 57: Supplementary Videos 9, 10.')
  assert mv.cited_numbers(text) == {1, 2, 3, 4, 7, 8, 9, 10}
  assert mv.cited_numbers('(Fig. 3, video 1). (Video 1). (video 2)') == {1, 2}
  assert mv.cited_numbers('Videos 3–5 and Movie S1 and S2') == {1, 2, 3, 4, 5}
  assert mv.cited_numbers('a video-assisted surgery in 2019 and Figure 10') == set()


def test_link_case():
  one = [{'case_id': 'A_01', 'case_text': 'No mention.'}]
  two = [{'case_id': 'B_01', 'case_text': 'Echo (Video 1).'}, {'case_id': 'B_02', 'case_text': 'MRI (Videos 2, 3) and Additional file 7.'}]
  assert mv.link_case({'caption': 'Video 5'}, one) == 'A_01'                           # the article's only case
  assert mv.link_case({'caption': 'Video 3'}, two) == 'B_02'                           # cited by number
  assert mv.link_case({'label': 'Additional file 7', 'xref_texts': ['Additional file 7']}, two) == 'B_02'   # cited by phrase
  assert mv.link_case({'caption': 'Video 4'}, two) is None                             # several cases, no citation
  assert mv.link_case({'caption': 'Video 1'}, two + [{'case_id': 'B_03', 'case_text': 'Video 1 again'}]) is None   # cited by two cases
  assert mv.link_case({'caption': 'Video 1'}, []) is None                              # article about a group


# ---------- Classes ----------

def test_summarize_frames():
  assert mv.summarize_frames(['radiology'] * 4 + ['chart'], ['ultrasound', 'ultrasound', 'ct', 'ultrasound', None]) == ('ok', 'radiology', 'ultrasound')
  assert mv.summarize_frames(['radiology', 'radiology', 'Medical photograph'], ['ct', 'ct', None]) == ('excluded_medical_photograph', None, None)
  assert mv.summarize_frames(['chart', 'chart', 'chart', 'radiology'], [None, None, None, 'ct']) == ('excluded_chart', 'chart', None)
  assert mv.summarize_frames(['radiology'] * 3, ['pet', 'scintigraphy', 'ct']) == ('ok', 'radiology', 'nuclear_medicine')
  assert mv.summarize_frames(['endoscopy'] * 5, ['gi_endoscopy'] * 5) == ('ok', 'endoscopy', None)
  assert mv.summarize_frames(['radiology'] * 2, ['arthroscopy', 'emg']) == ('ok', 'radiology', None)   # only the 6 classes


def test_pick_sample_frame():
  types = ['radiology'] * 5
  assert mv.pick_sample_frame(types, ['ultrasound'] * 5, 'radiology', 'ultrasound') == 2
  # the frame must have the video's radiology class, not only its type
  assert mv.pick_sample_frame(types, ['ultrasound', 'ultrasound', 'ct', 'ct', 'ultrasound'], 'radiology', 'ultrasound') == 1
  assert mv.pick_sample_frame(['radiology', 'radiology', 'chart', 'chart', 'radiology'], [None] * 5, 'radiology') == 1
  assert mv.pick_sample_frame(['endoscopy', 'pathology', 'endoscopy'], [None] * 3, 'endoscopy') in (0, 2)


def test_sample_frames_are_in_class_folders():
  assert mv.sample_frame_path('PMC1_vid01', 'radiology', 'mri') == 'sample_video_frames/radiology/mri/PMC1_vid01.webp'
  assert mv.sample_frame_path('PMC1_vid01', 'radiology', None) == 'sample_video_frames/radiology/other/PMC1_vid01.webp'
  assert mv.sample_frame_path('PMC1_vid01', 'endoscopy') == 'sample_video_frames/endoscopy/PMC1_vid01.webp'


# ---------- ffmpeg and the whole process ----------

def make_video(path, seconds=4):
  subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc=duration={seconds}:size=320x240:rate=10',
                  '-pix_fmt', 'yuv420p', path], check=True)


@needs_ffmpeg
def test_probe_and_frames(tmp_path):
  video = str(tmp_path / 'v.mp4')
  make_video(video)
  info = mv.probe(video)
  assert info['width'] == 320 and info['height'] == 240 and 3.5 < info['duration_s'] < 4.5
  outs = [str(tmp_path / f'f{k}.jpg') for k in range(5)]
  assert mv.extract_frames(video, info['duration_s'], outs) == outs
  assert mv.probe(str(tmp_path / 'missing.mp4')) is None


@needs_ffmpeg
def test_process_and_build(tmp_path):
  source_dir = tmp_path / 'bucket'
  source_dir.mkdir()
  for name in ['a.mp4', 'b.mp4', 'c.mp4', 'd.mp4', 'e.mp4']:
    make_video(str(source_dir / name))
  open(source_dir / 'broken.mp4', 'w').write('not a video')
  folder = tmp_path / 'videos'
  vc = mv.VideoCollector(str(folder))
  video = lambda vid, name, **kw: {'video_id': vid, 'href': name, 's3_key': f'PMC1.1/{name}', 'size_bytes': 10**6,
                                   'label': '', 'caption': kw.get('caption', ''), 'xref_texts': kw.get('xref_texts', []), 'in_xml': True}
  scan = [{'article_id': 'PMC1', 'status': 'video', 'videos': [video('PMC1_vid01', 'a.mp4', caption='Video 1 Echo'),
                                                               video('PMC1_vid02', 'b.mp4', caption='Video 2 Patient walking'),
                                                               video('PMC1_vid03', 'broken.mp4')]},
          {'article_id': 'PMC2', 'status': 'video', 'videos': [video('PMC2_vid01', 'c.mp4', caption='Video 1'),
                                                               {**video('PMC2_vid02', 'x.mp4'), 's3_key': None}]},
          {'article_id': 'PMC3', 'status': 'video', 'videos': [video('PMC3_vid01', 'd.mp4')]},   # not in the release
          {'article_id': 'PMC5', 'status': 'video', 'videos': [video('PMC5_vid01', 'e.mp4')]},   # a chart video
          {'article_id': 'PMC4', 'status': 'no_video'}]
  with open(vc.scan_path, 'w') as fh:
    fh.write(''.join(json.dumps(r) + '\n' for r in scan))

  vc._source = lambda v: str(source_dir / v['href'])
  vc._setup_classifier = lambda d: setattr(vc, 'classifier_dir', d)
  def fake_classify(paths):
    out = {}
    for p in paths:
      name = os.path.basename(p)
      if name.startswith('PMC1_vid02') and name.endswith('_f3.jpg'):
        out[name] = ('Medical photograph', None)   # one frame shows a person
      elif name.startswith('PMC2_vid01'):
        out[name] = ('endoscopy', 'gi_endoscopy')
      elif name.startswith('PMC5_vid01'):
        out[name] = ('chart', None) if not name.endswith('_f0.jpg') else ('radiology', 'ct')
      else:
        out[name] = ('radiology', 'ultrasound' if not name.endswith('_f0.jpg') else 'ct')
    return out
  vc._classify = fake_classify
  vc.process(chunk_size=2, classifier_dir=str(tmp_path / 'cls'), work_dir=str(tmp_path / 'work'), workers=2)

  processed = vc._processed()
  assert {k: r['status'] for k, r in processed.items()} == {
    'PMC1_vid01': 'ok', 'PMC1_vid02': 'excluded_medical_photograph', 'PMC1_vid03': 'no_frames', 'PMC2_vid01': 'ok', 'PMC3_vid01': 'ok',
    'PMC5_vid01': 'excluded_chart'}
  assert processed['PMC1_vid01']['radiology_class'] == 'ultrasound' and processed['PMC1_vid01']['width'] == 320
  assert processed['PMC1_vid01']['sample_frame'] == 'sample_video_frames/radiology/ultrasound/PMC1_vid01.webp'
  assert os.path.exists(folder / 'sample_video_frames' / 'radiology' / 'ultrasound' / 'PMC1_vid01.webp')
  assert os.path.exists(folder / 'sample_video_frames' / 'endoscopy' / 'PMC2_vid01.webp')
  assert sorted(os.listdir(folder / 'sample_video_frames')) == ['endoscopy', 'radiology']   # nothing for excluded videos

  # A second run does nothing more
  vc._classify = lambda paths: pytest.fail('nothing should be classified again')
  vc.process(chunk_size=2, classifier_dir=str(tmp_path / 'cls'), work_dir=str(tmp_path / 'work'))

  release = tmp_path / 'release'
  release.mkdir()
  pd.DataFrame({'article_id': ['PMC1', 'PMC2', 'PMC5'], 'cases': [
    [{'case_id': 'PMC1_01', 'case_text': 'Echo (Video 1).', 'age': 1, 'gender': 'Male'}],
    [{'case_id': 'PMC2_01', 'case_text': 'A.', 'age': 1, 'gender': 'Male'}, {'case_id': 'PMC2_02', 'case_text': 'B.', 'age': 2, 'gender': 'Female'}],
    [{'case_id': 'PMC5_01', 'case_text': 'C.', 'age': 3, 'gender': 'Male'}]]}
  ).to_parquet(release / 'cases.parquet')
  pd.DataFrame({'article_id': ['PMC1', 'PMC2', 'PMC5'], 'article_metadata': [{'license': 'CC BY'}, {'license': 'CC BY-NC'}, {'license': 'CC BY'}]}).to_parquet(release / 'metadata.parquet')
  out = tmp_path / 'out'
  summary = vc.build(str(out), str(release / 'cases.parquet'), str(release / 'metadata.parquet'))
  df = pd.read_parquet(out / 'videos.parquet')
  assert list(df.columns) == mv.VIDEO_COLUMNS
  assert list(df['video_id']) == ['PMC1_vid01', 'PMC2_vid01']        # not excluded (photo, chart), broken, outside the release or missing
  first = df.iloc[0]
  assert first['case_id'] == 'PMC1_01' and first['image_type'] == 'radiology' and first['radiology_class'] == 'ultrasound'
  assert first['license'] == 'CC BY' and first['format'] == 'mp4' and first['size_mb'] == 1.0 and first['width'] == 320
  assert first['video_link'] == f'{mv.BUCKET}/PMC1.1/a.mp4' and first['article_link'] == 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1/'
  assert pd.isna(df.iloc[1]['case_id']) and pd.isna(df.iloc[1]['radiology_class'])   # two cases, no citation; not radiology
  with zipfile.ZipFile(out / 'sample_video_frames.zip') as zf:
    assert sorted(zf.namelist()) == sorted(df['sample_frame'])
  assert summary['videos'] == 2 and summary['with_case'] == 1


def test_build_moves_frames_saved_by_2_7_0(tmp_path):
  vc = mv.VideoCollector(str(tmp_path / 'videos'))
  old = tmp_path / 'videos' / mv._old_sample_frame_path('PMC9_vid01')
  old.parent.mkdir(parents=True)
  old.write_bytes(b'RIFF....WEBP')
  record = {'video_id': 'PMC9_vid01', 'status': 'ok', 'image_type': 'radiology', 'radiology_class': 'ct'}   # no sample_frame in 2.7.0
  assert vc._sample_frame(record) == 'sample_video_frames/radiology/ct/PMC9_vid01.webp'
  assert (tmp_path / 'videos' / 'sample_video_frames' / 'radiology' / 'ct' / 'PMC9_vid01.webp').exists() and not old.exists()
  assert vc._sample_frame({**record, 'video_id': 'PMC9_vid02'}) is None   # no frame at all: left out
