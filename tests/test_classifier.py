import json
import os
import subprocess

import pandas as pd

import multiversity.multicare_creator as mcc

PIPELINE = '''import os
from fastai.vision.all import *

class MultiCaReClassifier:
  def __init__(self, image_folder, models_root = 'MultiCaReClassifier/models', save_path = '', add_multiclass_columns = False):
    device = 'cpu'
    learn = vision_learner(dls, resnet50, n_out=len(labels)).to_fp16()
    learn.load(checkpoint_file, device=device, weights_only=False)
'''


def test_pipeline_patch_uses_gpu_when_available_and_fp32_on_cpu(tmp_path):
  path = tmp_path / 'pipeline.py'
  path.write_text(PIPELINE)
  mcc._patch_classifier_pipeline(str(path))
  code = path.read_text()
  assert "device = 'cuda' if _GPU else 'cpu'" in code
  assert '_half(vision_learner(dls, resnet50, n_out=len(labels)))' in code
  assert '.to_fp16()' not in code.split('def _half')[1].split('\n', 2)[2]  # only inside the helper
  compile(code, 'pipeline.py', 'exec')
  mcc._patch_classifier_pipeline(str(path))  # idempotent
  assert path.read_text() == code


def test_unexpected_pipeline_is_left_alone(tmp_path):
  path = tmp_path / 'pipeline.py'
  path.write_text('print(1)\n')
  mcc._patch_classifier_pipeline(str(path))
  assert path.read_text() == 'print(1)\n'


def make_creator(tmp_path, n):
  creator = mcc.MulticareCreator.__new__(mcc.MulticareCreator)
  creator.main_folder = str(tmp_path)
  creator.classify_in_subprocess = True
  creator.classifier_batch_size = 2
  img_dir = tmp_path / 'imgs'
  img_dir.mkdir(exist_ok=True)
  files = []
  for i in range(n):
    f = img_dir / f'PMC1_{i}_1_1.jpg'
    f.write_bytes(b'x')
    files.append(str(f))
  creator.caption_df = pd.DataFrame({'file': [os.path.basename(f) for f in files], 'file_path': files,
                                     'ml_labels_for_supervised_classification': [None] * n})
  return creator


def test_classification_checkpoints_and_resumes(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(mcc, 'snapshot_download', lambda **k: None)
  runs = []

  def fake_run(cmd, check=True):
    folder, out = cmd[3], cmd[5]
    names = sorted(os.listdir(folder))
    runs.append(names)
    if len(runs) == 2:
      raise subprocess.CalledProcessError(1, cmd)  # the runtime "dies" during the second batch
    with open(out, 'w') as fh:
      json.dump([{'file': n, 'ml_labels_for_supervised_classification': ['x'], 'image_type': 'radiology'} for n in names], fh)

  monkeypatch.setattr(mcc.subprocess, 'run', fake_run)
  creator = make_creator(tmp_path, 5)
  try:
    creator.classify_medical_images()
  except subprocess.CalledProcessError:
    pass
  lines = (tmp_path / 'classifier_predictions.jsonl').read_text().strip().splitlines()
  assert len(lines) == 2

  # A new run rebuilds the caption table from scratch and continues from the checkpoint.
  runs.clear()
  monkeypatch.setattr(mcc.subprocess, 'run', lambda cmd, check=True: (runs.append(sorted(os.listdir(cmd[3]))),
                      json.dump([{'file': n, 'ml_labels_for_supervised_classification': ['y'], 'image_type': 'chart'}
                                 for n in sorted(os.listdir(cmd[3]))], open(cmd[5], 'w'))))
  creator = make_creator(tmp_path, 5)
  creator.classify_medical_images()
  assert sum(len(r) for r in runs) == 3  # only the 3 images not yet classified
  assert creator.caption_df['ml_labels_for_supervised_classification'].notna().all()
  assert set(creator.caption_df['image_type']) == {'radiology', 'chart'}


def test_predictions_saved_only_in_the_csv_are_kept(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  # An older run classified two images and saved them only in captions_and_labels.csv.
  pd.DataFrame({'file': ['PMC1_0_1_1.jpg', 'PMC1_1_1_1.jpg', 'PMC1_2_1_1.jpg'],
                'ml_labels_for_supervised_classification': ["['radiology', 'ct']", "['chart']", None],
                'image_type': ['radiology', 'chart', None]}).to_csv(tmp_path / 'captions_and_labels.csv', index=False)
  creator = make_creator(tmp_path, 3)
  creator._seed_classifier_checkpoint()
  lines = [json.loads(l) for l in (tmp_path / 'classifier_predictions.jsonl').read_text().splitlines()]
  assert {l['file'] for l in lines} == {'PMC1_0_1_1.jpg', 'PMC1_1_1_1.jpg'}
  assert lines[0]['ml_labels_for_supervised_classification'] == ['radiology', 'ct']
  creator._seed_classifier_checkpoint()  # not duplicated
  assert len((tmp_path / 'classifier_predictions.jsonl').read_text().splitlines()) == 2

  monkeypatch.setattr(mcc, 'snapshot_download', lambda **k: None)
  runs = []
  monkeypatch.setattr(mcc.subprocess, 'run', lambda cmd, check=True: (runs.append(sorted(os.listdir(cmd[3]))),
                      json.dump([{'file': n, 'ml_labels_for_supervised_classification': ['z']} for n in sorted(os.listdir(cmd[3]))],
                                open(cmd[5], 'w'))))
  creator.classify_medical_images()
  assert runs == [['PMC1_2_1_1.jpg']]


def test_checkpoint_with_a_line_cut_by_a_crash_is_still_read(tmp_path):
  from multiversity.multicare_creator import _read_jsonl_df
  path = tmp_path / 'classifier_predictions.jsonl'
  path.write_text('{"file": "a.webp", "image_type": "radiology"}\n{"file": "b.we')
  df = _read_jsonl_df(str(path))
  assert list(df['file']) == ['a.webp']
