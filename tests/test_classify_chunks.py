import json
import os
import zipfile

import pytest

import multiversity.multicare_creator as mcc


def make_chunk(folder, split, files):
  os.makedirs(folder, exist_ok=True)
  with zipfile.ZipFile(os.path.join(folder, f'{split}.zip'), 'w') as zf:
    zf.writestr(f'{split}/.done', '')
    zf.writestr(f'{split}/labeled_images.csv', 'file\n')
    for f in files:
      zf.writestr(f'{split}/processed_images/{f}', b'image ' + f.encode())


@pytest.fixture
def setup(tmp_path, monkeypatch):
  chunks = tmp_path / 'chunks'
  make_chunk(str(chunks), 'split_1_of_2', ['PMC1_a_1_1.jpg', 'PMC1_b_1_1.jpg'])
  make_chunk(str(chunks), 'split_2_of_2', ['PMC2_a_1_2.jpg', 'PMC2_a_2_2.jpg', 'PMC2_bad_1_1.jpg'])
  checkpoint = tmp_path / 'drive' / 'classifier_predictions.jsonl'
  checkpoint.parent.mkdir()
  checkpoint.write_text(json.dumps({'file': 'PMC1_a_1_1.jpg', 'image_type': 'radiology',
                                    'ml_labels_for_supervised_classification': ['radiology']}) + '\n')
  monkeypatch.setattr(mcc, 'snapshot_download', lambda **kw: None)
  monkeypatch.setattr(mcc, '_patch_classifier_pipeline', lambda path: None)
  monkeypatch.setattr(mcc, '_gpu_available', lambda: True)
  runs = []

  def fake_run(cmd, capture_output=True, text=True, cwd=None):
    assert cwd and os.path.exists(os.path.join(cwd, 'probe' if 'probe' in cmd[3] else '.')), cwd
    folder, output = cmd[3], cmd[5]
    files = sorted(os.listdir(folder))
    runs.append(files)
    class R:
      returncode, stderr = 0, ''
    if any('bad' in f for f in files):
      R.returncode, R.stderr = 1, 'PIL.UnidentifiedImageError: cannot identify image file'
      return R
    json.dump([{'file': f, 'image_type': 'pathology', 'ml_labels_for_supervised_classification': ['pathology'],
                'caption': 'not saved'} for f in files], open(output, 'w'))
    return R

  monkeypatch.setattr(mcc.subprocess, 'run', fake_run)
  return chunks, checkpoint, runs, tmp_path


def lines(path):
  return [json.loads(l) for l in open(path) if l.strip()]


def test_classifies_only_missing_images_and_sets_aside_unreadable_ones(setup):
  chunks, checkpoint, runs, tmp = setup
  marker = tmp / 'drive' / 'classification_done.json'
  total = mcc.classify_image_chunks(str(chunks), str(checkpoint), work_dir=str(tmp / 'work'), done_marker=str(marker))
  files = [r['file'] for r in lines(checkpoint)]
  assert sorted(files) == ['PMC1_a_1_1.jpg', 'PMC1_b_1_1.jpg', 'PMC2_a_1_2.jpg', 'PMC2_a_2_2.jpg']   # nothing twice
  assert all(set(r) <= {'file'} | set(mcc._CLASSIFIER_COLUMNS) for r in lines(checkpoint))     # only the label columns
  assert open(str(checkpoint) + '.failed').read().split() == ['PMC2_bad_1_1.jpg']
  assert open(str(checkpoint) + '.chunks').read().split() == ['split_1_of_2.zip', 'split_2_of_2.zip']
  assert json.load(open(marker))['classified_images'] == 4 and total == 4
  assert not any('PMC1_a_1_1.jpg' in r for r in runs)                                          # already classified


def test_a_new_session_skips_finished_splits_without_copying(setup, monkeypatch):
  chunks, checkpoint, runs, tmp = setup
  mcc.classify_image_chunks(str(chunks), str(checkpoint), work_dir=str(tmp / 'work'))
  copies = []
  real = mcc.shutil.copyfile
  monkeypatch.setattr(mcc.shutil, 'copyfile', lambda s, d, *a, **k: copies.append(s) or real(s, d))
  runs.clear()
  mcc.classify_image_chunks(str(chunks), str(checkpoint), work_dir=str(tmp / 'work'))
  assert copies == [] and runs == []


def test_a_classifier_that_always_fails_stops_instead_of_skipping_everything(setup, monkeypatch, tmp_path):
  chunks, checkpoint, runs, tmp = setup
  make_chunk(str(chunks), 'split_0_of_2', [f'PMC3_{i}_1_1.jpg' for i in range(30)])
  class Broken:
    returncode, stderr = 1, 'RuntimeError: CUDA error: out of memory'
  monkeypatch.setattr(mcc.subprocess, 'run', lambda *a, **k: Broken)
  with pytest.raises(RuntimeError, match='does not work on this runtime'):
    mcc.classify_image_chunks(str(chunks), str(checkpoint), work_dir=str(tmp / 'work'), batch_size=40)
  failed = str(checkpoint) + '.failed'
  assert not os.path.exists(failed) or open(failed).read().split() == []    # none of them is marked as unreadable


def test_classifier_runs_from_its_own_folder(setup, monkeypatch):
  chunks, checkpoint, runs, tmp = setup
  seen = []
  real = mcc.subprocess.run
  def spy(cmd, **kw):
    seen.append((kw.get('cwd'), cmd[4]))
    return real(cmd, **kw)
  monkeypatch.setattr(mcc.subprocess, 'run', spy)
  mcc.classify_image_chunks(str(chunks), str(checkpoint), work_dir=str(tmp / 'work'))
  assert seen and all(cwd == str(tmp / 'work') and models == 'MultiCaReClassifier/models' for cwd, models in seen)
