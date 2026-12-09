import json
import os
from unittest import mock

import numpy as np
import pandas as pd

import multiversity.multicare_creator as mcc
from conftest import write_image


def test_classification_runs_in_batches_and_stops_on_unclassifiable_images(tmp_path):
  files = [f'PMC1300000{i}_img_undivided_1_1.jpg' for i in range(3)]
  paths = []
  for f in files:
    p = tmp_path / 'imgs' / f
    write_image(str(p), 'jpeg')
    paths.append(str(p))
  mc = object.__new__(mcc.MulticareCreator)
  mc.main_folder = str(tmp_path)
  mc.classify_in_subprocess = True
  mc.caption_df = pd.DataFrame({'file': files, 'file_path': paths, 'gt_labels_for_semisupervised_classification': [[], [], []]})

  calls = []

  def fake_run(cmd, check):
    calls.append(cmd)
    folder, output_json = cmd[3], cmd[5]
    preds = [{'file': f, 'ml_labels_for_supervised_classification': ['radiology', 'ct'], 'image_type': 'radiology', 'image_subtype': 'ct',
              'radiology_region': None, 'radiology_region_granular': None, 'radiology_view': None}
             for f in sorted(os.listdir(folder)) if not f.startswith('PMC13000002')]  # the third image gets no prediction
    json.dump(preds, open(output_json, 'w'))

  with mock.patch.object(mcc, 'snapshot_download'), mock.patch.object(mcc.subprocess, 'run', side_effect=fake_run):
    mc.classify_medical_images()

  assert len(calls) == 1 and calls[0][2] == 'multiversity._classify_batch'
  labels = mc.caption_df.set_index('file')['ml_labels_for_supervised_classification']
  assert labels[files[0]] == ['radiology', 'ct']
  assert labels[files[1]] == ['radiology', 'ct']
  assert labels[files[2]] is np.nan or pd.isna(labels[files[2]])
  assert os.path.exists(tmp_path / 'captions_and_labels.csv')
