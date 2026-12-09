"""Run the MultiCaReClassifier on one folder of images and write the predictions to a JSON file.

Called by MulticareCreator.classify_medical_images in a separate process, so that the memory used by the models
is released after every batch (running all batches in one process runs out of RAM in Colab).

Usage: python -m multiversity._classify_batch IMAGE_FOLDER MODELS_ROOT OUTPUT_JSON PIPELINE_DIR
"""
import json
import sys


def _plain(value):
  if isinstance(value, (list, tuple)):
    return [str(v) for v in value]
  if value is None or (isinstance(value, float) and value != value):
    return None
  return str(value)


def main(image_folder, models_root, output_json, pipeline_dir):
  sys.path.insert(0, pipeline_dir)
  from pipeline import MultiCaReClassifier

  predictions = MultiCaReClassifier(image_folder=image_folder, models_root=models_root, add_multiclass_columns=True)
  data = predictions.data.rename(columns={'image_path': 'file_path', 'label_list': 'ml_labels_for_supervised_classification'})
  data['file'] = data['file_path'].astype(str).str.split('/').str[-1]
  data = data.drop(columns=['file_path'])
  records = [{key: _plain(value) for key, value in row.items()} for row in data.to_dict('records')]
  with open(output_json, 'w') as fh:
    json.dump(records, fh)


if __name__ == '__main__':
  main(*sys.argv[1:5])
