# 🌐 multiversity

**multiversity** is a Python library for creating customized subsets of the [MultiCaRe Dataset](https://github.com/mauro-nievoff/MultiCaRe_Dataset) — an open-source multimodal clinical case dataset with 98,000+ clinical cases and 139,000+ medical images.

[![PyPI version](https://img.shields.io/pypi/v/multiversity)](https://pypi.org/project/multiversity/)
[![License: CC0](https://img.shields.io/badge/License-CC0-lightgrey)](https://creativecommons.org/publicdomain/zero/1.0/)

---

## 🚀 Installation

```bash
pip install git+https://github.com/mauro-nievoff/multiversity
```

> Until the latest version is on PyPI, please install from GitHub as above: `pip install multiversity` currently gives 2.0.8, which cannot download the dataset from Zenodo (Zenodo no longer serves the whole record as one archive).

---

## 🗂️ What is MultiCaRe?

The [MultiCaRe Dataset](https://github.com/mauro-nievoff/MultiCaRe_Dataset) is an open-source collection of de-identified clinical cases and medical images built from PubMed Central open-access case reports. It includes:

- **98,000+** clinical cases across multiple medical specialties
- **139,000+** labeled medical images
- A hierarchical image taxonomy with **140+ classes**
- Rich metadata: patient demographics, clinical narratives, image captions, and citations

---

## ✅ Quick Start

### 1. Import and initialize

```python
from multiversity.multicare_dataset import MedicalDatasetCreator

# First run: downloads the data files from Zenodo (about 1.7 GB). Images are fetched later,
# only those each subset needs. Use images='all' to download every image now (about 25 GB).
mdc = MedicalDatasetCreator(directory='medical_datasets')
```

### 2. Define filters

```python
filters = [
    {'field': 'min_age', 'string_list': ['18']},
    {'field': 'gender', 'string_list': ['Male']},
    {'field': 'case_strings', 'string_list': ['tumor', 'cancer'], 'operator': 'any'},
    {'field': 'label', 'string_list': ['mri', 'head']}
]
```

### 3. Create your dataset

```python
mdc.create_dataset(
    dataset_name='brain_tumor_dataset',
    filter_list=filters,
    dataset_type='multimodal',  # Options: 'multimodal', 'text', 'image', 'case_series'
    max_images=200              # Default: up to 200 images, picked at random. None includes all of them.
)
```

### 4. Explore an example

```python
mdc.display_example()
```

---

## 🔧 Filter Fields

| Field | Description | Example |
|---|---|---|
| `min_age` | Minimum patient age | `['18']` |
| `max_age` | Maximum patient age | `['65']` |
| `gender` | Patient gender | `['Male']`, `['Female']` |
| `case_strings` | Keywords in the clinical narrative | `['tumor', 'cancer']` |
| `caption` | Keywords in image captions | `['mass', 'lesion']` |
| `label` | Image taxonomy labels | `['mri', 'head']` |

Use `'operator': 'any'` to match any keyword, or `'operator': 'all'` (default) to require all.

---

## 📦 Dataset Types

| Type | Description |
|---|---|
| `multimodal` | Cases with both text and images |
| `text` | Cases with clinical narratives only |
| `image` | Image classification dataset |
| `case_series` | Groups of related cases |

Some images may have a `case_id` like `PMC123_img01`. They come from articles that describe a group of patients, so there is no individual clinical case, and the id identifies the image, not a patient. They are only included in `image` datasets, and only if you don't filter by age, gender or case text.

---

## 🔄 Updating the Dataset (maintainers)

New versions are built with [`notebooks/update_multicare_dataset.ipynb`](notebooks/update_multicare_dataset.ipynb) in Colab (it is set up to build v3.3 from v3.2). It downloads the new case reports, merges them with the previous version, checks the result against it (`python -m multiversity.release_check validate`), packages the files and creates an unpublished Zenodo draft. Large backfills, such as v3.2 (225,363 case reports from 2005–2025 that earlier versions missed), use [`notebooks/backfill_multicare_dataset.ipynb`](notebooks/backfill_multicare_dataset.ipynb): full texts from NCBI's bulk BioC files, images in 100 resumable parts, classification straight from those parts on a GPU, and the merge and release on a CPU runtime. See [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

## 📚 Related Resources

- 📁 [MultiCaRe Dataset Repository](https://github.com/mauro-nievoff/MultiCaRe_Dataset)
- 🗄️ [Dataset on Zenodo](https://doi.org/10.5281/zenodo.10079369)
- 📄 [Data Article (MDPI Data)](https://doi.org/10.3390/data10080123)

---

## 🤓 How to Cite

If you use this library or the MultiCaRe dataset, please cite:

```bibtex
Nievas Offidani, M., Roffet, F., González Galtier, M. C., Massiris, M., & Delrieux, C. (2025).
An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications.
Data, 10(8), 123. https://doi.org/10.3390/data10080123
```

---

## 🤝 Contributing

Contributions are welcome! Open an issue or submit a pull request.

If you find this useful, consider giving it a ⭐ — it helps with visibility.

For questions or collaborations, reach out on [LinkedIn](https://www.linkedin.com/in/mauronievasoffidani/).
