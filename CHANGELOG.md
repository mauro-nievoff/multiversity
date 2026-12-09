# Changelog

## 2.1.0

### Fixed
- **Dataset download.** Zenodo now refuses the whole-record archive (`/files-archive`, HTTP 403), which broke `MedicalDatasetCreator()` for every user. Files are now downloaded one by one, checked against Zenodo's MD5 checksums and retried on failure (`multiversity/zenodo.py`). The same applies to `multicare_v1`.
- **Duplicate articles after an update.** Articles already in the previous version were removed from the captions but not from the four parquet files. `self.crd.dataset` is now filtered too, and the parquet merge drops any article that is already present.
- **PubMed search losing results.** When a year had 9,999+ results, the month and day queries reused the previous date string (`2025/01`, `2025/01/02`, `2025/01/02/03`...), so most of the year was skipped. Each month and day query is now built fresh, February has 29 days in leap years, and the number of results per year is printed.
- **Merging with the previous version.** Previous images are copied unchanged instead of being re-encoded (WebP to WebP is lossy), a missing previous image stops the run with a clear message, and the 99 image folders are created once instead of once per row. New images are converted to WebP and their `file_size` is recomputed after conversion; unreadable images are left out and reported.
- **Output format.** `update_dataset()` now writes exactly the columns of the previous `captions_and_labels.csv` (no extra `file_path`), keeps previous `file_id`s, numbers new rows after the last one, writes list columns as plain strings (no `np.str_(...)`), keeps the previous parquet schemas, and carries over `data_dictionary.csv`.
- **Image classification running out of memory in Colab.** The classifier now runs in a separate process for each batch of 500 images (`classify_in_subprocess=True`, the default), and an image that cannot be classified is no longer retried forever.
- Web requests in the case report downloader have timeouts and retries.
- Invalid escape sequences in regular expressions.

### Added
- `multiversity.release_check`: `validate` compares a new version with the previous one (files, parquet schemas, duplicate articles, stable file ids, the 17 caption columns, label lists, images on disk in `PMCn/PMCnm/`, licenses) and writes the counts of articles, patients and images; `package` builds `PMC1.zip` ... `PMC9.zip` with the same layout as the published zips, plus `MD5SUMS.txt`.
- `multiversity.zenodo.create_new_version_draft`: creates an unpublished draft of a new Zenodo version, importing the previous files and replacing only the changed ones.
- `notebooks/update_multicare_dataset.ipynb`: the whole update in Colab, with progress backed up to Drive.
- Tests and a GitHub Actions workflow that runs them.

### Changed
- `MedicalDatasetCreator` only contacts Zenodo when the dataset folder is empty, so it works offline with a local copy.
- `update_dataset(negative_year_correction=-1)` by default: the search starts one year before the newest article in the previous version, to catch articles added to PMC after the last update. Articles already in the dataset are removed.
