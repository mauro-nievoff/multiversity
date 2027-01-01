# Changelog

## 2.8.1

### Fixed
- `PubMedCache.add_run` copies an earlier run's open-access list as one combined file, not as its thousands of page files (Drive copies those very slowly), and marks it complete only at the end.
- A half-copied open-access list (marked complete, with pages missing and no combined file) is never used: the cache sets it aside, and the next run makes or copies a whole one.
- `VideoCollector.build` copies the sample frames to a local folder in parallel and zips them there, then copies the zip to the output folder in one go. Before, it read each frame from Google Drive one by one and wrote the zip on Drive: about 0.8 frames per second, some 6 hours for 18,000 frames.

## 2.8.0

### Added
- `multiversity.pubmed_cache.PubMedCache`: a cache shared by every backfill run (`BackfillDownloader(..., cache_folder=...)`), so that a run only asks PubMed and PMC for what is new. It keeps the PubMed IDs per year (reused for years at least two years old searched in the last 180 days), one record per PubMed ID with its PMC ID and, for PMC articles, the metadata the download needs (read again after 180 days; IDs without a PMC version too, as they may get one), the licenses (read again after a year), and the open-access list (made again after 30 days). Whether an article is new is decided by each run's previous version, not by the cache. `add_run(folder)` fills it from an earlier run (once per folder); `prune()` keeps one line per ID, and metadata only for articles in the open-access list with a license that could be used (CC BY, BY-NC, BY-NC-SA, CC0, BY-ND, BY-NC-ND, BY-SA).

### Changed
- `notebooks/backfill_multicare_dataset.ipynb` uses the cache (`CACHE_DRIVE`), fills it from earlier runs (`FILL_CACHE_FROM`) and from its own run when phase 1 ends, and searches 2017-2027 by default; the new version is 4.0.

## 2.7.1

### Changed
- Videos: sample frames are kept in one folder per class (`sample_video_frames/endoscopy/`...; radiology in one folder per radiology class, `sample_video_frames/radiology/ultrasound/`..., `radiology/other/` when there is none), so they can be browsed by class. Frames saved by 2.7.0 are moved there by `build`.
- Videos: the sample frame always has the video's type and, for radiology, its radiology class.
- Videos whose type is chart are left out, like those with a medical photograph.

## 2.7.0

### Added
- `multiversity.videos`: videos from the supplementary material of the case reports. `VideoCollector` finds them in PMC's open-access bucket (file list and article XML), links each one to a case (cited in that case's text, by number, as in "Supplementary Videos 1, 2", or the article's only case), reads 5 frames per video from its URL with ffmpeg (the video is downloaded only if that fails), classifies them with the MultiCaRe classifier, and writes `videos.parquet` and `sample_video_frames.zip` (one webp frame per video). Videos with any frame classified as a medical photograph are left out (they may show the patient's face). Radiology videos get one of ct, mri, nuclear_medicine, tractography, ultrasound or x_ray. Every step is resumable.
- `notebooks/add_videos.ipynb`: runs it in Colab, with a test on a random sample first.

## 2.6.7

### Fixed
- PubMed searches no longer lose articles on dates with more than 10,000 results (January 1st, the date PubMed gives articles dated only by year or month; e.g. 2026/01/01). Such a day is now searched month by month (or day by day) of the date the articles were added to PubMed. Before, only the first 10,000 were kept. This affected every search that reached that limit, including the backfill of 2005-2025.

### Changed
- `notebooks/backfill_multicare_dataset.ipynb` builds v3.4 from v3.3 with the case reports of 2026-2027. Its Zenodo step uploads PMC1.zip last and works after a restart.
- `notebooks/update_multicare_dataset.ipynb` says to use the backfill notebook for searches of a whole year or more: it downloads every article of the years searched before dropping those already in the dataset.

## 2.6.6

### Fixed
- Updates no longer skip the newest articles when the previous version has articles dated in a future year (v3.3 has some from 2027): years after the current one don't count when choosing the first year to search.

### Changed
- `notebooks/update_multicare_dataset.ipynb` builds v3.4 from v3.3 (record 25798369), with a new run name. Its Zenodo step can resume a draft (`ZENODO_DRAFT_ID`), sets the storage (`ZENODO_QUOTA_GB`), uploads PMC1.zip last, and works after a restart (summary and files read from Drive).

## 2.6.5

### Changed
- Multimodal subsets only include cases with images, and their articles (before, cases without images were included too).
- When `max_images` limits a multimodal or case series subset, whole cases are picked at random, each with all its images, and only those cases and their articles are included. Before, the images were picked one by one and every case that matched the filters stayed in the subset (e.g. 34,252 cases with 20 images), so a case could lose images that its text cites. The subset can now have a few images less than `max_images`. Image subsets still pick single images.

## 2.6.4

### Fixed
- Filters by `keywords` or `mesh_terms` no longer fail with `NameError: dct`.
- With `'operator': 'any'`, articles without any of the terms are now left out (before, every article was kept).
- With `'operator': 'all'` and `'partial_match'`, every term must be found (before, only the last one counted).
- Caption filters with `'operator': 'all'` (the default) no longer fail with `NameError: caption_substrings`, and images without a caption no longer break caption filters.
- Gender filters no longer fail on cases without a gender.

## 2.6.3

### Fixed
- Downloading the figures no longer gets stuck on articles that have a figure without a name (just `.jpg`), a problem since 2.4.5.

## 2.6.2

### Changed
- Veterinary articles: the first case decides for the whole article. If it is about an animal, all its cases are left out; otherwise, all of them are considered human.

## 2.6.1

### Fixed
- Veterinary articles with several animals: when one case is about an animal, the others are too, even if they do not name the species, unless they mention a person or the MeSH terms include Humans.
- `ReExtraction`: a plan made with older rules is made again, keeping the articles marked to stay.

## 2.6.0

### Added
- `multiversity.reextract.ReExtraction` and the notebook `apply_case_rules_to_dataset.ipynb`: apply the rules of 2.5.0 to the articles of a published version, and add the images it was missing (figures cited in the completed cases, and figures lost because of a dot in their name). Articles only change because of a rule. The removed articles are written to a table, where they can be marked to stay as they are.
- `release_check validate --changes changes.json`: accepts those changes to published articles, and no others. The summary includes the removed articles and images, and the zips that change.

## 2.5.0

These rules apply to newly downloaded articles; articles already in the dataset change only if they are extracted again.

### Changed
- **More complete cases.** In articles with a single case, the later sections (treatment, outcome, pathology...) that cite figures the case does not cite are added to it, up to the first closing section (discussion, conclusion, introduction...). Discussions are never added, and cases whose figures are all cited do not change. When the text is about several patients, sections called results, methods or findings are not added.
- **Articles about a group of patients** (a single extracted text that describes several patients together) no longer have a case. Their images are kept without a row in `cases.parquet`, except for charts. Each image has its own `patient_id`, such as `PMC123_img01`, because it is not known which images belong to the same patient. In `case_images.parquet` they are under `PMC123_img`.
- Articles whose only extracted text is not about patients are left out, and so are veterinary cases.
- Case reports with "review" or "study" in the title ("...: report and literature review") are kept when they have a section for the case and it is about one patient. Systematic and scoping reviews are only kept when they present a case of their own ("Illustrative case", "Case presentation"), and corrections stay out.
- `MedicalDatasetCreator`: image datasets include the images without a case, unless there is a filter by age, gender or case text. Text, multimodal and case series datasets do not include them.
- `release_check`: every new image needs a case or an id of image without case, those ids cannot be repeated, and there cannot be charts among them. The summary counts them (`images_without_case`).

### Fixed
- `lxml`, needed to read the articles, is now installed with the library. Without it, every article ended as an error (Google Colab already includes it).

### Added
- `multiversity.case_rules`: the rules above, as functions that can be used on their own.

## 2.4.5

### Fixed
- Figures whose file name has an extra dot (for example `10.1177_03000605231153767-fig1.jpg`, used by SAGE journals) were never saved: the part after the first dot was taken as the extension. They are now downloaded, split and saved like the rest. 28,813 figures added in v3.2 have such names, and most of them were lost. Names with a single dot do not change.
- When a figure is in the PMC bucket with another image extension, names with a dot could match a different figure of the same article.

## 2.4.4

### Changed
- The download messages give the real sizes of the version being downloaded (data files and image zips, read from Zenodo) instead of fixed numbers from older versions ("about 0.5 GB", "about 10 GB"). README sizes updated for v3.2 (data files ~1.7 GB, images ~25 GB).

## 2.4.4

### Changed
- `CaptionLabeler`: labeling the captions now shows a progress bar ("Labeling captions"), so a long update no longer looks stuck during this step.

## 2.4.3

### Fixed
- Update: a previous-version image whose name has a control character (a line break in a figure label) was not found after unzipping, because `unzip` writes such characters differently; it is now found by the rest of its name.
- Converting the new images to webp runs in several threads (`image_conversion_workers`, default 2 × CPUs), writes each webp to a temporary name first, and treats an image as converted only once its original is removed, so a stopped conversion can be run again safely.

## 2.4.2

### Fixed
- `zenodo.download_file`: a broken connection (`ChunkedEncodingError: Response ended prematurely`) no longer stops the download; it continues from the byte where it stopped (HTTP Range, up to 20 reconnects).
- Backfill notebook: preparing the previous version's images retries Google Drive copies, copies again when a cut copy fails its MD5 check, falls back to Zenodo only when the Drive copy really differs, and reports a failure clearly instead of the background thread dying silently.

## 2.4.1

### Fixed
- `classify_image_chunks`: the classifier now runs from the folder it was downloaded to, with the same models path as `classify_medical_images` (it failed on every batch). When a batch fails, it first tries two images on their own; if both fail, it stops at once with the classifier's error instead of searching for a bad image.

## 2.4.0

### Added
- `classify_image_chunks(chunks_dir, checkpoint_path, ...)`: classifies the images inside the finished image splits on Drive one split at a time, without restoring or preparing the whole dataset. Predictions go to the same checkpoint that `classify_medical_images` resumes from. Finished splits are skipped without copying (a new session resumes within minutes); the next split is copied while the current one is classified; unreadable images are set aside (halving a failing batch to find them), and a classifier that keeps failing stops instead of setting everything aside. Little RAM is needed.
- Backfill notebook: phase 2b is now this classification (GPU); merge, checks, packaging and Zenodo (phase 2c) can run on a CPU runtime once it is finished.

## 2.3.5

### Changed
- Update: the previous version's images are added as hard links instead of copies (no extra ~10 GB of disk).
- `release_check package`: zips are built one at a time, checked (file count) and only then renamed into place. With `--remove-images`, or automatically when the disk cannot hold the images and all the zips, each image folder is deleted once its zip is built. Running it again keeps the zips already built.
- `create_new_version_draft(draft_id=None, quota_gb=50)`: if the new version is larger than the draft's storage quota, nothing is uploaded and it prints the size needed and what to do (give the draft more storage on Zenodo, then call again with `draft_id` and `quota_gb`). With `draft_id`, files already uploaded with the right checksum are skipped, so an interrupted upload continues.

## 2.3.4

### Fixed
- Restoring image splits from Google Drive: a dropped Drive connection (`OSError: [Errno 107] Transport endpoint is not connected`) stopped the update. Each copy is now tried again after a pause (up to 6 times); if Drive stays down, a clear message says to restart the session, and the splits already restored are kept. The step now shows a progress bar.

## 2.3.3

### Fixed
- Update: lower memory use, so a large update (the 2005–2025 backfill, 225K new articles) fits in a 12.7 GB Colab runtime. The previous version's loaded data is released once its article ids and years are read; the caption preprocessor's second copy of every article is released once the captions are prepared; the articles are released once the dataset files are written; freed memory is returned to the system before the classifier subprocesses start. Memory in use is printed at these points.

## 2.3.2

### Changed
- Image dataset: figure cropping, the CPU-bound part, now runs in one process per CPU (`image_processing_workers`, default: every CPU). Worker processes get only the cropping settings, never a copy of the dataset in memory (forkserver/spawn, not fork). Output is identical to the sequential version. Figure downloads default to `max(8, 2 × CPUs)` threads.
- Stopping the image step no longer waits for the rest of the batch's downloads.

## 2.3.1

### Fixed
- Backfill bulk download: a broken connection in the middle of an archive (urllib3 `ProtocolError`, `IncompleteRead`) stopped the run. The download now continues from the byte where it stopped (HTTP Range), so the archive is not read again from its start; up to 20 reconnects per archive.

## 2.3.0

### Added
- Backfill: `download_from_bulk()` gets the full texts from NCBI's bulk BioC-PMC archives (`https://ftp.ncbi.nlm.nih.gov/pub/wilbur/BioC-PMC/`, `*_xml_ascii.tar.gz`), the same BioC XML the BioC API serves. Each archive is streamed, only the candidates' files are kept, and they are processed with the same code in parallel processes. Resumable per article and per archive. Candidates missing from the archives are left for `download()`.
- `CaseReportDownloader._process_article(..., bioc_xml=None)` and `_get_case_report(..., content=None)` accept BioC XML that was already obtained.

### Changed
- Backfill: `download()` runs one article at a time by default; NCBI's BioC API answered 429 to parallel requests even at low rates.

## 2.2.5

### Fixed
- Backfill download: NCBI's full-text service answered "too many requests" (429) at 2.5 requests per second, and every answer paused all workers. The request rate now adapts: it starts at 1 per second, halves on each 429 (not below 0.5) and rises by 10% after each 100 answers without one (up to 2.5). The progress bar shows the current rate.
- An article whose request failed only because of 429 answers or connection errors is no longer recorded as failed: it is tried again later in the run (up to 5 times) or in the next run. Failures recorded by earlier versions, some of which were rate limits, are tried once more; new failures are recorded with a `reason` and are final.

## 2.2.4

### Fixed
- Backfill license check: results are saved to Drive in batches (at most every 10 seconds) instead of forcing each line to disk, which limited the step to about 13 articles per second. It now checks 32 at a time. An interruption loses at most 10 seconds of checks, which are redone.

## 2.2.3

### Fixed
- Backfill: the saved open-access list (about 9,600 small files) is now read in parallel with a progress bar, then kept in memory and saved as one compressed file, so later steps and new runtimes read it in seconds instead of opening every file on Google Drive again.

## 2.2.2

### Changed
- Backfill, faster full-text download: three articles at a time, with one shared limit of 2.5 requests per second (under NCBI's baseline of 3 per second for its APIs); a 429 answer pauses all workers. Stopping it loses at most the articles in progress.
- Backfill, new license check (`check_licenses()`): each candidate's license is read from its metadata JSON in the open-access bucket (Amazon S3, 16 at a time), and articles whose license is clearly not accepted (CC BY-NC-ND, CC BY-ND, author manuscripts) are no longer downloaded. Unknown or unusual licenses are still downloaded and checked from the full text, as before. Resumable.

## 2.2.1

### Changed
- Backfill: before downloading, the candidates are checked against PMC's open-access bucket (listed once, 1,000 articles per request, from Amazon S3 rather than NCBI; resumable). Articles that are not open access cannot be downloaded as full text: PMC answered them with HTTP 500, and the retries cost 10–15 s each, which made most of the run wasted time. They are now skipped.

## 2.2.0

### Added
- **Backfill of earlier years** (`multiversity.backfill.BackfillDownloader`, notebook `notebooks/backfill_multicare_dataset.ipynb`). Adds the case reports of a range of years that a previous version missed, in two phases that can be stopped and resumed at any time:
  - Phase 1 (texts, CPU): PubMed IDs per year with the month/day splitting; PubMed records read 200 per request (instead of one request per ID), which gives the PMC ID and the metadata, so IDs without a PMC version and articles already in the dataset are never downloaded; then the full texts, one article at a time, each saved to Drive as one JSON line as soon as it is processed. Requests stay sequential.
  - Phase 2 (images and release): `update_dataset(prebuilt_case_reports=..., stop_after='images', image_checkpoint_dir=...)` downloads the images on a CPU runtime and zips each finished part (1 of 100) to Drive; on a GPU runtime the parts are restored, the images classified (predictions saved to Drive after every batch), and the result merged with the previous version as in a regular update.
- `CaseReportDownloader._process_article`: the processing of one article, shared by updates and backfills, so both give exactly the same output.

### Changed
- The images of the processed splits are hard-linked into the PMC folders instead of copied (no extra disk space).

### Fixed
- Splitting the image work into parts failed with newer numpy/pandas (`np.array_split` on a DataFrame returns plain arrays); it now splits by row positions, which gives the same parts.
- A classifier checkpoint whose last line was cut by a crash could not be read; that line is now skipped.

## 2.1.9

### Changed
- **`max_images` now defaults to 200** (was 1,000), so a first subset is ready sooner. `max_images=N` sets another number, and `max_images=None` includes every matching image.
- When a subset is capped at `max_images`, the image-fetching message says so before the download starts, with how many images match the filters and how to get a different number (`max_images=N`) or all of them (`max_images=None`). The note at the end is only shown when no images had to be fetched.

## 2.1.8

### Fixed
- `display_example()` called before `create_dataset()` raised an `AttributeError`. It now says to create a subset first and shows an example. It also explains when the subset has no images or `image_index` is out of range.

## 2.1.7

### Fixed
- **Zenodo answered 403 Forbidden** to every download (seen from Google Colab in December 2026): it now refuses requests that use the default `python-requests` User-Agent. All requests from the library (Zenodo downloads, image fetches, maintainer uploads, and the PubMed/PMC calls) now send `multiversity/<version> (+https://github.com/mauro-nievoff/multiversity)`. If Zenodo still refuses, the error says to retry later and to update the library.

## 2.1.6

### Changed
- **Images on demand.** `MedicalDatasetCreator()` now downloads only the data files at first (about 0.5 GB, usually less than 5 minutes) instead of every image zip (about 10 GB, PMC1.zip alone 7.9 GB). When a subset is created, only its images are fetched from the zips on Zenodo with HTTP range requests: images close together in a zip come in one request, up to 4 requests run at a time (each one starting at least 1 s after the previous), they are retried when Zenodo asks to slow down, and a zip is downloaded whole when a subset needs more than about a third of it. Each zip's table of contents is read once and saved. `images='all'` keeps the old behaviour, and `download_all_images()` fetches everything later. The update pipeline still downloads every image of the previous version.
- **`max_images=1000`** in `create_dataset` (and `create_image_classification_dataset`, per class): when more images match the filters, 1,000 are picked at random with a fixed seed, and a message says how many matched and that `max_images=None` includes all of them. A case series keeps only the cases whose images were picked.
- **Clearer messages:** the first run shows the version, what it downloads and how long it takes, then a summary (case reports, cases, images), how to get every image, what to do next, a link to the docs and how to cite; later runs show a shorter version. Downloads and image fetches show one progress bar each, and a finished subset reports what it holds.

### Fixed
- Case series: two pandas chained assignments in building `cases.csv` did nothing (and raised warnings in pandas 3): missing image counts were not set to 0, and cases without images did not get `image_folder = 'None'`.

## 2.1.5

### Fixed
- The source package (sdist) did not include `requirements.txt`, which `setup.py` reads, so building or installing from it failed. Added `MANIFEST.in`.
- `create_new_version_draft`: when Zenodo answers the version/date update with an internal error, it retries, then tries with the metadata alone, and if it still fails it says so and returns the draft's address (the files are already uploaded) instead of raising.
- A run made with 2.1.3 or earlier saves its image predictions only in `captions_and_labels.csv`, which the next run rebuilds before classifying. Before the file is rebuilt, any predictions in it are now added to `classifier_predictions.jsonl`, so the classification resumes from them instead of starting over.

## 2.1.4

### Fixed
- **Image classification on CPU took days.** The MultiCaReClassifier pipeline hard-codes `device = 'cpu'` and half precision (`to_fp16()`), which is very slow on a CPU: one batch of 500 images took more than 17 minutes (about 2 days for 83k images). After downloading the classifier, `pipeline.py` is now patched to use the GPU when there is one, and full precision on a CPU.
- **Classification lost on disconnection.** Predictions were only kept in memory, and the caption table they were saved into is rebuilt on every run. They are now appended to `classifier_predictions.jsonl` after each batch, and a restarted run continues where it stopped.

### Changed
- Batches of 4,000 images on GPU and 1,000 on CPU (set `classifier_batch_size` to change it), so the models are loaded far fewer times.

## 2.1.3

### Fixed
- **Hours-long stall after the image step.** Checking which caption rows have a downloaded image compared every row against a list of all images and removed matches one by one (quadratic). With ~100k new images this ran for hours with no output. It now uses a counter: same result, seconds.

### Changed
- Update notebook: the restore from Drive always runs `rsync -u`, so an interrupted restore resumes where it stopped instead of being skipped.

## 2.1.2

### Fixed
- **Image download.** Europe PMC's `supplementaryFiles` service, used to fetch each article's figures, now takes minutes per article (about 165 s in a test) or times out, which made the image step take weeks. Figures are now downloaded one by one from the PMC Cloud Service (the public `pmc-oa-opendata` S3 bucket that PMC recommends since its FTP packages were retired in August 2026), in up to 8 threads (`image_download_workers`). Europe PMC is only used if the bucket cannot be listed for an article. Processing and checkpoints stay sequential, so a stopped run resumes as before. Names such as `gr1.webp.jpg` are matched to the bucket's `gr1.webp`.

### Changed
- Update notebook: a restore from the Drive backup skips the per-article JSONs of finished data splits (their articles are all in `partial_dataset.json`), so it takes minutes instead of hours. The backup no longer uses `--delete`.

### Note on 2.1.1
- The "known issue" below turned out to be wrong: articles added to PMC after August 2026 are downloaded normally.

## 2.1.1

### Fixed
- **Article metadata.** The PubMed website now answers automated requests with a bot check, so scraping the abstract page failed for every article and almost every download ended as an error. The metadata (title, authors, journal, citation detail, year, MeSH terms, keywords, abstract, link) is now built from the E-utilities PubMed record that is already fetched to look up the PMC ID, in the same format (`multiversity/_pubmed.py`). This also saves one request per article.
- **Resuming from a restored backup.** A data split folder restored without its empty `dataset_jsons`/`other_jsons` subfolders crashed the download; they are now always created.

### Changed
- Update notebook: the previous version's images are prepared in the background (system `unzip`), so a restart takes about a minute instead of 15-25; the year correction is a setting.

### Known issue
- The BioC API for PMC, used for the full text, has not received articles added to PMC since about late August 2026 (around PMC13.45M), when PMC removed its legacy FTP files. Those articles end as errors until the full text is taken from another PMC service (OAI-PMH or E-utilities).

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
