"""
MultiCaRe release checks: compare a newly built dataset folder against the previous published version,
then package the image folders into PMC1.zip ... PMC9.zip with the same layout Zenodo already uses.

Usage (in Colab or locally, after unzipping both versions):

    python -m multiversity.release_check validate --previous /content/prev --new /content/MultiCaRe --summary-json summary.json
    python -m multiversity.release_check package  --new /content/MultiCaRe --out /content/release

Both folders must look like the unpacked Zenodo record:
    abstracts.parquet, captions_and_labels.csv, case_images.parquet, cases.parquet,
    data_dictionary.csv, metadata.parquet, PMC1/PMC10/<file>.webp ... PMC9/PMC99/<file>.webp

`validate` exits with code 1 if any check fails, so it can gate the upload.
"""
import argparse
import ast
import hashlib
import os
import shutil
import sys
import zipfile
from collections import Counter

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from multiversity.case_rules import IMAGE_WITHOUT_CASE

PARQUETS = ['abstracts', 'metadata', 'case_images', 'cases']
FLAT_FILES = [f'{p}.parquet' for p in PARQUETS] + ['captions_and_labels.csv', 'data_dictionary.csv']
LIST_COLUMNS = ['case_substring', 'ml_labels_for_supervised_classification', 'gt_labels_for_semisupervised_classification']
KEY_COLUMNS = ['file_id', 'file', 'main_image', 'patient_id', 'caption']


class Report:
    def __init__(self):
        self.rows = []
        self.summary = {}

    def add(self, status, check, detail=''):
        self.rows.append((status, check, detail))
        print(f'[{status}] {check}' + (f' -- {detail}' if detail else ''), flush=True)

    def ok(self, check, detail=''):
        self.add('PASS', check, detail)

    def fail(self, check, detail=''):
        self.add('FAIL', check, detail)

    def warn(self, check, detail=''):
        self.add('WARN', check, detail)

    def expect(self, condition, check, detail=''):
        (self.ok if condition else self.fail)(check, detail)

    @property
    def failed(self):
        return any(s == 'FAIL' for s, _, _ in self.rows)


def image_files(root):
    """Return {file_name: relative_path} for every file under PMC1..PMC9."""
    found = {}
    for n in range(1, 10):
        top = os.path.join(root, f'PMC{n}')
        if not os.path.isdir(top):
            continue
        for dirpath, _, files in os.walk(top):
            for f in files:
                found[f] = os.path.relpath(os.path.join(dirpath, f), root)
    return found


def parse_list(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise ValueError(f'not a list string: {value!r}')
    if 'np.str_' in value:
        raise ValueError(f'numpy repr left in list: {value[:60]!r}')
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f'not a list: {value[:60]!r}')
    return parsed


def article_ids(path):
    return pq.read_table(path, columns=['article_id']).column('article_id').to_pylist()


def metadata_fields(path):
    """Year and license per article, whether metadata is nested (article_metadata struct) or flat."""
    table = pq.read_table(path)
    if 'article_metadata' in table.column_names:
        struct = table.column('article_metadata').combine_chunks()
        get = lambda name: pc.struct_field(struct, name).to_pylist() if name in [f.name for f in struct.type] else []
    else:
        get = lambda name: table.column(name).to_pylist() if name in table.column_names else []
    return get('year'), get('license')


def validate(previous, new, allowed_licenses, changes=None):
    """changes: the changes.json of ReExtraction.merge, when the new version also changes published articles. The checks then
    accept those changes and no others."""
    r = Report()
    changes = changes or {}
    may_go, may_change, files_gone = (set(changes.get(k, [])) for k in ('removed_articles', 'changed_articles', 'removed_files'))

    # 1. Same files as the previous version
    for f in FLAT_FILES:
        r.expect(os.path.isfile(os.path.join(new, f)), f'file present: {f}')
    missing_dirs = [f'PMC{n}' for n in range(1, 10) if not os.path.isdir(os.path.join(new, f'PMC{n}'))]
    r.expect(not missing_dirs, 'image folders PMC1..PMC9 present', ', '.join(missing_dirs))
    if r.failed:
        return r

    # 2. Parquet schemas unchanged, no duplicate articles, previous articles kept
    new_articles = None
    for name in PARQUETS:
        p_old, p_new = os.path.join(previous, f'{name}.parquet'), os.path.join(new, f'{name}.parquet')
        s_old, s_new = pq.read_schema(p_old).remove_metadata(), pq.read_schema(p_new).remove_metadata()
        r.expect(s_old.equals(s_new), f'{name}.parquet schema matches previous',
                 '' if s_old.equals(s_new) else f'previous: {s_old} | new: {s_new}')
        ids_old, ids_new = article_ids(p_old), article_ids(p_new)
        dupes = [k for k, v in Counter(ids_new).items() if v > 1]
        r.expect(not dupes, f'{name}.parquet has one row per article',
                 f'{len(dupes)} duplicated article_ids, e.g. {dupes[:3]}' if dupes else f'{len(ids_new):,} articles')
        lost = set(ids_old) - set(ids_new) - may_go
        r.expect(not lost, f'{name}.parquet keeps every previous article', f'{len(lost)} missing, e.g. {list(lost)[:3]}' if lost else '')
        if changes:
            r.expect(not may_go & set(ids_new), f'{name}.parquet leaves out the removed articles')
        if name == 'metadata':
            new_articles = set(ids_new)
            added = len(set(ids_new) - set(ids_old))
            r.ok('new articles added', f'{added:,} (previous {len(set(ids_old)):,})') if added else r.warn('new articles added', '0')
    sets = {name: set(article_ids(os.path.join(new, f'{name}.parquet'))) for name in PARQUETS}
    r.expect(len({frozenset(s) for s in sets.values()}) == 1, 'all four parquet files cover the same articles')

    # 3. captions_and_labels.csv: same columns, stable IDs, parseable lists
    old_df = pd.read_csv(os.path.join(previous, 'captions_and_labels.csv'), low_memory=False)
    new_df = pd.read_csv(os.path.join(new, 'captions_and_labels.csv'), low_memory=False)
    r.expect(list(old_df.columns) == list(new_df.columns), 'captions columns identical and in the same order',
             '' if list(old_df.columns) == list(new_df.columns) else
             f'extra: {sorted(set(new_df.columns) - set(old_df.columns))}, missing: {sorted(set(old_df.columns) - set(new_df.columns))}')
    for col in ['file_id', 'file']:
        if col in new_df:
            d = new_df[col].duplicated().sum()
            r.expect(d == 0, f'{col} is unique', f'{d} duplicates' if d else '')
    shared = [c for c in KEY_COLUMNS if c in old_df and c in new_df]
    if changes:
        expected = old_df[~old_df['file'].isin(files_gone)].reset_index(drop=True)
        r.expect(not files_gone & set(new_df['file']), 'the removed images are not listed')
    else:
        expected = old_df
    head = new_df.iloc[:len(expected)][shared].reset_index(drop=True)
    if len(new_df) >= len(expected):
        differs = head.astype(str) != expected[shared].astype(str)
        allowed = expected['patient_id'].str.split('_').str[0].isin(may_change)
        for col in ('patient_id', 'main_image'):  # only these change, and only in the changed articles
            if col in differs:
                differs.loc[allowed, col] = False
        changed = differs.any(axis=1).sum()
    else:
        changed = len(expected)
    r.expect(changed == 0, 'previous rows keep their file_id, file, caption and patient',
             f'{changed:,} previous rows changed' if changed else f'{len(expected):,} previous rows' + (' (only the ids of the changed articles are different)' if changes else ' unchanged'))
    r.ok('new images added', f"{len(set(new_df['file']) - set(old_df['file'])):,} (total {len(new_df):,})")
    for col in LIST_COLUMNS:
        if col in new_df:
            bad = []
            for i, v in new_df[col].items():
                try:
                    parse_list(v)
                except Exception as e:
                    bad.append((i, str(e)))
            r.expect(not bad, f'{col}: every value parses as a list', f'{len(bad)} bad, first: {bad[0]}' if bad else '')
    if 'ml_labels_for_supervised_classification' in new_df:
        empty = new_df['ml_labels_for_supervised_classification'].astype(str).isin(['[]', 'nan']).sum()
        (r.ok if empty == 0 else r.warn)('every image has ML labels', f'{empty:,} without' if empty else '')
    if 'license' in new_df:
        bad_lic = new_df.loc[~new_df['license'].isin(allowed_licenses), 'license'].value_counts()
        r.expect(bad_lic.empty, 'image licenses within the allowed set', bad_lic.to_dict() if not bad_lic.empty else '')
    if 'main_image_link' in new_df:
        blank = new_df['main_image_link'].isna().sum()
        (r.ok if blank == 0 else r.warn)('main_image_link filled', f'{blank:,} rows blank' if blank else '')
    if new_articles is not None and 'patient_id' in new_df:
        orphans = set(new_df['patient_id'].str.split('_').str[0]) - new_articles
        r.expect(not orphans, 'every image belongs to an article in metadata.parquet', f'{len(orphans)} orphan PMCIDs' if orphans else '')

        # Images without a case (PMC123_img01) come from articles about a group of patients: one id per image, never in cases.parquet
        case_ids = {c['case_id'] for cs in pq.read_table(os.path.join(new, 'cases.parquet'), columns=['cases']).column('cases').to_pylist() for c in cs or []}
        no_case = new_df['patient_id'].str.contains(IMAGE_WITHOUT_CASE)
        added = ~new_df['file'].isin(set(old_df['file'])) | new_df['patient_id'].str.split('_').str[0].isin(may_change)
        lost = set(new_df.loc[added & ~no_case, 'patient_id']) - case_ids
        r.expect(not lost, 'every new image has a case, or an id of image without case', f'{len(lost)} without, e.g. {sorted(lost)[:3]}' if lost else '')
        repeated = new_df.loc[no_case, 'patient_id'].duplicated().sum()
        r.expect(not repeated and not case_ids & set(new_df.loc[no_case, 'patient_id']), 'images without a case have their own id and no case', f'{repeated} repeated ids' if repeated else f'{no_case.sum():,} images')
        if 'image_type' in new_df:
            charts = (no_case & (new_df['image_type'] == 'chart')).sum()
            r.expect(charts == 0, 'no charts among the images without a case', f'{charts} charts' if charts else '')

    # 4. Images on disk match the CSV exactly, in the PMCn/PMCnm/ layout, as .webp
    on_disk = image_files(new)
    listed = set(new_df['file'])
    missing = listed - set(on_disk)
    extra = set(on_disk) - listed
    r.expect(not missing, 'every CSV row has its image file', f'{len(missing):,} missing, e.g. {sorted(missing)[:2]}' if missing else '')
    (r.ok if not extra else r.warn)('no image files without a CSV row', f'{len(extra):,} extra, e.g. {sorted(extra)[:2]}' if extra else '')
    wrong_place = [f for f, rel in on_disk.items() if f in listed and rel != os.path.join(f[:4], f[:5], f)]
    r.expect(not wrong_place, 'images sit in PMCn/PMCnm/ folders', f'{len(wrong_place)} misplaced' if wrong_place else '')
    not_webp = [f for f in listed if not str(f).endswith('.webp')]
    r.expect(not not_webp, 'all image files are .webp', f'{len(not_webp)} not webp' if not_webp else '')
    if 'file_size' in new_df:
        sample = new_df[new_df['file'].isin(on_disk)].tail(2000)
        mism = sum(os.path.getsize(os.path.join(new, on_disk[f])) != s for f, s in zip(sample['file'], sample['file_size']))
        (r.ok if mism == 0 else r.warn)('file_size matches the file on disk (newest 2,000 rows)', f'{mism} differ' if mism else '')
    tiny = [f for f in listed if f in on_disk and os.path.getsize(os.path.join(new, on_disk[f])) < 200]
    (r.ok if not tiny else r.warn)('no placeholder images (< 200 bytes)', f'{len(tiny)} tiny files, e.g. {tiny[:2]}' if tiny else '')

    # 5. Data dictionary covers the columns
    dd = pd.read_csv(os.path.join(new, 'data_dictionary.csv'))
    documented = set(dd.loc[dd['file'] == 'captions_and_labels.csv', 'field'])
    undocumented = [c for c in new_df.columns if c not in documented]
    (r.ok if not undocumented else r.warn)('data_dictionary.csv documents every caption column', f'undocumented: {undocumented}' if undocumented else '')

    # 6. Summary numbers for the README and the Zenodo description
    years, licenses = metadata_fields(os.path.join(new, 'metadata.parquet'))
    cases = pq.read_table(os.path.join(new, 'cases.parquet'), columns=['cases']).column('cases')
    n_cases = pc.sum(pc.list_value_length(cases)).as_py()
    years = sorted(int(y) for y in years if str(y).isdigit())
    old_cases = pq.read_table(os.path.join(previous, 'cases.parquet'), columns=['cases']).column('cases')
    n_old_cases = pc.sum(pc.list_value_length(old_cases)).as_py()
    old_articles = set(article_ids(os.path.join(previous, 'metadata.parquet')))
    added_files = set(new_df['file']) - set(old_df['file'])
    by_zip = Counter(str(f)[:4] for f in added_files)
    r.summary = {
        'articles': len(new_articles or []), 'articles_added': len((new_articles or set()) - old_articles),
        'patients': n_cases, 'patients_added': n_cases - n_old_cases,
        'images': len(new_df), 'images_added': len(added_files), 'images_removed': len(set(old_df['file']) - set(new_df['file'])), 'articles_removed': len(old_articles - (new_articles or set())),
        'images_without_case': int(new_df['patient_id'].str.contains(IMAGE_WITHOUT_CASE).sum()) if 'patient_id' in new_df else 0,
        'year_range': [years[0], years[-1]] if years else None,
        'articles_per_year_last_5': {str(k): v for k, v in sorted(Counter(years).items())[-5:]},
        'images_by_license': {str(k): int(v) for k, v in new_df['license'].value_counts().items()} if 'license' in new_df else {},
        'images_by_type': {str(k): int(v) for k, v in new_df['image_type'].value_counts().items()} if 'image_type' in new_df else {},
        'new_images_per_zip': dict(sorted(by_zip.items())),
        'changed_zips': sorted(set(by_zip) | {str(f)[:4] for f in set(old_df['file']) - set(new_df['file'])}),
    }
    print('\nSummary for the release notes:')
    for key, value in r.summary.items():
        print(f'  {key}: {value}')
    print('  (zips not listed under new_images_per_zip are unchanged and can be kept from the previous version)')
    return r


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def package(new, out, remove_images=False):
    """Copy the flat files and build PMCn.zip whose entries start with 'PMCn/' (the layout of the published zips).
    remove_images: delete each PMCn image folder from `new` as soon as its zip is written and checked, so packaging
    needs room for only one zip at a time (the images are then only in the zips). Turned on automatically when the
    disk does not have room for all the zips."""
    os.makedirs(out, exist_ok=True)
    if not remove_images:
        needed = sum(os.path.getsize(os.path.join(d, f)) for n in range(1, 10)
                     for d, _, files in os.walk(os.path.join(new, f'PMC{n}')) for f in files)
        free = shutil.disk_usage(out).free
        if needed + 2e9 > free:
            remove_images = True
            print(f'The zips need {needed / 1e9:.1f} GB and the disk has {free / 1e9:.1f} GB free, so each image folder is '
                  f'removed as soon as its zip is built (the images stay in the zips).', flush=True)
    for f in FLAT_FILES:
        shutil.copy2(os.path.join(new, f), os.path.join(out, f))
    for n in range(1, 10):
        name = f'PMC{n}'
        folder = os.path.join(new, name)
        target = os.path.join(out, f'{name}.zip')
        if not os.path.isdir(folder):
            if os.path.exists(target):
                print(f'{name}.zip already built (its image folder was removed after zipping)', flush=True)
                continue
            raise FileNotFoundError(f'{folder} does not exist and {target} was not built')
        expected = 0
        # root_dir=new + base_dir=name keeps the top folder inside the zip (PMC1/PMC10/...).
        # Images are already compressed, so ZIP_STORED is faster and barely larger.
        with zipfile.ZipFile(target + '.tmp', 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for dirpath, dirnames, files in os.walk(folder):
                dirnames.sort()
                rel_dir = os.path.relpath(dirpath, new)
                z.write(dirpath, rel_dir + '/')
                for f in sorted(files):
                    z.write(os.path.join(dirpath, f), os.path.join(rel_dir, f))
                    expected += 1
        with zipfile.ZipFile(target + '.tmp') as z:
            stored = sum(1 for i in z.infolist() if not i.is_dir())
        if stored != expected:
            raise RuntimeError(f'{name}.zip has {stored} files instead of {expected}; nothing was removed')
        os.replace(target + '.tmp', target)
        size = os.path.getsize(target) / 1e9
        if remove_images:
            shutil.rmtree(folder)
            print(f'built {name}.zip ({expected:,} images, {size:.1f} GB); its image folder was removed', flush=True)
        else:
            print(f'built {name}.zip ({expected:,} images, {size:.1f} GB)', flush=True)
    with open(os.path.join(out, 'MD5SUMS.txt'), 'w') as m:
        for f in sorted(os.listdir(out)):
            if f != 'MD5SUMS.txt' and not f.endswith('.tmp'):
                m.write(f'{md5(os.path.join(out, f))}  {f}\n')
    total = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if not f.endswith('.tmp')) / 1e9
    print(f'Release files in {out} ({total:.1f} GB); checksums in MD5SUMS.txt (compare with Zenodo after upload).')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--previous', required=True)
    v.add_argument('--new', required=True)
    v.add_argument('--licenses', nargs='+', default=['CC BY', 'CC BY-NC-SA', 'CC BY-NC', 'CC0'])
    v.add_argument('--summary-json', default='', help='also write the checks and the summary to this JSON file')
    v.add_argument('--changes', default='', help='changes.json, when published articles were changed (multiversity.reextract)')
    p = sub.add_parser('package')
    p.add_argument('--new', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--remove-images', action='store_true',
                   help='delete each PMCn image folder once its zip is written (needs room for one zip at a time)')
    a = ap.parse_args()
    if a.cmd == 'validate':
        import json
        report = validate(a.previous, a.new, a.licenses, json.load(open(a.changes)) if a.changes else None)
        n_fail = sum(s == 'FAIL' for s, _, _ in report.rows)
        n_warn = sum(s == 'WARN' for s, _, _ in report.rows)
        print(f'\n{n_fail} failed, {n_warn} warnings.')
        if a.summary_json:
            with open(a.summary_json, 'w') as fh:
                json.dump({'failed': n_fail, 'warnings': n_warn, 'checks': [{'status': st, 'check': c, 'detail': str(d)} for st, c, d in report.rows],
                           'summary': report.summary}, fh, indent=2, default=str)
        sys.exit(1 if report.failed else 0)
    package(a.new, a.out, remove_images=a.remove_images)


if __name__ == '__main__':
    main()
