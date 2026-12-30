import re
from multiversity import multicare_creator as mcc

# A fake PubMed: 26,000 articles published on 2026/01/01 (added to PubMed over two years, 12,000 of them on one month),
# 500 on 2026/01/02 and 300 in February.
ARTICLES = ([(str(i), '2026/01/01', f'2025/{1 + i % 12:02d}/{1 + i % 28:02d}') for i in range(14000)] +
            [(str(20000 + i), '2026/01/01', f'2026/03/{1 + i % 28:02d}') for i in range(12000)] +
            [(str(40000 + i), '2026/01/02', '2026/01/05') for i in range(500)] +
            [(str(50000 + i), '2026/02/10', '2026/02/12') for i in range(300)])


def matching(search, date_string):
  entry = re.search(r'AND (\S+)\[Date - Entry\]', search)
  return [p for p, pub, ent in ARTICLES if pub.startswith(date_string) and (not entry or ent.startswith(entry.group(1)))]


def make_downloader():
  crd = object.__new__(mcc.CaseReportDownloader)
  crd.search_string = 'case'
  crd.start_year = crd.end_year = '2026'
  def amount(search, year, month=None, day=None):
    return len(matching(search, '/'.join(str(x) for x in (year, month, day) if x)))
  crd._get_result_amount = amount
  crd._get_pmid_list = lambda search, date_string: matching(search, date_string)[:10000]   # PubMed returns at most 10k
  return crd


def test_a_day_with_more_than_10k_results_is_retrieved_in_full(capsys):
  ids = make_downloader()._get_pmids()
  assert len(ids) == len(ARTICLES) == len(set(ids))
  assert 'could not be extracted' not in capsys.readouterr().out


def test_entry_date_split_reports_what_it_could_not_get():
  crd = make_downloader()
  ids, missing = crd._get_pmids_by_entry_date(2026, '01', '01', expected=26005)
  assert len(ids) == 26000 and missing == 5
