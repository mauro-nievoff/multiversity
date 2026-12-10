"""Article metadata from a PubMed record parsed by Bio.Entrez.read (E-utilities efetch, db=pubmed).

The PubMed website now answers automated requests with a bot check, so the metadata that used to be
scraped from the abstract page is built here from the official API, in the same format.
"""
import re

_MONTHS = {str(i): m for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], start=1)}


def _attributes(element):
  return getattr(element, 'attributes', {}) or {}


def plain_text(value):
  """Text of an Entrez element without markup (titles can contain <i>, <sup>, ...)."""
  return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', str(value))).strip()


def _month(value):
  value = str(value)
  return _MONTHS.get(value.lstrip('0'), value)


def author_names(journal_article):
  """Author names as on PubMed's abstract page: 'ForeName LastName', or the group name."""
  names = []
  for author in journal_article.get('AuthorList', []):
    if 'LastName' in author:
      names.append(' '.join(p for p in [str(author.get('ForeName', '')).strip(), str(author['LastName']).strip()] if p))
    elif 'CollectiveName' in author:
      names.append(plain_text(author['CollectiveName']))
  return names


def journal_name(citation):
  journal = citation['Article'].get('Journal', {})
  return str(journal.get('ISOAbbreviation') or citation.get('MedlineJournalInfo', {}).get('MedlineTA') or journal.get('Title', ''))


def journal_detail(journal_article):
  """Citation detail in the style of PubMed's abstract page, e.g. '2026 Mar 5;18(3):e12345.' (starts with the year)."""
  issue = journal_article.get('Journal', {}).get('JournalIssue', {})
  pub_date = issue.get('PubDate', {})
  if 'Year' in pub_date:
    date = ' '.join(p for p in [str(pub_date['Year']), _month(pub_date.get('Month', '')), str(pub_date.get('Day', '')).lstrip('0')] if p)
  else:
    date = str(pub_date.get('MedlineDate', ''))
  if not date[:4].isdigit():  # fall back to the electronic publication date
    for article_date in journal_article.get('ArticleDate', []):
      date = ' '.join(p for p in [str(article_date.get('Year', '')), _month(article_date.get('Month', '')), str(article_date.get('Day', '')).lstrip('0')] if p)
  detail = date
  volume, number = str(issue.get('Volume', '')), str(issue.get('Issue', ''))
  if volume:
    detail += f';{volume}' + (f'({number})' if number else '')
  elif number:
    detail += f';({number})'
  pages = str(journal_article.get('Pagination', {}).get('MedlinePgn', ''))
  if not pages:
    elocations = [str(e) for e in journal_article.get('ELocationID', []) if _attributes(e).get('EIdType') != 'doi']
    pages = elocations[0] if elocations else ''
  if pages:
    detail += f':{pages}'
  return detail + '.'


def mesh_terms(citation):
  """MeSH terms as PubMed shows them ('Descriptor' or 'Descriptor / qualifier'), split into major and minor."""
  major, minor = [], []
  for heading in citation.get('MeshHeadingList', []):
    descriptor = heading['DescriptorName']
    descriptor_major = _attributes(descriptor).get('MajorTopicYN') == 'Y'
    qualifiers = heading.get('QualifierName', [])
    if not qualifiers:
      (major if descriptor_major else minor).append(str(descriptor))
    for qualifier in qualifiers:
      is_major = descriptor_major or _attributes(qualifier).get('MajorTopicYN') == 'Y'
      (major if is_major else minor).append(f'{descriptor} / {qualifier}')
  return {'major_mesh_terms': major, 'minor_mesh_terms': minor, 'mesh_terms': major + minor}


def keywords(citation):
  found = [str(k).strip().lower().replace('.', '') for keyword_list in citation.get('KeywordList', []) for k in keyword_list]
  return found or None


def abstract_text(journal_article):
  parts = journal_article.get('Abstract', {}).get('AbstractText', [])
  if not parts:
    return None
  lines = []
  for part in parts:
    label = _attributes(part).get('Label')
    text = plain_text(part)
    lines.append(f'{label.capitalize()}: {text}' if label else text)
  return '\n'.join(lines)


def article_metadata(pubmed_article, id_dict):
  """The article_metadata dict of MultiCaRe, built from one PubmedArticle record."""
  citation = pubmed_article['MedlineCitation']
  journal_article = citation['Article']
  detail = journal_detail(journal_article)
  mesh = mesh_terms(citation)
  return {
    'title': plain_text(journal_article.get('ArticleTitle', '')),
    'authors': list(dict.fromkeys(author_names(journal_article))),
    'journal': journal_name(citation),
    'journal_detail': detail,
    'year': detail[:4],
    'doi': id_dict.get('doi'),
    'pmid': id_dict.get('pmid'),
    'pmcid': id_dict.get('pmcid'),
    'mesh_terms': mesh['mesh_terms'],
    'major_mesh_terms': mesh['major_mesh_terms'],
    'keywords': keywords(citation),
    'abstract': abstract_text(journal_article),
    'link': f"https://pubmed.ncbi.nlm.nih.gov/{id_dict.get('pmid')}/",
  }
