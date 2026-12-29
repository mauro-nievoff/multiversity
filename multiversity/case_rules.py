"""Rules about the text of a case: whom it is about, which later sections complete it, and which articles with
"review" or "study" in the title are real case reports.

They only look at words and headings, so they need no model and can be read, tested and changed easily.
"""
import re

GROUP_ID = 'img'   # images of an article about a group of patients: PMC123_img01, PMC123_img02, ... (one id per image, no case row)
IMAGE_WITHOUT_CASE = re.compile(rf'_{GROUP_ID}\d+$')

_PERSON = r'(?:patient|participant|proband|subject|child|infant|neonate|newborn|boy|girl|man|woman|male|female|gentleman|lady)'
_UNIT = r'(?:year|yr|month|week|day)s?'
_SINGULAR = re.compile(rf'\b(?:the|our|this|his|her|a|an|index|one)\s+(?:[\w-]+\s+){{0,3}}?(?:{_PERSON}|case)\b'
                       r'(?!\s*(?:series|control|-control|fatality|definition|report form))|\b(?:he|she)\b', re.I)
_PLURAL = re.compile(r'\b(?:patients|participants|cases|subjects|respondents|children|infants|women|men|volunteers|donors|eyes)\b', re.I)
_ONE_AGE = re.compile(rf'\b(?:a|an|the|our|this)\s+(?:[\w-]+\s+){{0,4}}?\d{{1,3}}[\s-]*{_UNIT}[\s-]*(?:and[\w\s-]{{1,25}})?old\b'
                      r'|\b(?:man|woman|male|female|boy|girl|patient)\W+(?:was\s+)?aged?\s+(?:of\s+)?\d{1,3}\b', re.I)
# "A 66-year-old woman presented...": the text starts by introducing one patient
_OPENING = re.compile(rf'\b(?:an?|the|our|this)\s+(?:[\w-]+\s+){{0,4}}?\d{{1,3}}[\s-]*{_UNIT}[\s-]*old\b(?:[\s,-]+[\w-]+){{0,4}}?\s+{_PERSON}\b'
                      r'[^.]{0,120}?\b(?:present|admitted|referred|visited|complain|diagnosed|was|had|with|who|underwent)', re.I)


def whom_about(text, trust_opening = True):
  """Whom a case text is about: 'one patient', 'several patients' or 'no patient'.
  It compares the words for one patient with the words for several. trust_opening: a text that starts by introducing one
  patient ("A 66-year-old woman presented...") counts as one patient, even if it mentions other patients later."""
  if trust_opening and _OPENING.search(text[:400]):
    return 'one patient'
  one = len(_SINGULAR.findall(text)) + 3 * len(_ONE_AGE.findall(text))
  many = len(_PLURAL.findall(text))
  if not one and not many:
    return 'no patient'
  return 'several patients' if many > one else 'one patient'


# ---------- Sections that complete a case ----------

# Never added to a case. The first one after the case also closes it: nothing after it is added.
_CLOSING = re.compile(r"discussion|conclusion|conclud|introduction|background|literature|review of|limitation|^summary|perspective|learning point|teaching point"
                      r"|key (point|message|clinical)|take[- ]?(home|away)|lessons?\b|clinical (significance|message|implication)|patient.s? perspective|acknowledg|consent|ethic"
                      r"|\bfund(ing|ed|s)?\b|conflict|competing|disclosure|declaration|author|contribut|data (availability|sharing)|availab|abbreviation|^references?$"
                      r"|supplementa(?:ry|l) (?:material|data|file|information|table|figure)|appendix|supporting information", re.I)
_CLOSING_TYPES = {'INTRO', 'DISCUSS', 'CONCL', 'REF', 'SUPPL', 'ACK_FUND', 'AUTH_CONT', 'COMP_INT', 'ABBR', 'APPENDIX', 'REVIEW_INFO', 'KEYWORD'}
# Not added when the text is about several patients: there they describe the group
_GROUP_SECTIONS = re.compile(r'results?\b|methods?\b|findings', re.I)


def body_paragraphs(soup):
  """The paragraphs of the article body (BioC XML), in order, each with the headings above it."""
  paragraphs, headings = [], {}
  for passage in soup.find_all('passage'):
    infon = {i.get('key'): i.text for i in passage.find_all('infon', recursive = False)}
    kind, section, text = infon.get('type', ''), infon.get('section_type', ''), passage.find('text', recursive = False)
    if text is None or section in ('TITLE', 'ABSTRACT', 'FIG', 'TABLE'):
      continue
    title = re.fullmatch(r'title(?:_(\d+))?', kind)
    if title:
      level = int(title.group(1) or 1)
      headings = {l: h for l, h in headings.items() if l < level}
      headings[level] = text.text.strip()
    elif kind == 'paragraph':
      paragraphs.append({'headings': [headings[l] for l in sorted(headings)], 'section': section, 'text': text.text})
  return paragraphs


def _closes(paragraph):
  return paragraph['section'] in _CLOSING_TYPES or any(_CLOSING.search(h) for h in paragraph['headings'])


def complete_case(case_text, paragraphs, figure_numbers, cited_in):
  """Adds to the only case of an article the later sections (treatment, outcome, pathology...) that cite figures the case does
  not cite. Cases whose figures are all cited do not change.

  - Only sections after the start of the case and before the first closing one (discussion, conclusion, introduction...).
  - Sections are added in order and whole, up to the last one that cites a missing figure.
  - If the text is about several patients, sections called results, methods or findings are not added.
  figure_numbers: numbers of the article's figures. cited_in: function that returns the figure numbers cited in a text."""
  lines = [l.strip() for l in case_text.split('\n') if l.strip()]
  inside = [bool(p['text'].strip()) and all(l.strip() in lines for l in p['text'].strip().split('\n')) for p in paragraphs]
  missing = set(figure_numbers) - set(cited_in(case_text))
  if not missing or not any(inside):
    return case_text
  start, end = inside.index(True), len(inside) - 1 - inside[::-1].index(True)
  limit = next((i for i in range(end + 1, len(paragraphs)) if _closes(paragraphs[i])), len(paragraphs))
  allowed = [i for i in range(start, limit) if not inside[i] and not _closes(paragraphs[i])]
  about = whom_about(' '.join([case_text] + [paragraphs[i]['text'] for i in allowed]), trust_opening = False)
  if about == 'no patient':
    return case_text
  if about == 'several patients':
    allowed = [i for i in allowed if not any(_GROUP_SECTIONS.search(h) for h in paragraphs[i]['headings'])]
  citing = [i for i in allowed if missing & set(cited_in(paragraphs[i]['text']))]
  if not citing:
    return case_text
  last = max(i for i in allowed if paragraphs[i]['headings'] == paragraphs[citing[-1]]['headings'])
  # The paragraphs of the case keep their place, so a section between two of them is added between them
  added = {i for i in allowed if i <= last}
  completed = '\n'.join(paragraphs[i]['text'].strip() for i in range(len(paragraphs)) if inside[i] or i in added)
  if all(l in completed for l in lines):
    return completed
  return '\n'.join([case_text] + [paragraphs[i]['text'].strip() for i in sorted(added)])  # never lose any of the original text


# ---------- Titles with "review" or "study" ----------

_NOT_CASES = re.compile(r'systematic|scoping|meta-?analy|erratum|corrigendum|retraction|guideline', re.I)
_CASE_HEADING = re.compile(r'\b(?:case|clinical|patient) (?:reports?|presentations?|descriptions?|illustrations?|history)\b|\bcases? presentat|presentation of (?:the )?case'
                           r'|illustrative case|^[\W\d.]*(?:the )?cases?[\W\d]*$', re.I)


def is_case_report_with_review(title, cases, soup):
  """True for case reports whose title says "review" or "study" ("...: report and literature review"): they have a section for
  the case, some case is about one patient, and the title is not that of a systematic review or a correction."""
  if _NOT_CASES.search(title) or not any(whom_about(c) == 'one patient' for c in cases):
    return False
  for passage in soup.find_all('passage'):
    infon = {i.get('key'): i.text for i in passage.find_all('infon', recursive = False)}
    text = passage.find('text', recursive = False)
    if infon.get('section_type') == 'CASE':
      return True
    if text is not None and infon.get('type', '').startswith('title') and infon.get('section_type') != 'ABSTRACT' and _CASE_HEADING.search(text.text):
      return True
  return False
