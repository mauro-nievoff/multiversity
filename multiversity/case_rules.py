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

_NUMBER = (r'(?:\d{1,3}|(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s-](?:one|two|three|four|five|six|seven|eight|nine))?'
           r'|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen))')
# Other ways to introduce one patient: "Twenty-one-year-old female patient", "a previously well, 64-year-old man", "White male patient, sixty-one
# years old", "Mrs B.K 52 years old". Only used when the text has none of the usual ones
_ONE_BY_NAME = re.compile(rf'\b{_NUMBER}[\s-]*{_UNIT}[\s-]*old\b(?:[\s,()-]+[^\s,()-]+){{0,4}}?[\s,()-]+(?:{_PERSON}|adult|baby)\b'
                          rf'|\b(?:{_PERSON}|baby|mrs?|ms|miss)\b\.?(?:[\s,()-]+[^\s,()-]+){{0,3}}?[\s,()-]+{_NUMBER}[\s-]*{_UNIT}[\s-]*old\b', re.I)
_CADAVER = re.compile(r'\bcadavers?\b', re.I)
# People who are not called patients: "9 male workers", "two individuals"
_SEVERAL_PEOPLE = re.compile(rf'\b{_NUMBER}\s+(?:[\w-]+\s+){{0,4}}?(?:workers|individuals|people|persons|employees|siblings|brothers|sisters|relatives|family members|probands)\b|\beach (?:patient|case)\b', re.I)
# Before the introduction: the patient is one of several, or comes from another publication
_NOT_THE_ONLY_ONE = re.compile(rf'\b(?:both|{_NUMBER})\s+(?:[\w-]+\s+){{0,2}}?(?:patients|cases|children|infants|women|men)\b|\bone of (?:them|these|the)\b|\bet al\b', re.I)


def whom_about(text, trust_opening = True):
  """Whom a case text is about: 'one patient', 'several patients' or 'no patient'.
  It compares the words for one patient with the words for several. trust_opening: a text that starts by introducing one
  patient ("A 66-year-old woman presented...") counts as one patient, even if it mentions other patients later."""
  if trust_opening:
    opening = _OPENING.search(text[:400])
    if opening and not _NOT_THE_ONLY_ONE.search(text[:opening.end()]):
      return 'one patient'
  one = len(_SINGULAR.findall(text)) + 3 * len(_ONE_AGE.findall(text))
  many = len(_PLURAL.findall(text))
  if not one and not many:  # neither is called a patient: other ways to say it, except for animals
    if about_animal(text) or _CADAVER.search(text):
      return 'no patient'
    if _SEVERAL_PEOPLE.search(text):
      return 'several patients'
    return 'one patient' if _ONE_BY_NAME.search(text) else 'no patient'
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
  # PMC gives a section with an unknown heading the type of the section before it: a "Case study" after the introduction is
  # marked as INTRO. So the headings decide, and the type is only used when there are none.
  if any(paragraph['headings']):
    return any(_CLOSING.search(h) for h in paragraph['headings'])
  return paragraph['section'] in _CLOSING_TYPES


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

_CORRECTION = re.compile(r'erratum|corrigendum|retraction', re.I)
_SYSTEMATIC = re.compile(r'systematic|scoping|meta-?analy|guideline', re.I)
# Headings of a section that presents the article's own case ("Case presentation", "Illustrative case", "Case A")
_OWN_CASE = re.compile(r'\bcases? (?:presentations?|descriptions?|illustrations?|history)\b|presentation of (?:the )?case|illustrative (?:case|patient)'
                       r'|^[\W\d.]*(?:the |our )?cases?(?:\s+(?:\d+|[a-z]))?[\W\d]*$', re.I)
# "Case reports" can also be the part of a review about other people's cases, so it is not enough in systematic reviews
_CASE_REPORT = re.compile(r'^[\W\d.]*(?:clinical )?(?:case|clinical) (?:reports?|summary)[\W\d]*$', re.I)


def is_systematic_review(title):
  return bool(_SYSTEMATIC.search(title))


def cases_of_review(title, cases, headings):
  """The cases to keep from an article with "review" or "study" in the title, which is usually not a case report.
  They are kept when a section presents the article's own case ("...: report and literature review") and some case is about one
  patient. Systematic and scoping reviews need a clearer heading ("Case presentation", "Illustrative case"), and only their cases
  about one patient are kept. Corrections are left out."""
  one_patient = [c for c in cases if whom_about(c) == 'one patient']
  if _CORRECTION.search(title) or not one_patient:
    return []
  own_case = any(_OWN_CASE.search(h) for h in headings)
  if is_systematic_review(title):
    return one_patient if own_case else []
  return cases if own_case or any(_CASE_REPORT.search(h) for h in headings) else []


def body_headings(soup):
  """The headings of the article body (BioC XML), in order."""
  found = []
  for passage in soup.find_all('passage'):
    infon = {i.get('key'): i.text for i in passage.find_all('infon', recursive = False)}
    text = passage.find('text', recursive = False)
    if text is not None and infon.get('type', '').startswith('title') and infon.get('section_type') not in ('TITLE', 'ABSTRACT', 'FIG', 'TABLE'):
      found.append(text.text.strip())
  return found


# ---------- Animals ----------

_SPECIES = (r'(?:dogs?|cats?|kittens?|pupp(?:y|ies)|horses?|mares?|geldings?|stallions?|foals?|pon(?:y|ies)|cows?|heifers?|bulls?|cattle|ewes?|sheep|lambs?|goats?|pigs?|piglets?|sows?'
            r'|rabbits?|ferrets?|monkeys?|macaques?|parrots?|cockatoos?|tortoises?|turtles?|snakes?|llamas?|alpacas?|camels?|donkeys?|rats?|mice|mouse|hamsters?|guinea pigs?|elephants?|lions?|tigers?|rhinoceros|wol(?:f|ves)|fox(?:es)?'
            r'|retrievers?|terriers?|(?:german|australian|belgian) shepherds?|spaniels?|poodles?|bulldogs?|dachshunds?|rottweilers?|beagles?|collies?|huskys?|huskies|chihuahuas?|shih[ -]tzus?|schnauzers?|mastiffs?|shorthairs?|longhairs?|crossbreeds?)')
_HUMAN = re.compile(r'\b(?:man|woman|men|women|boy|girl|gentleman|lady|child|children|mrs?|husband|wife|caucasian|hispanic|smoker|years? old (?:male|female) patient|year-old (?:male|female) patient)\b', re.I)
_NOT_THE_PATIENT = r'(?!\s+(?:bites?|scratch|owners?|lovers?|handlers?|scans?|breeders?|keepers?|farm|groomers?|trainers?|riders?|sellers?|hunters?|allerg|hair|dander|saliva|riding|model))'
# The species has to come before any verb: "a 38-year-old female presented with calf pain" is a person.
# Words and separators have no characters in common, so there is only one way to split a text and the search is always fast
_ANIMAL_WITH_AGE = re.compile(rf'\b{_NUMBER}[\s-]*{_UNIT}[\s-]*old\b(?:[\s,();-]+(?!(?:man|woman|boy|girl|gentleman|lady|child|patient|farmer|son|daughter|who|whose|with|was|were|is|had|has|and|came|present\w*|admitted|referred|visited|complain\w*|suffer\w*|develop\w*|underwent)\b)[^\s,();-]+){{0,10}}?'
                              rf'[\s,();-]+{_SPECIES}\b{_NOT_THE_PATIENT}', re.I)
_ANIMAL_TITLE = re.compile(rf'\b(?:in|of|from)\s+(?:an?|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:[\w-]+\s+){{0,4}}?{_SPECIES}\b{_NOT_THE_PATIENT}|\bin (?:dogs|cats|horses|cattle)\b', re.I)


def about_animal(case_text, title = '', mesh_terms = None):
  """True for veterinary cases. PubMed's MeSH terms come first: with Humans and without Animals, it is never an animal.
  Otherwise, it is an animal if the start of the case introduces it with its age ("a 4-year-old male Labrador retriever"), or if no
  man, woman or child is mentioned and the title ("... in a dog") or the MeSH terms (Animals, without Humans) say so."""
  terms = {t.split(' / ')[0] for t in mesh_terms or []}
  if 'Humans' in terms and 'Animals' not in terms:
    return False
  if _ANIMAL_WITH_AGE.search(case_text[:300]):
    return True
  if _HUMAN.search(case_text):
    return False
  return bool(_ANIMAL_TITLE.search(title)) or ('Animals' in terms and 'Humans' not in terms)


def animal_cases(texts, title = '', mesh_terms = None):
  """Which cases of an article are about animals (a list of True/False). When one is, the others are too, even if they do not name the
  species ("Case 2, a 7-year-old neutered male..."), unless they mention a man, woman or child, or the MeSH terms include Humans."""
  found = [about_animal(t, title, mesh_terms) for t in texts]
  if any(found) and not any(t.split(' / ')[0] == 'Humans' for t in mesh_terms or []):
    found = [f or not _HUMAN.search(t) for f, t in zip(found, texts)]
  return found
