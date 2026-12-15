"""Shared HTTP settings.

Zenodo (December 2026) answers 403 Forbidden to the generic `python-requests/x.y` User-Agent,
so every request the library makes identifies itself as multiversity instead.
"""
from importlib import metadata

import requests

try:
  _VERSION = metadata.version("multiversity")
except metadata.PackageNotFoundError:
  _VERSION = "dev"

USER_AGENT = f"multiversity/{_VERSION} (+https://github.com/mauro-nievoff/multiversity)"
HEADERS = {"User-Agent": USER_AGENT}


def new_session():
  """A requests.Session that sends the multiversity User-Agent."""
  session = requests.Session()
  session.headers.update(HEADERS)
  return session
