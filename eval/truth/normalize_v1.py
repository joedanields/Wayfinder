"""Frozen title normalisation for ground truth, version ``title-norm-v1``.

A verbatim snapshot, taken 2026-09-11, of the title-normalisation rules in
``wayfinder.text.normalize``. It is copied, not imported, on purpose: ground truth must
not move when the system under test changes how it normalises titles.
``tests/test_truth.py`` pins this file's hash. To change the rules, add a
``normalize_v2.py`` beside this one and bump the version; never edit this file.
"""

from __future__ import annotations

import re
import unicodedata

VERSION = "title-norm-v1"

_DROP = dict.fromkeys([ord(c) for c in "™®©'`"] + [0x2019, 0x2018, 0x00B4], None)
_OTHER = re.compile(r"[^\w\s+#.]|_")
_DOT_NOT_BEFORE_WORD = re.compile(r"\.(?!\w)")
_HAS_WORD = re.compile(r"\w")

TITLE_ABBREVIATIONS: dict[str, str] = {
    "sr": "senior",
    "snr": "senior",
    "jr": "junior",
    "mgr": "manager",
    "asst": "assistant",
    "assoc": "associate",
    "dir": "director",
    "vp": "vice president",
    "svp": "senior vice president",
    "evp": "executive vice president",
    "avp": "assistant vice president",
    "rep": "representative",
    "coord": "coordinator",
    "mktg": "marketing",
    "ops": "operations",
    "hr": "human resources",
    "qa": "quality assurance",
}

SENIORITY_TOKENS: frozenset[str] = frozenset(
    {"senior", "junior", "lead", "principal", "entry", "level"}
    | {"i", "ii", "iii", "iv", "v", "1", "2", "3", "4", "5"}
)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).casefold().translate(_DROP)
    s = s.replace("&", " and ")
    s = _OTHER.sub(" ", s)
    s = _DOT_NOT_BEFORE_WORD.sub(" ", s)
    return " ".join(t for t in s.split() if _HAS_WORD.search(t))


def normalize_title(text: str) -> str:
    return " ".join(TITLE_ABBREVIATIONS.get(t, t) for t in normalize_text(text).split())


def strip_seniority(normalized: str) -> str:
    kept = [t for t in normalized.split() if t not in SENIORITY_TOKENS]
    return " ".join(kept) if kept else normalized
