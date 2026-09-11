"""String normalisation for matching skill and title strings.

Every rule here is applied identically to both sides of a comparison (the O*NET
string and the incoming query), so a rule only has to be consistent, not
linguistically correct. Rules that would merge distinct skills are avoided. That is
why ``C++``, ``C#``, ``.NET`` and ``Node.js`` keep their punctuation.
"""

from __future__ import annotations

import re
import unicodedata

# Removed outright (not replaced by a space), so "women's" -> "womens": trademark
# signs, straight and curly apostrophes, grave and acute accents.
_DROP = dict.fromkeys([ord(c) for c in "™®©'`"] + [0x2019, 0x2018, 0x00B4], None)
# Anything that is not a word character, whitespace, '+', '#' or '.' becomes a space.
# Underscore is a word character in regex terms but a separator in practice.
_OTHER = re.compile(r"[^\w\s+#.]|_")
# A dot survives only when a word character follows it: ".net" and "node.js" keep
# theirs, while "sr." and "inc." lose it.
_DOT_NOT_BEFORE_WORD = re.compile(r"\.(?!\w)")
_HAS_WORD = re.compile(r"\w")


def normalize_text(text: str) -> str:
    """Canonical matching form: NFKC, casefolded, punctuation-light, single-spaced."""
    s = unicodedata.normalize("NFKC", text).casefold().translate(_DROP)
    s = s.replace("&", " and ")
    s = _OTHER.sub(" ", s)
    s = _DOT_NOT_BEFORE_WORD.sub(" ", s)
    # Drop tokens made only of '+', '#' or '.' (e.g. a free-standing "+").
    return " ".join(t for t in s.split() if _HAS_WORD.search(t))


# Conservative on purpose: only abbreviations with one reading in job titles.
# Left out as ambiguous: "eng" (engineer/engineering), "dev" (developer/development),
# "tech" (technician/technology), "admin" (administrator/administrative), "it".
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

# Tokens that say how senior someone is, not what occupation they are in. "staff",
# "associate", "chief" and "head" are left out because O*NET uses them as part of
# occupation names ("Staff Nurse", "Strategy Associate", "Head Nurse").
SENIORITY_TOKENS: frozenset[str] = frozenset(
    {"senior", "junior", "lead", "principal", "entry", "level"}
    | {"i", "ii", "iii", "iv", "v", "1", "2", "3", "4", "5"}
)


def normalize_title(text: str) -> str:
    """``normalize_text`` plus expansion of unambiguous title abbreviations."""
    return " ".join(TITLE_ABBREVIATIONS.get(t, t) for t in normalize_text(text).split())


def strip_seniority(normalized: str) -> str:
    """Remove seniority tokens. Returns the input unchanged if nothing would remain."""
    kept = [t for t in normalized.split() if t not in SENIORITY_TOKENS]
    return " ".join(kept) if kept else normalized


def light_stem(token: str) -> str:
    """Plural folding for fuzzy matching only: developers -> developer.

    O*NET canonical titles are plural ("Software Developers") while the titles people
    write are singular. Exact matching never uses this.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "is", "us")):
        return token[:-1]
    return token


def match_tokens(normalized: str) -> list[str]:
    return [light_stem(t) for t in normalized.split()]


def acronym_aliases(raw: str) -> list[str]:
    """Aliases for names of the form "<words> ACRONYM <rest>" when the acronym spells
    the initials of the words just before it.

    "Structured query language SQL" -> ["sql", "structured query language"]. It returns
    nothing for "Microsoft SQL Server", because "SQL" does not abbreviate "Microsoft".
    """
    words = raw.split()
    for i, word in enumerate(words):
        n = len(word)
        if not (2 <= n <= 6 and word.isalpha() and word.isupper()) or i < n:
            continue
        initials = "".join(w[0] for w in words[i - n : i]).casefold()
        if initials == word.casefold():
            rest = normalize_text(" ".join(words[:i] + words[i + 1 :]))
            return [normalize_text(word), rest] if rest else [normalize_text(word)]
    return []


# Vendor prefixes people routinely omit ("Excel" for "Microsoft Excel"). Vendors whose
# name *is* the product in practice (Salesforce, SAP) are left out.
VENDOR_PREFIXES: frozenset[str] = frozenset(
    {"microsoft", "adobe", "oracle", "ibm", "google", "apple", "amazon", "autodesk", "intuit"}
)


def vendor_alias(normalized: str) -> str | None:
    tokens = normalized.split()
    if len(tokens) > 1 and tokens[0] in VENDOR_PREFIXES:
        return " ".join(tokens[1:])
    return None
