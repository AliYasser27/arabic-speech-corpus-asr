"""
Arabic text normalization used before comparing the two ASR transcripts.

Implements the normalization rules required by the course specification:

1. Remove diacritics (tashkeel) and tatweel (كشيدة).
2. Normalize all Hamza forms (أ, إ, آ) to plain Alif (ا).
3. Convert Ta Marbuta (ة) to Ha (ه)  -- direction follows the course brief.
4. Convert Alef Maqsura (ى) to Ya (ي).
5. Remove all punctuation and collapse whitespace.

Arabic-Indic digits are mapped to ASCII digits as a convenience so that the
two ASR systems can be compared digit-for-digit.

Keep this module import-light (stdlib only): it is used by the runner, the
unit tests and the annotation app.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics: harakat, tanween, shadda, sukun, superscript alef,
# Quranic annotation marks and the small high/low marks.
_DIACRITICS = (
    "\u0610-\u061A"   # Arabic signs
    "\u064B-\u065F"   # fathatan .. wavy hamza below
    "\u0670"          # superscript alef
    "\u06D6-\u06DC"   # small high signs
    "\u06DF-\u06E8"   # small high marks
    "\u06EA-\u06ED"   # empty centre / small low marks
)
_DIACRITICS_RE = re.compile(f"[{_DIACRITICS}]")

_TATWEEL_RE = re.compile("\u0640")

# أ (U+0623), إ (U+0625), آ (U+0622), ٱ (U+0671) -> ا (U+0627)
_ALEF_RE = re.compile("[\u0623\u0625\u0622\u0671]")

_TA_MARBUTA_RE = re.compile("\u0629")
_ALEF_MAQSURA_RE = re.compile("\u0649")
_HAMZA_ON_YA_RE = re.compile("\u0626")   # ئ
_HAMZA_ON_WAW_RE = re.compile("\u0624")  # ؤ

# Arabic-Indic and Eastern Arabic-Indic digits -> ASCII.
_DIGIT_MAP = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9",
    "01234567890123456789",
)

_WHITESPACE_RE = re.compile(r"\s+")


def _is_punctuation(ch: str) -> bool:
    """True for Unicode punctuation and symbol characters we want removed."""
    if ch.isspace():
        return False
    category = unicodedata.category(ch)
    return category.startswith("P") or category == "Sm"


def normalize_arabic(text: str | None) -> str:
    """
    Normalize an Arabic transcript for cross-ASR comparison.

    The function is idempotent: ``normalize(normalize(x)) == normalize(x)``.

    Args:
        text: raw transcript from either ASR system (may be ``None``).

    Returns:
        A normalized, whitespace-collapsed string (possibly empty).
    """
    if not text:
        return ""

    out = unicodedata.normalize("NFKC", str(text)).lower()
    out = _DIACRITICS_RE.sub("", out)
    out = _TATWEEL_RE.sub("", out)
    out = _ALEF_RE.sub("\u0627", out)
    out = _TA_MARBUTA_RE.sub("\u0647", out)
    out = _ALEF_MAQSURA_RE.sub("\u064A", out)
    out = _HAMZA_ON_YA_RE.sub("\u064A", out)
    out = _HAMZA_ON_WAW_RE.sub("\u0648", out)
    out = out.translate(_DIGIT_MAP)

    # Drop punctuation/symbols, keep letters, digits and spaces.
    out = "".join(ch for ch in out if not _is_punctuation(ch))

    return _WHITESPACE_RE.sub(" ", out).strip()


def normalize_arabic_for_eval(text: str | None) -> str:
    """
    Lightweight dialectal Arabic text normalization used exclusively during CER/WER evaluation.

    Normalizes orthographic variations common across Egyptian, Gulf, Levantine, and MSA dialects
    without modifying stored transcripts:
      - All forms of Alef (أ, إ, آ, ٱ) -> plain Alef (ا)
      - Ta Marbuta (ة) -> Ha (ه)
      - Alef Maqsura (ى) -> Ya (ي)
      - Strips Arabic diacritics (tashkeel), tatweel, and punctuation marks.
      - Collapses whitespace.
    """
    if not text:
        return ""

    out = unicodedata.normalize("NFKC", str(text))
    out = _DIACRITICS_RE.sub("", out)
    out = _TATWEEL_RE.sub("", out)
    out = _ALEF_RE.sub("\u0627", out)
    out = _TA_MARBUTA_RE.sub("\u0647", out)
    out = _ALEF_MAQSURA_RE.sub("\u064A", out)
    out = _HAMZA_ON_YA_RE.sub("\u064A", out)
    out = _HAMZA_ON_WAW_RE.sub("\u0648", out)
    out = out.translate(_DIGIT_MAP)

    # Strip punctuation and symbol characters
    out = "".join(ch for ch in out if not _is_punctuation(ch))
    return _WHITESPACE_RE.sub(" ", out).strip()


def tokenize(text: str) -> list[str]:
    """Split a normalized transcript into whitespace-delimited tokens."""
    normalized = normalize_arabic(text)
    return normalized.split() if normalized else []
