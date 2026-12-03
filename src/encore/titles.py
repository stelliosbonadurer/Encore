"""Normalize track titles so the same song compares equal across sources.

setlist.fm lists "Timebomb", while a ListenBrainz scrobble of the same song may
read "Timebomb - Live" or "Timebomb (Live at Red Rocks)". Only trailing
*version qualifiers* are stripped. A parenthetical that is part of the title,
such as "Drowning (... Again)", is kept.
"""

from __future__ import annotations

import re
import unicodedata

# Words that mark a version of a song rather than a different song.
_QUALIFIERS = (
    "live",
    "remaster",
    "remastered",
    "version",
    "edit",
    "radio edit",
    "mono",
    "stereo",
    "demo",
    "acoustic",
    "single",
    "bonus track",
)
_QUALIFIER = "|".join(re.escape(word) for word in _QUALIFIERS)
# " - Live", " - 2011 Remaster", " - Live at The Fillmore"
_DASH_SUFFIX = re.compile(rf"\s+[-–—]\s+[^-–—]*\b(?:{_QUALIFIER})\b[^-–—]*$", re.IGNORECASE)
# "(Live)", "[Remastered 2009]", "(Live at Red Rocks)"
_BRACKET_SUFFIX = re.compile(rf"\s*[(\[][^)\]]*\b(?:{_QUALIFIER})\b[^)\]]*[)\]]\s*$", re.IGNORECASE)
_PUNCTUATION = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalize_title(title: str | None) -> str:
    """Return a comparison key: qualifiers stripped, accents folded, punctuation removed."""
    if not title:
        return ""
    text = unicodedata.normalize("NFKC", title).strip()
    # Strip repeated trailing qualifiers ("Song (Live) - 2011 Remaster").
    for _ in range(3):
        stripped = _BRACKET_SUFFIX.sub("", _DASH_SUFFIX.sub("", text)).strip()
        if stripped == text:
            break
        text = stripped
    return fold_text(text)


def fold_text(text: str) -> str:
    """Return lowercase words only: accents folded and punctuation removed."""
    text = unicodedata.normalize("NFKC", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    # Apostrophes join words ("Nothin'", "Béla's") rather than split them.
    text = text.replace("'", "").replace("’", "")
    text = _PUNCTUATION.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
