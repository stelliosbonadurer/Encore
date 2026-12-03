"""Small, explicit working state shared by tools during one agent session."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Bound third-party titles shown in previews or used in playlist names.
MAX_LABEL_CHARS = 120


def clean_label(value: Any) -> str:
    """Return bounded, printable, single-line text from an untrusted title.

    Control and invisible formatting characters are removed so a title cannot
    rewrite the terminal or disguise an approval preview.
    """
    if not isinstance(value, str):
        return ""
    printable = "".join(ch if ch.isprintable() else " " for ch in value)
    text = " ".join(printable.split())
    return text if len(text) <= MAX_LABEL_CHARS else text[:MAX_LABEL_CHARS] + "…"


@dataclass
class SessionEvidence:
    """Evidence the deterministic executor may trust for later safety checks.

    The model may mention arbitrary MBIDs, but only ``verify_recordings`` writes
    to this set after every requested ID succeeds. Playlist-write tools consult
    the set before making network calls.
    """

    # A set gives constant-time membership checks and naturally removes repeats.
    verified_recording_mbids: set[str] = field(default_factory=set)
    # "Title by Artist" for each verified MBID, shown in approval previews.
    recording_labels: dict[str, str] = field(default_factory=dict)

    def record_verified(
        self, mbids: list[str], labels: dict[str, str] | None = None
    ) -> None:
        """Trust a complete batch only after verify_recordings succeeds."""
        # ``update`` is atomic at the logical batch boundary used by the caller.
        self.verified_recording_mbids.update(mbids)
        self.recording_labels.update(labels or {})

    def describe(self, mbid: str) -> str:
        """Name one recording for a preview, or say that it is not verified."""
        if mbid not in self.verified_recording_mbids:
            return f"{clean_label(mbid)} (not verified this session)"
        return self.recording_labels.get(mbid) or mbid

    def unverified(self, mbids: list[str]) -> list[str]:
        """Preserve request order while returning IDs not yet evidenced."""
        # Returning the actual missing IDs makes the model's recovery call clear.
        return [mbid for mbid in mbids if mbid not in self.verified_recording_mbids]
