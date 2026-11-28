"""Pure helpers shared by the Streamlit UI.

These helpers deliberately avoid importing Streamlit so they can be unit-tested
in the project venv (where Streamlit is not installed).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_DOWNLOAD_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
_DOWNLOAD_SPEED_RE = re.compile(
    r"\bat\s+(Unknown\s+B/s|\d+(?:\.\d+)?\s*[A-Za-z]*/s)\b", re.IGNORECASE
)
_PROGRESS_RE = re.compile(r"^\[PROGRESS\]\s*(\d+(?:\.\d+)?)\s*\|\s*(.+)$")
_STEP_RE = re.compile(r"^\[Step\s*(\d)/4\]\s*(.+)$", re.IGNORECASE)

# Steps 1-4 get the first 85% of the sidebar bar; 100% is reserved for completion.
_STEP_ANCHORS = {1: 0.0, 2: 45.0, 3: 65.0, 4: 85.0}


def _clamp_pct(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def parse_pipeline_progress(line: str) -> tuple[float, str] | None:
    """Return ``(percent, message)`` for a runner output line we understand.

    Supports:
      * ``[PROGRESS] 12.5 | message`` (explicit runner progress)
      * ``[download]  42.3% of ...`` (yt-dlp progress; mapped into Step 1)
      * ``[Step 2/4] Extracting 16 kHz mono WAV audio...``
      * ``[PIPELINE COMPLETE] video_1``
    """
    text = line.strip()
    if not text:
        return None

    match = _PROGRESS_RE.match(text)
    if match:
        return _clamp_pct(float(match.group(1))), match.group(2).strip()

    match = _STEP_RE.match(text)
    if match:
        step = int(match.group(1))
        message = match.group(2).strip()
        anchor = _STEP_ANCHORS.get(step, float(max(0, step - 1) * 20))
        return anchor, f"Step {step}/4 — {message}"

    match = _DOWNLOAD_RE.search(text)
    if match:
        raw_pct = _clamp_pct(float(match.group(1)))
        message = f"Downloading video — {raw_pct:.0f}%"
        speed = _DOWNLOAD_SPEED_RE.search(text)
        if speed:
            message += f" · {speed.group(1).strip()}"
        # yt-dlp's 0-100% is shown as 0-45% of the Steps 1-4 bar so the
        # remaining steps still have room on the same indicator.
        return raw_pct * 0.45, message

    if text.startswith("[PIPELINE COMPLETE]"):
        return 100.0, "Audio pipeline complete"

    return None


def _fingerprint(payload: bytes | str | Path) -> str:
    """Fingerprint bytes or a file path (including mtime/size) for widget keys."""
    if isinstance(payload, (str, Path)):
        path = Path(payload)
        if path.exists():
            stat = path.stat()
            raw = f"{path.as_posix()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
        else:
            raw = f"{path.as_posix()}|missing".encode("utf-8")
    else:
        raw = bytes(payload)
    return hashlib.sha1(raw).hexdigest()[:12]


def audio_widget_key(
    prefix: str,
    segment_id: str,
    payload: bytes | str | Path,
    suffix: str = "",
) -> str:
    """Build a stable-but-changing key so Streamlit remounts changed audio."""
    raw = "|".join([prefix, str(segment_id), suffix, _fingerprint(payload)])
    return "audio-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def state_key(video_id: str, segment_id: str, field: str) -> str:
    """Namespace a Streamlit widget-state key by video, segment and field."""
    return f"studio::{video_id}::{segment_id}::{field}"
