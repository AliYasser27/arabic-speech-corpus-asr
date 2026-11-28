from __future__ import annotations

import codecs
import difflib
import io
import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

# Ensure the project root is on sys.path so "from src.annotation..." works
# regardless of where streamlit is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

from src.annotation.corpus_manager import (
    add_custom_segment,
    adjust_segment_bounds,
    build_corpus_zip,
    compute_report_summary,
    delete_segment,
    export_final_dataset,
    get_available_videos,
    get_context_audio_bytes,
    get_latest_review_note,
    get_segment_audio_bytes,
    is_human_modified_series,
    load_corpus,
    load_regions,
    load_video_source_url,
    merge_with_next,
    save_corpus,
    save_regions_and_redraw,
    split_segment,
    update_segment_row,
)
from src.annotation.ui_helpers import audio_widget_key, parse_pipeline_progress, state_key

# Cache audio slice extractors so repeated reruns never re-read the master WAV
get_segment_audio_bytes = st.cache_data(max_entries=32, show_spinner=False)(get_segment_audio_bytes)
get_context_audio_bytes = st.cache_data(max_entries=32, show_spinner=False)(get_context_audio_bytes)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Arabic Speech Corpus Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme-adaptive CSS (works across Light and Dark mode)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Tighten top padding */
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2rem !important;
    }

    /* Tab strip styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 2px solid rgba(100,116,139,0.18);
        padding-bottom: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0.5rem 1.1rem !important;
        border-radius: 6px 6px 0 0 !important;
        border: 1px solid transparent !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        border-color: rgba(100,116,139,0.25) !important;
        border-bottom-color: transparent !important;
        background: rgba(37,99,235,0.08) !important;
        color: #2563EB !important;
    }

    /* Arabic text container — RTL with native Arabic font stack */
    .arabic-card {
        direction: rtl;
        text-align: right;
        font-size: 1.16rem;
        line-height: 2;
        border: 1.5px solid rgba(100,116,139,0.25);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        min-height: 78px;
        font-family: 'Segoe UI', Tahoma, 'Noto Naskh Arabic', 'Traditional Arabic', serif;
        background: rgba(100,116,139,0.06);
    }
    textarea {
        direction: rtl !important;
        text-align: right !important;
        font-size: 1.1rem !important;
        line-height: 1.85 !important;
        font-family: 'Segoe UI', Tahoma, 'Noto Naskh Arabic', 'Traditional Arabic', serif !important;
    }

    /* Word-diff badges */
    .diff-del {
        background: rgba(220,38,38,0.15);
        color: #DC2626;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: 600;
    }
    .diff-ins {
        background: rgba(22,163,74,0.15);
        color: #16A34A;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: 600;
    }

    /* Status pill */
    .status-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .pill-accepted  { background: rgba(22,163,74,0.15);  color: #15803D; }
    .pill-review    { background: rgba(234,179,8,0.15);   color: #A16207; }
    .pill-difficult { background: rgba(220,38,38,0.15);   color: #DC2626; }

    /* Metadata chips */
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.5rem 0 0.8rem;
    }
    .chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        border: 1px solid rgba(100,116,139,0.3);
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.8rem;
        background: rgba(100,116,139,0.07);
    }
    .chip b { font-weight: 700; }

    /* ASR model badges */
    .badge-a {
        display: inline-block;
        background: rgba(37,99,235,0.12);
        color: #1D4ED8;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .badge-b {
        display: inline-block;
        background: rgba(5,150,105,0.12);
        color: #047857;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }

    /* Keyboard shortcut hint bar */
    .shortcut-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        align-items: center;
        background: rgba(100,116,139,0.06);
        border: 1px solid rgba(100,116,139,0.22);
        border-radius: 8px;
        padding: 0.4rem 0.85rem;
        margin-bottom: 0.65rem;
        font-size: 0.78rem;
        color: #64748B;
    }
    .shortcut-bar kbd {
        background: rgba(100,116,139,0.14);
        color: inherit;
        border: 1px solid rgba(100,116,139,0.3);
        border-radius: 4px;
        padding: 1px 6px;
        font-size: 0.72rem;
        font-family: monospace;
        font-weight: 700;
    }

    .stButton > button {
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
    }

    /* Audio review emphasis: the isolated clip is the primary decision player. */
    div[data-testid="stAudio"] { width: 100% !important; }
    .review-primary {
        border-left: 4px solid #2563EB;
        background: rgba(37,99,235,0.10);
        border-radius: 7px;
        padding: 0.45rem 0.75rem 0.6rem;
        margin-bottom: 0.45rem;
    }
    .review-secondary {
        border-left: 3px solid rgba(100,116,139,0.4);
        background: rgba(100,116,139,0.05);
        border-radius: 7px;
        padding: 0.35rem 0.65rem 0.5rem;
        margin-bottom: 0.45rem;
        opacity: 0.82;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Heavy Asset Helpers (prevents rerun lag)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_load_corpus(video_id: str, csv_mtime: float):
    return load_corpus(video_id)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_read_wav_bytes(wav_str: str, mtime: float) -> bytes | None:
    p = Path(wav_str)
    if not p.exists():
        return None
    try:
        return p.read_bytes()
    except OSError:
        return None


@st.cache_data(show_spinner=False)
def _cached_report_summary(video_id: str, csv_mtime: float) -> dict:
    df = load_corpus(video_id)
    return compute_report_summary(df, video_id)


# ---------------------------------------------------------------------------
# Utility: Keyboard shortcuts listener injection
# ---------------------------------------------------------------------------
def inject_keyboard_shortcuts() -> None:
    """Inject document-level keyboard shortcuts into parent window."""
    js = """
    <script>
    (function() {
        const parentDoc = window.parent.document;
        if (window.parent.__corpusShortcutsInstalled) {
            return;
        }
        window.parent.__corpusShortcutsInstalled = true;

        parentDoc.addEventListener('keydown', function(e) {
            // Alt + 1: Choose Whisper (A)
            if (e.altKey && (e.key === '1' || e.code === 'Digit1')) {
                e.preventDefault();
                const btn = Array.from(parentDoc.querySelectorAll('button')).find(
                    b => b.innerText && b.innerText.includes('Use Whisper (A)')
                );
                if (btn) btn.click();
            }
            // Alt + 2: Choose Cohere (B)
            else if (e.altKey && (e.key === '2' || e.code === 'Digit2')) {
                e.preventDefault();
                const btn = Array.from(parentDoc.querySelectorAll('button')).find(
                    b => b.innerText && b.innerText.includes('Use Cohere (B)')
                );
                if (btn) btn.click();
            }
            // Ctrl + Enter or Cmd + Enter: Save & Mark Accepted
            else if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                const btn = Array.from(parentDoc.querySelectorAll('button')).find(
                    b => b.innerText && b.innerText.includes('Save & Mark Accepted')
                );
                if (btn) btn.click();
            }
        });
    })();
    </script>
    """
    components.html(js, height=0, width=0)


# ---------------------------------------------------------------------------
# Utility: word-level diff
# ---------------------------------------------------------------------------
def word_diff_html(text_a: str, text_b: str) -> tuple[str, str]:
    """Return two HTML strings with differing words highlighted."""
    wa, wb = text_a.split(), text_b.split()
    matcher = difflib.SequenceMatcher(None, wa, wb)
    ha, hb = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        sa, sb = " ".join(wa[i1:i2]), " ".join(wb[j1:j2])
        if tag == "equal":
            ha.append(sa)
            hb.append(sb)
        elif tag == "replace":
            ha.append(f"<span class='diff-del'>{sa}</span>")
            hb.append(f"<span class='diff-ins'>{sb}</span>")
        elif tag == "delete":
            ha.append(f"<span class='diff-del'>{sa}</span>")
        elif tag == "insert":
            hb.append(f"<span class='diff-ins'>{sb}</span>")
    empty = "<i style='opacity:0.45'>(empty)</i>"
    return " ".join(ha) or empty, " ".join(hb) or empty


# ---------------------------------------------------------------------------
# Utility: DSP Context Waveform with Visual Cut-Point Markers (Decimated & Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=128)
def _render_waveform_png(
    video_id: str,
    start_sec: float,
    end_sec: float,
    segment_wav_str: str | None = None,
    pad_sec: float = 2.0,
    processed_dir: str = "data/processed",
    asset_mtime: float = 0.0,
) -> bytes | None:
    master_wav = Path(processed_dir) / f"{video_id}.wav"
    has_master = master_wav.exists()

    if has_master:
        try:
            info = sf.info(str(master_wav))
            total_dur = info.frames / info.samplerate
            ctx_start = max(0.0, float(start_sec) - pad_sec)
            ctx_end = min(total_dur, float(end_sec) + pad_sec)

            start_frame = int(round(ctx_start * info.samplerate))
            end_frame = int(round(ctx_end * info.samplerate))

            data, _ = sf.read(
                str(master_wav),
                start=start_frame,
                stop=end_frame,
                dtype="float32",
                always_2d=False,
            )
            if data.ndim > 1:
                data = data.mean(axis=1)

            t = np.linspace(ctx_start, ctx_end, num=len(data))
        except Exception:
            has_master = False

    if not has_master:
        seg_path = Path(segment_wav_str) if segment_wav_str else None
        if seg_path and seg_path.exists():
            data, _ = sf.read(str(seg_path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            ctx_start, ctx_end = float(start_sec), float(end_sec)
            t = np.linspace(ctx_start, ctx_end, num=len(data))
        else:
            return None

    # Downsample to ~3,000 points so Matplotlib draws in <20ms instead of 250k points
    if len(data) > 3000:
        step = max(1, len(data) // 3000)
        data = data[::step]
        t = t[::step]

    fig, ax = plt.subplots(figsize=(8.5, 1.45))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    ax.plot(t, data, color="#3B82F6", linewidth=0.55, alpha=0.85)

    in_bounds = (t >= start_sec) & (t <= end_sec)
    ax.fill_between(t, data, where=in_bounds, color="#6366F1", alpha=0.38, label="Active Segment")
    ax.fill_between(t, data, where=~in_bounds, color="#94A3B8", alpha=0.14, label="Context (±2s)")

    ax.axvline(start_sec, color="#DC2626", linestyle="--", linewidth=1.25, alpha=0.95)
    ax.axvline(end_sec, color="#DC2626", linestyle="--", linewidth=1.25, alpha=0.95)

    ax.axhline(0, color="#94A3B8", linewidth=0.45, zorder=0)
    ax.set_xlim(ctx_start, max(ctx_end, ctx_start + 0.1))
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Timeline (seconds)", fontsize=7.5, color="#6B7280")
    ax.set_ylabel("Amp", fontsize=7.5, color="#6B7280")
    ax.tick_params(labelsize=6.8, colors="#9CA3AF")

    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, transparent=True)
    plt.close(fig)
    return buf.getvalue()


def plot_clip_waveform(
    video_id: str,
    start_sec: float,
    end_sec: float,
    segment_wav_path: Path | None = None,
    pad_sec: float = 2.0,
    processed_dir: str | Path = "data/processed",
) -> None:
    """
    Plot the full ±2.0s boundary context window directly from the 16 kHz master WAV.
    Decimated and cached per segment bounds so UI interactions stay instantaneous.
    """
    master_wav = Path(processed_dir) / f"{video_id}.wav"
    asset_mtime = (
        master_wav.stat().st_mtime
        if master_wav.exists()
        else (segment_wav_path.stat().st_mtime if segment_wav_path and segment_wav_path.exists() else 0.0)
    )
    png_bytes = _render_waveform_png(
        video_id=video_id,
        start_sec=round(float(start_sec), 3),
        end_sec=round(float(end_sec), 3),
        segment_wav_str=str(segment_wav_path) if segment_wav_path else None,
        pad_sec=pad_sec,
        processed_dir=str(processed_dir),
        asset_mtime=asset_mtime,
    )
    if png_bytes:
        st.image(png_bytes, use_container_width=True)
    else:
        st.caption("Waveform audio file not found.")


draw_waveform = plot_clip_waveform


# ---------------------------------------------------------------------------
# Utility: status pill HTML
# ---------------------------------------------------------------------------
def pill(status: str) -> str:
    css = {
        "accepted": "pill-accepted",
        "manual_review": "pill-review",
        "difficult": "pill-difficult",
    }.get(status, "pill-review")
    label = status.replace("_", " ")
    return f"<span class='status-pill {css}'>{label}</span>"


def init_widget_state(key: str, value) -> None:
    """Seed a widget key once; later reruns preserve the user's last value."""
    if key not in st.session_state:
        st.session_state[key] = value


def render_audio_pair(
    *,
    video_id: str,
    segment_id: str,
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    primary_label: str = "Isolated clip",
    player_scope: str = "review",
) -> tuple[float, float]:
    """Render primary (isolated) and secondary (context) players with unique widget keys."""
    wav_mtime = wav_path.stat().st_mtime if wav_path.exists() else 0.0
    primary_bytes = _cached_read_wav_bytes(str(wav_path), wav_mtime)

    context_bytes, ctx_start, ctx_end = get_context_audio_bytes(
        video_id, round(float(start_sec), 3), round(float(end_sec), 3), pad_sec=2.0
    )

    primary_col, context_col = st.columns([3, 2])
    with primary_col:
        st.markdown(
            f"""
            <div class="review-primary">
                🎯 <b>PRIMARY — {primary_label}</b><br>
                <small>Use this player to make the review decision ({start_sec:.2f}s → {end_sec:.2f}s).</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if primary_bytes is None:
            st.warning("Segment WAV not found on disk.")
        else:
            with st.container(
                key=audio_widget_key(
                    f"{player_scope}_primary",
                    segment_id,
                    primary_bytes,
                    f"{start_sec:.3f}-{end_sec:.3f}",
                )
            ):
                st.audio(primary_bytes, format="audio/wav")

    with context_col:
        st.markdown(
            """
            <div class="review-secondary">
                🎧 <b>Secondary — context</b><br>
                <small>Only for checking the cut boundaries (±2.0s padding).</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not context_bytes:
            st.caption("Master WAV not found — context unavailable.")
        else:
            with st.container(
                key=audio_widget_key(
                    f"{player_scope}_context",
                    segment_id,
                    context_bytes,
                    f"{ctx_start:.3f}-{ctx_end:.3f}",
                )
            ):
                st.audio(context_bytes, format="audio/wav")

    return ctx_start, ctx_end


def stream_download_pipeline(cmd: list[str]) -> tuple[int, str]:
    """Run Steps 1–4 unbuffered and stream yt-dlp/stage progress into the sidebar."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    tail: deque[str] = deque(maxlen=80)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        env=env,
    )
    assert proc.stdout is not None

    bar = st.progress(0.0)
    status = st.empty()
    status.caption("0% — Starting Steps 1–4…")

    def handle_line(raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        tail.append(line)
        parsed = parse_pipeline_progress(line)
        if parsed is not None:
            pct, message = parsed
            bar.progress(max(0.0, min(1.0, pct / 100.0)))
            status.caption(f"{pct:.0f}% — {message}")

    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buf = ""
    while True:
        chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
        if not chunk:
            buf += decoder.decode(b"", final=True)
            break
        buf += decoder.decode(chunk, final=False)
        parts = re.split(r"[\r\n]+", buf)
        buf = parts.pop()
        for part in parts:
            handle_line(part)
    if buf.strip():
        handle_line(buf)

    return_code = proc.wait()
    if return_code == 0:
        bar.progress(1.0)
        status.caption("100% — Steps 1–4 complete")
    return return_code, "\n".join(tail)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _stream_pipeline(cmd: list[str], bar_slot, text_slot) -> tuple[int, str]:
    """Run a Steps 5-6 command and stream its progress into the sidebar."""
    models = {"whisper": "Whisper large-v3", "cohere": "Cohere Arabic INT8"}
    tail: list[str] = []

    bar = bar_slot.progress(0.0)
    text_slot.markdown("**Starting ASR…**")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None

    for raw in proc.stdout:
        line = raw.rstrip()
        tail.append(line)
        if len(tail) > 100:
            tail.pop(0)

        match = re.search(r"\[INFO\]\s+Whisper\s+(\S+)(?=\s+ready)", line, re.IGNORECASE)
        if match:
            models["whisper"] = f"Whisper {match.group(1)}"

        match = re.search(r"\[INFO\]\s+Cohere\s+(\S+)(?=\s+ready)", line, re.IGNORECASE)
        if match:
            models["cohere"] = f"Cohere {match.group(1)}"

        match = re.search(
            r"\[\s*(whisper|cohere|mms)\s+(\d+)/(\d+)\]", line, re.IGNORECASE
        )
        if match:
            engine = match.group(1).lower()
            engine = "cohere" if engine == "mms" else engine
            index, total = int(match.group(2)), int(match.group(3))
            offset = 0 if engine == "whisper" else total
            overall = (offset + index) / max(1, 2 * total)
            if index == 1:
                position = "first segment"
            elif index == total:
                position = "last segment"
            else:
                position = f"segment {index} of {total}"
            text_slot.markdown(
                f"**{models[engine]}**  \n"
                f"{position} ({index}/{total} in this pass) · **{overall:.0%}** overall"
            )
            bar.progress(min(1.0, overall))
            continue

        if "SNR computed" in line:
            text_slot.markdown("**SNR complete** · starting Whisper…")
        elif "pass finished" in line and "whisper" in line.lower():
            text_slot.markdown("**Whisper finished** · unloading GPU…")
        elif "pass finished" in line and "cohere" in line.lower():
            text_slot.markdown("**Cohere finished** · applying agreement rule…")

    return_code = proc.wait()
    if return_code == 0:
        bar.progress(1.0)
        text_slot.markdown("**ASR complete** · corpus ready")
    return return_code, "\n".join(tail[-25:])


def render_sidebar() -> tuple[str | None, str]:
    with st.sidebar:
        st.markdown("## 🎙️ Corpus Studio")
        st.caption("Arabic Speech Recognition & Labelled Corpus")
        st.divider()

        st.markdown("**Annotator**")
        reviewer = st.text_input("Annotator Name", placeholder="Annotator Name", label_visibility="collapsed")

        st.markdown("**Active Dataset**")
        videos = get_available_videos("results")
        if not videos:
            st.warning("No datasets found. Run a video below to create one.")
            selected = None
        else:
            selected = st.selectbox("Dataset", videos, label_visibility="collapsed")
            source_url = load_video_source_url(selected)
            if source_url:
                st.caption(f"[🔗 Source link]({source_url})")

        st.divider()
        st.markdown("**Run New Video**")
        url = st.text_input("Video URL", placeholder="https://www.youtube.com/watch?v=...")
        vid_id = st.text_input("Dataset ID", placeholder="e.g. video_1")
        limit = st.number_input("Max segments (0 = full video)", min_value=0, value=15, step=5)

        if st.button("⬇️ Download & Process", type="primary", use_container_width=True):
            if not url.strip() or not vid_id.strip():
                st.error("Please fill in both the URL and Dataset ID.")
            else:
                cmd1 = [
                    sys.executable, "-u", "run_audio_pipeline.py",
                    "--url", url.strip(), "--id", vid_id.strip(),
                ]
                rc1, out1 = stream_download_pipeline(cmd1)
                if rc1 != 0:
                    st.error(f"Pipeline error (Steps 1–4, exit {rc1}):\n{out1[-1500:]}")
                else:
                    cmd = [sys.executable, "run_snr_asr_pipeline.py", "--video-id", vid_id.strip()]
                    if limit > 0:
                        cmd += ["--limit", str(int(limit))]
                    live_bar = st.empty()
                    live_text = st.empty()
                    return_code, asr_tail = _stream_pipeline(cmd, live_bar, live_text)
                    if return_code != 0:
                        st.error(f"ASR error:\n{asr_tail[:800]}")
                    else:
                        st.success(f"Dataset '{vid_id}' is ready!")
                        st.rerun()

        st.divider()
        st.caption("Human Review & Export")

    return selected, reviewer


# ---------------------------------------------------------------------------
# KPI row (native st.metric — clean in both light and dark themes)
# ---------------------------------------------------------------------------
def render_kpi(df) -> None:
    total = len(df)
    accepted = int((df["status"] == "accepted").sum())
    needs_review = int(df["status"].isin(["manual_review", "difficult"]).sum())
    human = int(is_human_modified_series(df).sum())
    pct = round(100 * accepted / max(total, 1))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Segments", total, "corpus clips")
    c2.metric("Accepted", accepted, f"{pct}% of total")
    c3.metric("Needs Review", needs_review, "manual + difficult")
    c4.metric("Human Overrides", human, "saved edits")


# ---------------------------------------------------------------------------
# TAB 1 — Step 8A: Transcript & Label Review
# ---------------------------------------------------------------------------
def tab_review(df, video_id: str, reviewer: str) -> None:
    inject_keyboard_shortcuts()

    # ── Queue filter ──────────────────────────────────────────────────────
    st.subheader("Segment Queue", divider="gray")
    fc1, fc2 = st.columns([1, 2])

    with fc1:
        queue = st.selectbox(
            "Filter by status",
            ["Needs Review", "All Segments", "Accepted Only", "Human Modified Only"],
        )

    idx_map = {
        "Needs Review": df.index[df["status"].isin(["manual_review", "difficult"])].tolist(),
        "Accepted Only": df.index[df["status"] == "accepted"].tolist(),
        "Human Modified Only": df.index[is_human_modified_series(df)].tolist(),
        "All Segments": df.index.tolist(),
    }
    candidates = idx_map[queue]

    if not candidates:
        st.success("All segments in this queue have been verified!")
        return

    if "active_segment_idx" not in st.session_state or st.session_state["active_segment_idx"] not in candidates:
        st.session_state["active_segment_idx"] = candidates[0]

    current_pos = candidates.index(st.session_state["active_segment_idx"])

    with fc2:
        chosen = st.selectbox(
            "Select segment",
            candidates,
            index=current_pos,
            format_func=lambda i: (
                f"{df.at[i, 'segment_id']}  ·  "
                f"{df.at[i, 'start']}s → {df.at[i, 'end']}s  ·  "
                f"SNR {df.at[i, 'snr']} dB  ·  {df.at[i, 'status'].upper()}"
            ),
        )
        st.session_state["active_segment_idx"] = chosen

    row = df.loc[chosen]
    wav = Path(row["audio_file"])
    s_start, s_end = float(row["start"]), float(row["end"])
    s_dur = round(max(0.0, s_end - s_start), 3)

    # ── Audio inspection & context waveform ───────────────────────────────
    st.subheader("Audio Inspection & Cut Points", divider="gray")

    st.markdown(
        f"""
        <div class="chip-row">
            <span class="chip"><b>ID</b> {row['segment_id']}</span>
            <span class="chip"><b>Start</b> {row['start']} s</span>
            <span class="chip"><b>End</b> {row['end']} s</span>
            <span class="chip"><b>Duration</b> {s_dur} s</span>
            <span class="chip"><b>SNR</b> {row['snr']} dB ({row['quality']})</span>
            {pill(row['status'])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    plot_clip_waveform(
        video_id=video_id,
        start_sec=s_start,
        end_sec=s_end,
        segment_wav_path=wav,
        pad_sec=2.0,
    )

    render_audio_pair(
        video_id=video_id,
        segment_id=str(row["segment_id"]),
        wav_path=wav,
        start_sec=s_start,
        end_sec=s_end,
        player_scope="review",
    )

    # ── ASR comparison ────────────────────────────────────────────────────
    st.subheader("ASR Transcript Comparison", divider="gray")
    html_a, html_b = word_diff_html(row["model_A_transcript"], row["model_B_transcript"])

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<span class='badge-a'>A — Whisper large-v3</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='arabic-card'>{html_a}</div>", unsafe_allow_html=True)
        if st.button("Use Whisper (A)", key=f"ua_{chosen}", use_container_width=True):
            st.session_state[state_key(video_id, str(row["segment_id"]), "final")] = row["model_A_transcript"]
            st.rerun()

    with col_b:
        st.markdown("<span class='badge-b'>B — Cohere Arabic INT8</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='arabic-card'>{html_b}</div>", unsafe_allow_html=True)
        if st.button("Use Cohere (B)", key=f"ub_{chosen}", use_container_width=True):
            st.session_state[state_key(video_id, str(row["segment_id"]), "final")] = row["model_B_transcript"]
            st.rerun()

    # Decision summary chips
    auto_st = row.get("automatic_status", row["status"])
    rev_st = row.get("review_status", row["status"])
    st.markdown(
        f"""
        <div class="chip-row" style="margin-top:0.3rem">
            <span class="chip"><b>Status</b> {row['status']}</span>
            <span class="chip"><b>Review status</b> {rev_st}</span>
            <span class="chip"><b>Automatic status</b> {auto_st}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Human override form with keyboard shortcuts & auto-advance ─────────
    st.subheader("Human Verification & Override", divider="gray")
    with st.container(border=True):
        st.markdown(
            """
            <div class="shortcut-bar">
                <span>⌨️ <b>Shortcuts:</b></span>
                <span><kbd>Alt</kbd> + <kbd>1</kbd> Use Whisper (A)</span>
                <span><kbd>Alt</kbd> + <kbd>2</kbd> Use Cohere (B)</span>
                <span><kbd>Ctrl</kbd> + <kbd>Enter</kbd> Save &amp; Advance</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        seg_id = str(row["segment_id"])
        final_key = state_key(video_id, seg_id, "final")
        region_key = state_key(video_id, seg_id, "region")
        quality_key = state_key(video_id, seg_id, "quality")
        notes_key = state_key(video_id, seg_id, "notes")

        init_widget_state(
            final_key,
            row["final_transcript"] if row["final_transcript"] else row["model_A_transcript"],
        )
        init_widget_state(
            region_key,
            row["label"] if row["label"] in ["speech", "mixed", "music"] else "speech",
        )
        init_widget_state(
            quality_key,
            row["quality"] if row["quality"] in ["clean", "noisy"] else "clean",
        )
        init_widget_state(notes_key, get_latest_review_note(row))

        edited = st.text_area(
            "Final Verified Arabic Transcript",
            key=final_key,
            height=115,
            help="Edit the transcript text. Use Alt+1 or Alt+2 to copy from ASR, and Ctrl+Enter to save.",
        )

        m1, m2, m3 = st.columns(3)
        reg_opts = ["speech", "mixed", "music"]
        new_reg = m1.selectbox("Region Label", reg_opts, key=region_key)

        q_opts = ["clean", "noisy"]
        new_q = m2.selectbox("SNR Quality", q_opts, key=quality_key)

        notes = m3.text_input("Annotator Notes", key=notes_key, placeholder="Optional notes…")

        if st.button("💾 Save & Mark Accepted", type="primary", use_container_width=True, key=f"sv_{chosen}"):
            upd = update_segment_row(
                df=df,
                row_idx=chosen,
                new_transcript=edited.strip(),
                new_label=new_reg,
                new_quality=new_q,
                review_notes=notes.strip(),
                reviewer=reviewer,
                video_id=video_id,
            )
            save_corpus(upd, video_id)
            st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)

            rem_candidates = [c for c in candidates if c != chosen]
            if rem_candidates:
                next_target = rem_candidates[min(current_pos, len(rem_candidates) - 1)]
                st.session_state["active_segment_idx"] = next_target

            st.success(f"Saved override for {row['segment_id']}!")
            st.rerun()


# ---------------------------------------------------------------------------
# TAB 2 — Steps 3 & 8B: Spectrogram Regions & Cut Editor
# ---------------------------------------------------------------------------
def tab_cuts(df, video_id: str, reviewer: str) -> None:
    st.subheader("1. Log-Mel Spectrogram & Region Overview (Step 3)", divider="gray")
    spec = Path("data/processed") / f"{video_id}_spectrogram.png"
    if spec.exists():
        with st.expander("View Log-Mel Spectrogram Image", expanded=False):
            st.image(
                str(spec),
                caption="Log-Mel Spectrogram (0–4096+ Hz) with overlaid acoustic region classification (Speech, Mixed, Music, Silence)",
                use_container_width=True,
            )
    else:
        st.info("No spectrogram image found for this dataset.")

    regions = load_regions(video_id)
    if regions:
        r_counts = {}
        for r in regions:
            lbl = r.get("label", "unknown")
            r_counts[lbl] = r_counts.get(lbl, 0) + 1

        st.markdown(
            f"""
            <div class="chip-row" style="margin-bottom: 0.8rem;">
                <span class="chip"><b>Total Regions</b> {len(regions)}</span>
                <span class="chip" style="color:#16A34A;"><b>🟢 Speech</b> {r_counts.get('speech', 0)}</span>
                <span class="chip" style="color:#D97706;"><b>🟠 Mixed</b> {r_counts.get('mixed', 0)}</span>
                <span class="chip" style="color:#2563EB;"><b>🔵 Music</b> {r_counts.get('music', 0)}</span>
                <span class="chip" style="color:#64748B;"><b>⚪ Silence</b> {r_counts.get('silence', 0)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(" Adjust Region Borders by Hand ", expanded=False):
            reg_sel_key = state_key(video_id, "regions", "selector")
            init_widget_state(reg_sel_key, 0)
            reg_i = st.selectbox(
                "Select Timeline Region to Edit",
                range(len(regions)),
                format_func=lambda i: (
                    f"Region #{i+1}:  {regions[i].get('start', 0):.2f}s → {regions[i].get('end', 0):.2f}s "
                    f"({regions[i].get('end', 0) - regions[i].get('start', 0):.2f}s)  "
                    f"[{regions[i].get('label', '?').upper()}]  "
                    f"(Confidence: {regions[i].get('confidence', 'N/A')})"
                ),
                key=reg_sel_key,
            )
            cur_reg_item = regions[reg_i]
            region_tag = f"region_{reg_i}"
            r_s_key = state_key(video_id, region_tag, "start")
            r_e_key = state_key(video_id, region_tag, "end")
            r_lbl_key = state_key(video_id, region_tag, "label")
            r_base_key = state_key(video_id, region_tag, "saved")
            r_lbls = ["speech", "mixed", "music", "silence"]
            saved_bounds = (
                round(float(cur_reg_item.get("start", 0.0)), 3),
                round(float(cur_reg_item.get("end", 1.0)), 3),
                cur_reg_item.get("label", "speech"),
            )
            if st.session_state.get(r_base_key) != saved_bounds or r_s_key not in st.session_state or r_e_key not in st.session_state or r_lbl_key not in st.session_state:
                st.session_state[r_s_key] = saved_bounds[0]
                st.session_state[r_e_key] = saved_bounds[1]
                st.session_state[r_lbl_key] = (
                    saved_bounds[2] if saved_bounds[2] in r_lbls else "speech"
                )
                st.session_state[r_base_key] = saved_bounds

            rc1, rc2, rc3 = st.columns(3)
            r_s = rc1.number_input(
                "Region Start (s)",
                value=float(st.session_state[r_s_key]),
                step=0.05,
                format="%.2f",
                key=r_s_key,
            )
            r_e = rc2.number_input(
                "Region End (s)",
                value=float(st.session_state[r_e_key]),
                step=0.05,
                format="%.2f",
                key=r_e_key,
            )
            r_lbl = rc3.selectbox("Region Class", r_lbls, key=r_lbl_key)

            st.caption(f"⏱️ Calculated Region Duration: **{max(0.0, r_e - r_s):.2f} seconds**")

            if st.button("💾 Save Region & Redraw Spectrogram", type="primary", use_container_width=True):
                if r_e <= r_s + 0.1:
                    st.error("Region End must be at least 0.1s greater than Region Start.")
                else:
                    regions[reg_i]["start"] = round(r_s, 3)
                    regions[reg_i]["end"] = round(r_e, 3)
                    regions[reg_i]["label"] = r_lbl
                    if reg_i + 1 < len(regions):
                        regions[reg_i + 1]["start"] = round(r_e, 3)
                    save_regions_and_redraw(video_id, regions, reviewer)
                    st.session_state[r_base_key] = (round(r_s, 3), round(r_e, 3), r_lbl)
                    st.success("Region boundary saved and spectrogram redrawn!")
                    st.rerun()

    st.divider()

    # ── Section 2: Segment Cut Editor & Boundary Inspection ──
    st.subheader("2. Speech Segment Cut Editor", divider="gray")

    cut_sel_key = state_key(video_id, "cuts", "target")
    default_cut_idx = st.session_state.get("active_segment_idx")
    if default_cut_idx not in df.index:
        default_cut_idx = df.index[0]
    if cut_sel_key not in st.session_state or st.session_state[cut_sel_key] not in df.index:
        st.session_state[cut_sel_key] = default_cut_idx

    edit_i = st.selectbox(
        "Target Speech Segment",
        df.index.tolist(),
        index=df.index.get_loc(st.session_state[cut_sel_key]),
        format_func=lambda i: (
            f"{df.at[i, 'segment_id']}  ·  "
            f"{df.at[i, 'start']}s → {df.at[i, 'end']}s  ·  "
            f"Duration: {round(float(df.at[i, 'end']) - float(df.at[i, 'start']), 3)}s  ·  "
            f"Class: {df.at[i, 'label']}  ·  "
            f"Status: {df.at[i, 'status'].upper()}"
        ),
        key=cut_sel_key,
    )
    st.session_state["active_segment_idx"] = edit_i
    tr = df.loc[edit_i]
    cs, ce = float(tr["start"]), float(tr["end"])
    c_dur = round(ce - cs, 3)
    seg_wav = Path(tr["audio_file"])

    seg_tag = str(tr["segment_id"])
    ns_key = state_key(video_id, seg_tag, "new_start")
    ne_key = state_key(video_id, seg_tag, "new_end")
    saved_bounds_key = state_key(video_id, seg_tag, "saved_bounds")
    split_key = state_key(video_id, seg_tag, "split_at")
    saved_bounds = (round(cs, 3), round(ce, 3))
    if st.session_state.get(saved_bounds_key) != saved_bounds or ns_key not in st.session_state or ne_key not in st.session_state:
        st.session_state[ns_key] = saved_bounds[0]
        st.session_state[ne_key] = saved_bounds[1]
        st.session_state[split_key] = round((cs + ce) / 2.0, 3)
        st.session_state[saved_bounds_key] = saved_bounds
    init_widget_state(split_key, round((cs + ce) / 2.0, 3))

    with st.container(border=True):
        st.markdown(f"**🔍 Inspection for `{tr['segment_id']}`**")
        st.markdown(
            f"""
            <div class="chip-row">
                <span class="chip"><b>Segment ID</b> {tr['segment_id']}</span>
                <span class="chip"><b>Start</b> {cs:.3f} s</span>
                <span class="chip"><b>End</b> {ce:.3f} s</span>
                <span class="chip"><b>Duration</b> {c_dur:.3f} s</span>
                <span class="chip"><b>Class</b> {tr['label']}</span>
                <span class="chip"><b>Quality</b> {tr['quality']} ({tr['snr']} dB)</span>
                {pill(tr['status'])}
            </div>
            """,
            unsafe_allow_html=True,
        )

        plot_clip_waveform(
            video_id=video_id,
            start_sec=cs,
            end_sec=ce,
            segment_wav_path=seg_wav,
            pad_sec=2.0,
        )

        render_audio_pair(
            video_id=video_id,
            segment_id=str(tr["segment_id"]),
            wav_path=seg_wav,
            start_sec=cs,
            end_sec=ce,
            primary_label="Isolated segment audio",
            player_scope="cuts",
        )

    st.markdown("#### ⚙️ Cut Modification Tools")
    st.caption(
        "Bounds are remembered per segment. Use the nudge buttons for fine "
        "adjustments and the preview player before applying a cut."
    )
    ec1, ec2, ec3 = st.columns(3)

    # Card 1: Move Cut Boundaries
    with ec1:
        with st.container(border=True):
            st.markdown("##### ↔️ Move Boundaries")
            ns = st.number_input(
                "New Start (s)",
                min_value=0.0,
                value=float(st.session_state[ns_key]),
                step=0.05,
                format="%.3f",
                key=ns_key,
            )
            ne = st.number_input(
                "New End (s)",
                min_value=0.01,
                value=float(st.session_state[ne_key]),
                step=0.05,
                format="%.3f",
                key=ne_key,
            )
            new_dur = round(ne - ns, 3)

            def _nudge_bound(target_key: str, delta: float, floor: float) -> None:
                cur = float(st.session_state.get(target_key, floor))
                st.session_state[target_key] = round(max(floor, cur + delta), 3)

            def _reset_bounds() -> None:
                st.session_state[ns_key] = round(cs, 3)
                st.session_state[ne_key] = round(ce, 3)

            n1, n2, n3, n4, n5 = st.columns(5)
            n1.button(
                "−.1S",
                key=f"minus_start_{seg_tag}",
                help="Move start 0.1s earlier",
                on_click=_nudge_bound,
                args=(ns_key, -0.1, 0.0),
            )
            n2.button(
                "+.1S",
                key=f"plus_start_{seg_tag}",
                help="Move start 0.1s later",
                on_click=_nudge_bound,
                args=(ns_key, 0.1, 0.0),
            )
            n3.button(
                "−.1E",
                key=f"minus_end_{seg_tag}",
                help="Move end 0.1s earlier",
                on_click=_nudge_bound,
                args=(ne_key, -0.1, 0.01),
            )
            n4.button(
                "+.1E",
                key=f"plus_end_{seg_tag}",
                help="Move end 0.1s later",
                on_click=_nudge_bound,
                args=(ne_key, 0.1, 0.01),
            )
            n5.button(
                "Reset",
                key=f"reset_bounds_{seg_tag}",
                help="Back to saved bounds",
                on_click=_reset_bounds,
            )

            if 5.0 <= new_dur <= 15.0:
                st.success(f"⏱️ Duration: **{new_dur:.3f} s** (Standard 5–15s)")
            elif new_dur < 5.0:
                st.warning(f"⏱️ Duration: **{new_dur:.3f} s** (Short clip < 5s)")
            else:
                st.warning(f"⏱️ Duration: **{new_dur:.3f} s** (Long clip > 15s)")

            if ne > ns + 0.2:
                preview = get_segment_audio_bytes(video_id, round(ns, 3), round(ne, 3))
                if preview:
                    st.caption("Preview proposed bounds:")
                    with st.container(key=audio_widget_key("preview", seg_tag, preview, f"{ns:.3f}-{ne:.3f}")):
                        st.audio(preview, format="audio/wav")

            if st.button("Apply New Bounds", type="primary", use_container_width=True, key="apply_b"):
                if ne <= ns + 0.2:
                    st.error("End must be at least 0.2s after Start.")
                else:
                    upd = adjust_segment_bounds(df, edit_i, ns, ne, reviewer, video_id)
                    save_corpus(upd, video_id)
                    st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                    st.session_state[saved_bounds_key] = (round(ns, 3), round(ne, 3))
                    st.success(f"Updated bounds for `{tr['segment_id']}`!")
                    st.rerun()

    # Card 2: Split Segment at Pause
    with ec2:
        with st.container(border=True):
            st.markdown("##### ✂️ Split at Pause")
            min_sp = round(cs + 0.3, 3)
            max_sp = round(ce - 0.3, 3)
            if min_sp >= max_sp:
                st.info("Segment is too short (< 0.6s) to split.")
            else:
                split_default = min(max(st.session_state[split_key], min_sp), max_sp)
                split_t = st.number_input(
                    "Split Timestamp (s)",
                    min_value=float(min_sp),
                    max_value=float(max_sp),
                    value=float(split_default),
                    step=0.05,
                    format="%.3f",
                    key=split_key,
                )
                dur_a = round(split_t - cs, 2)
                dur_b = round(ce - split_t, 2)
                st.caption(f"Part A: `{cs:.2f}s → {split_t:.2f}s` (**{dur_a}s**)")
                st.caption(f"Part B: `{split_t:.2f}s → {ce:.2f}s` (**{dur_b}s**)")

                if st.button("Split into Two Clips", type="primary", use_container_width=True, key="do_split"):
                    try:
                        upd = split_segment(df, edit_i, split_t, reviewer, video_id)
                        save_corpus(upd, video_id)
                        st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                        st.success(f"Split `{tr['segment_id']}` into two segments!")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

    # Card 3: Merge with Next or Delete
    with ec3:
        with st.container(border=True):
            st.markdown("##### 🔗 Merge with Next")
            has_next = (edit_i < len(df) - 1)
            if has_next:
                nxt_row = df.loc[edit_i + 1]
                nxt_s, nxt_e = float(nxt_row["start"]), float(nxt_row["end"])
                comb_dur = round(nxt_e - cs, 2)
                st.caption(f"Next: `{nxt_row['segment_id']}` (`{nxt_s:.2f}s → {nxt_e:.2f}s`)")
                st.caption(f"Merged Duration: **{comb_dur:.2f} s**")

                if st.button("Merge with Next ↓", type="primary", use_container_width=True, key="do_merge"):
                    try:
                        upd = merge_with_next(df, edit_i, reviewer, video_id)
                        save_corpus(upd, video_id)
                        st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                        st.success("Segments merged successfully!")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            else:
                st.info("This is the last segment in the video. Cannot merge.")

            st.divider()
            st.markdown("##### 🗑️ Delete Segment")
            if st.button("🗑️ Delete This Segment", use_container_width=True, key="do_del"):
                upd = delete_segment(df, edit_i, reviewer, video_id)
                save_corpus(upd, video_id)
                st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                st.warning(f"Deleted segment `{tr['segment_id']}`.")
                st.rerun()

    # ── Add Missed Speech Segment ──
    st.markdown("#### ➕ Add Missed Speech Segment")
    st.caption("Prefilled just after the selected segment; adjust as needed.")
    add_start_key = state_key(video_id, "new_segment", "start")
    add_end_key = state_key(video_id, "new_segment", "end")
    add_base_key = state_key(video_id, "new_segment", "after")
    add_label_key = state_key(video_id, "new_segment", "label")
    add_text_key = state_key(video_id, "new_segment", "text")
    add_default = (round(ce, 2), round(ce + 5.0, 2))
    if st.session_state.get(add_base_key) != add_default or add_start_key not in st.session_state or add_end_key not in st.session_state:
        st.session_state[add_start_key] = add_default[0]
        st.session_state[add_end_key] = add_default[1]
        st.session_state[add_base_key] = add_default
    init_widget_state(add_label_key, "speech")
    init_widget_state(add_text_key, "")
    with st.container(border=True):
        ac1, ac2, ac3, ac4 = st.columns([1, 1, 1, 2])
        a_s = ac1.number_input(
            "Start Time (s)",
            min_value=0.0,
            value=float(st.session_state[add_start_key]),
            step=0.25,
            format="%.2f",
            key=add_start_key,
        )
        a_e = ac2.number_input(
            "End Time (s)",
            min_value=0.2,
            value=float(st.session_state[add_end_key]),
            step=0.25,
            format="%.2f",
            key=add_end_key,
        )
        a_lbl = ac3.selectbox("Region Class", ["speech", "mixed"], key=add_label_key)
        a_txt = ac4.text_input(
            "Transcript (Optional)", key=add_text_key, placeholder="اكتب النص العربي هنا إن وجد..."
        )

        calc_dur = round(a_e - a_s, 2)
        st.caption(f"⏱️ New Segment Duration: **{max(0.0, calc_dur):.2f} s**")

        if st.button("➕ Insert New Segment into Corpus", type="primary", use_container_width=True, key="add_seg"):
            if a_e <= a_s + 0.3:
                st.error("End time must be at least 0.3s after Start time.")
            else:
                upd = add_custom_segment(df, a_s, a_e, a_lbl, a_txt, reviewer, video_id)
                save_corpus(upd, video_id)
                st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                st.success(f"Added new segment ({a_s:.2f}s → {a_e:.2f}s) to corpus!")
                st.rerun()


# ---------------------------------------------------------------------------
# TAB 3 — Step 7: Report, Audit Log & One-Click ZIP Export
# ---------------------------------------------------------------------------
def tab_export(df, video_id: str, csv_mtime: float) -> None:
    st.subheader("Corpus Summary Statistics", divider="gray")
    summary = _cached_report_summary(video_id, csv_mtime)

    if summary:
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Total Segments", summary["Segments"])
        r1c2.metric("Speech Duration", f"{summary['Speech (min)']} min")
        r1c3.metric("Mean SNR", f"{summary['Mean SNR (dB)']} dB")

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.metric("Auto-Accepted", f"{summary['Auto-Accepted (%)']}%")
        r2c2.metric("Human-Verified", f"{summary['Chosen by Hand (%)']}%")
        r2c3.metric("Pending Review", summary["Pending Review"])

        with st.expander("Complete statistics", expanded=False):
            st.table([summary])
    else:
        st.info("No data available yet.")

    st.divider()

    st.subheader("Corpus Data Preview (16 Columns)", divider="gray")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Corpus Export & Release Package", divider="gray")
    st.write(
        "Save the canonical `<video_id>_corpus.csv` and `<video_id>_corpus.json` (16-column format) "
        "and write the release pair in `results/<video_id>/final/`: the full `.wav` plus one "
        "timestamped `.txt` containing the reviewed final transcripts."
    )

    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        if st.button("📤 Export Full Audio & Transcript", type="primary", use_container_width=True):
            try:
                csv_out, wav_out, txt_out = export_final_dataset(df, video_id)
            except FileNotFoundError as exc:
                st.error(str(exc))
            else:
                st.session_state.pop(state_key(video_id, "export", "zip_bytes"), None)
                st.success(
                    f"Exported `{csv_out}`, `{video_id}_corpus.json`, and `{wav_out.parent}` "
                    f"(`{wav_out.name}` + `{txt_out.name}`)."
                )

    with exp_col2:
        corpus_csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=f"⬇️ Download {video_id}_corpus.csv",
            data=corpus_csv_bytes,
            file_name=f"{video_id}_corpus.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with exp_col3:
        zip_state_key = state_key(video_id, "export", "zip_bytes")
        if zip_state_key not in st.session_state:
            if st.button("📦 Prepare Release ZIP", use_container_width=True, key=f"prep_zip_{video_id}"):
                with st.spinner("Packaging release ZIP…"):
                    st.session_state[zip_state_key] = build_corpus_zip(video_id)
                st.rerun()
        else:
            st.download_button(
                label="⬇️ Download Complete Corpus ZIP",
                data=st.session_state[zip_state_key],
                file_name=f"{video_id}_release_corpus.zip",
                mime="application/zip",
                use_container_width=True,
            )

    st.divider()

    st.subheader("Audit Log — Recorded Human Overrides", divider="gray")
    audit = Path("results") / video_id / f"{video_id}_audit_log.json"
    if audit.exists():
        log = json.loads(audit.read_text(encoding="utf-8"))
        st.caption(f"{len(log)} recorded human edit event(s).")
        st.json(log)
    else:
        st.info("No human edits recorded yet for this dataset.")


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🎙️ Arabic Speech Corpus Studio")
    st.caption(
        "Human Review, Dual-ASR Verification & Dataset Export |  "
        "Inspect pause boundaries, verify Whisper vs. Cohere Arabic transcripts, and release production datasets."
    )
    st.divider()

    selected_video, reviewer = render_sidebar()

    if not selected_video:
        st.info("👈 Select or create a dataset from the sidebar to begin.")
        return

    csv_file = Path("results") / selected_video / f"{selected_video}_corpus.csv"
    csv_mtime = csv_file.stat().st_mtime if csv_file.exists() else 0.0
    df = _cached_load_corpus(selected_video, csv_mtime).copy()

    render_kpi(df)
    st.divider()

    t1, t2, t3 = st.tabs([
        "✍️ Transcript Review",
        "✂️ Regions & Cuts",
        "📦 Report & Export",
    ])

    with t1:
        tab_review(df, selected_video, reviewer)
    with t2:
        tab_cuts(df, selected_video, reviewer)
    with t3:
        tab_export(df, selected_video, csv_mtime)


if __name__ == "__main__":
    main()