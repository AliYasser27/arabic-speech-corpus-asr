"""
Step 6: transcript agreement rule between the two ASR systems.

The two raw transcripts are normalized with
:func:`src.asr.text_normalization.normalize_arabic`, compared with ``jiwer``
(WER/CER) and then assigned one of the course statuses:

=====================  =============================================  ===============
Case                   Rule                                           Status
=====================  =============================================  ===============
Identical              equal after normalization                      ``accepted``
Near-identical         CER <= 2 % after normalization                 ``accepted``
Small difference       at most 3 differing words                      ``manual_review``
Very different         more than 3 differing words                    ``difficult``
=====================  =============================================  ===============

``manual_review`` is the status stored in the corpus.  It means the annotator
must listen to the clip and choose transcript A, transcript B, or type a
correction; the app then flips the status to ``accepted``.
"""

from __future__ import annotations

import difflib
from typing import Any, Dict

import jiwer

from src.asr.text_normalization import normalize_arabic

#: Status values shared with the annotation app (Step 8).
ACCEPTED = "accepted"
MANUAL_REVIEW = "manual_review"
DIFFICULT = "difficult"
STATUS_VALUES = (ACCEPTED, MANUAL_REVIEW, DIFFICULT)

DEFAULT_CER_THRESHOLD: float = 0.02      # 2 % as specified by the course brief
DEFAULT_MAX_WORD_DIFFS: int = 3


def _word_diff_count(reference: str, hypothesis: str) -> int:
    """
    Number of words that differ between two normalized transcripts.

    Uses the same alignment idea as WER: a replacement block of length n vs m
    contributes ``max(n, m)`` differing words, an insertion/deletion contributes
    the length of the block.
    """
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if not ref_tokens and not hyp_tokens:
        return 0
    if not ref_tokens or not hyp_tokens:
        return max(len(ref_tokens), len(hyp_tokens))

    matcher = difflib.SequenceMatcher(a=ref_tokens, b=hyp_tokens, autojunk=False)
    diffs = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        diffs += max(i2 - i1, j2 - j1)
    return diffs


def _safe_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """WER/CER via jiwer with guards for empty transcripts."""
    if not reference and not hypothesis:
        return 0.0, 0.0
    if not reference or not hypothesis:
        return 1.0, 1.0

    wer = float(jiwer.wer(reference, hypothesis))
    cer = float(jiwer.cer(reference, hypothesis))

    # CER can exceed 1.0 when the hypothesis is much longer than the reference.
    # Keep it bounded so the values stay comparable across segments.
    return min(1.0, max(0.0, wer)), min(1.0, max(0.0, cer))


def compare_transcripts(
    transcript_a: str | None,
    transcript_b: str | None,
    cer_threshold: float = DEFAULT_CER_THRESHOLD,
    max_word_differences: int = DEFAULT_MAX_WORD_DIFFS,
) -> Dict[str, Any]:
    """
    Compare the two ASR transcripts and decide the segment status.

    Args:
        transcript_a: raw transcript from ASR system A (Whisper).
        transcript_b: raw transcript from ASR system B (Cohere).
        cer_threshold: maximum CER that still counts as agreement (0.02 = 2 %).
        max_word_differences: word-difference budget for ``manual_review``.

    Returns:
        Dict with normalized transcripts, WER, CER, word-difference count,
        ``status``, ``decision_reason`` and ``final_transcript``
        (``""`` unless the segment was auto-accepted).
    """
    raw_a = (transcript_a or "").strip()
    raw_b = (transcript_b or "").strip()
    norm_a = normalize_arabic(raw_a)
    norm_b = normalize_arabic(raw_b)

    wer, cer = _safe_wer_cer(norm_a, norm_b)
    word_diffs = _word_diff_count(norm_a, norm_b)

    if not norm_a and not norm_b:
        status, reason, final = DIFFICULT, "empty_transcripts", ""
    elif norm_a == norm_b:
        status, reason, final = ACCEPTED, "identical", raw_a or raw_b
    elif cer <= cer_threshold:
        status, reason, final = ACCEPTED, "cer_within_tolerance", raw_a or raw_b
    elif word_diffs <= max_word_differences:
        status, reason, final = MANUAL_REVIEW, "few_word_differences", ""
    else:
        status, reason, final = DIFFICULT, "very_different", ""

    return {
        "transcript_a_normalized": norm_a,
        "transcript_b_normalized": norm_b,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "word_diff_count": int(word_diffs),
        "status": status,
        "decision_reason": reason,
        "final_transcript": final,
        "annotation_source": "auto",
        "human_modified": False,
        "reviewed_by": "",
        "review_notes": "",
    }


def explain_status(result: Dict[str, Any]) -> str:
    """One-line human-readable explanation, useful for logs and the app."""
    return (
        f"{result['status']} ({result['decision_reason']}): "
        f"CER={result['cer']:.2%}, WER={result['wer']:.2%}, "
        f"{result['word_diff_count']} differing word(s)"
    )
