"""Step 6 — dual ASR transcription, Arabic normalization and agreement rule."""

from src.asr.agreement import (
    ACCEPTED,
    DEFAULT_CER_THRESHOLD,
    DEFAULT_MAX_WORD_DIFFS,
    DIFFICULT,
    MANUAL_REVIEW,
    STATUS_VALUES,
    compare_transcripts,
    explain_status,
)
from src.asr.text_normalization import normalize_arabic, normalize_arabic_for_eval, tokenize
from src.asr.transcribers import (
    DEFAULT_ASR_B_LANGUAGE,
    DEFAULT_COHERE_MODEL,
    DEFAULT_MMS_LANGUAGE,
    DEFAULT_MMS_MODEL,
    DEFAULT_WHISPER_MODEL,
    CohereTranscriber,
    MMSTranscriber,
    WhisperTranscriber,
    load_transcriber,
)

__all__ = [
    "ACCEPTED",
    "DEFAULT_CER_THRESHOLD",
    "DEFAULT_MAX_WORD_DIFFS",
    "DIFFICULT",
    "MANUAL_REVIEW",
    "STATUS_VALUES",
    "DEFAULT_ASR_B_LANGUAGE",
    "DEFAULT_COHERE_MODEL",
    "DEFAULT_MMS_LANGUAGE",
    "DEFAULT_MMS_MODEL",
    "DEFAULT_WHISPER_MODEL",
    "CohereTranscriber",
    "MMSTranscriber",
    "WhisperTranscriber",
    "compare_transcripts",
    "explain_status",
    "load_transcriber",
    "normalize_arabic",
    "tokenize",
]
