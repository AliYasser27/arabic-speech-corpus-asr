"""
Step 5: Signal-to-Noise Ratio (SNR) estimation for 5–15 s speech segments.

Implements the two methods required by the course specification:

1. Energy-based SNR (``energy_snr``)
   Compares the mean power of the loudest ("speech") frames against the mean
   power of the quietest ("pause") frames of the same clip.

2. WADA-SNR (``wada_snr``)
   Blind SNR estimation from the waveform amplitude distribution
   (Kim & Stern, Interspeech 2008).  The estimator uses the Gamma(shape=0.4)
   speech model LUT published with the original C++ implementation.

Each segment is then labelled ``clean`` / ``noisy`` with a configurable
threshold (course default: 20 dB).

Reference:
    C. Kim and R. M. Stern, "Robust Signal-to-Noise Ratio Estimation Based on
    Waveform Amplitude Distribution Analysis", Interspeech 2008, pp. 2598-2601.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Tunable configuration
# ---------------------------------------------------------------------------

#: Course-specified starting threshold.  Tune with ``--snr-threshold`` (runner)
#: or by passing ``threshold_db=`` to :func:`label_quality`.  Any change should
#: be justified in the report (e.g. by comparing against hand-labelled clips).
DEFAULT_CLEAN_THRESHOLD_DB: float = 20.0

#: Clamp range for reported values.  Energy SNR explodes on digital silence and
#: WADA-SNR saturates at +100 dB; both are uninformative outliers for a corpus.
SNR_FLOOR_DB: float = -10.0
SNR_CEILING_DB: float = 60.0

#: Primary estimate used for the clean/noisy decision: "mean", "energy" or "wada".
DEFAULT_AGGREGATION: str = "mean"

#: Frame analysis parameters for the energy method (25 ms frames / 10 ms hop).
FRAME_MS: int = 25
HOP_MS: int = 10

#: Percentile of frame powers considered "pause" (noise) ...
NOISE_PERCENTILE: float = 10.0
#: ... and the percentile above which frames are considered "speech".
SPEECH_PERCENTILE: float = 70.0

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_mono_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as float32 mono.  Multi-channel input is averaged."""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if isinstance(data, np.ndarray) and data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=np.float32), int(sr)


# ---------------------------------------------------------------------------
# Method 1: energy-based SNR
# ---------------------------------------------------------------------------

def frame_powers(
    audio: np.ndarray,
    sr: int,
    frame_ms: int = FRAME_MS,
    hop_ms: int = HOP_MS,
) -> np.ndarray:
    """Return the mean power of each analysis frame (linear, not dB)."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop_len]
    return np.mean(frames ** 2, axis=1)


def energy_snr(
    audio: np.ndarray,
    sr: int,
    noise_percentile: float = NOISE_PERCENTILE,
    speech_percentile: float = SPEECH_PERCENTILE,
) -> float:
    """
    Energy-based SNR in dB: loudest frames vs. quietest (pause) frames.

    Args:
        audio: mono waveform (float).
        sr: sample rate in Hz.
        noise_percentile: frames at or below this power percentile are treated
            as the noise/pause floor (default: quietest 10 %).
        speech_percentile: frames at or above this percentile are treated as
            active speech (default: above the 70th percentile).

    Returns:
        SNR in dB, clamped to ``[SNR_FLOOR_DB, SNR_CEILING_DB]``.
    """
    powers = frame_powers(audio, sr)
    if powers.size == 0:
        return SNR_FLOOR_DB

    low = np.percentile(powers, noise_percentile)
    high = np.percentile(powers, speech_percentile)
    noise_power = float(np.mean(powers[powers <= low]))
    speech_power = float(np.mean(powers[powers >= high]))

    if noise_power <= _EPS:
        noise_power = _EPS
    if speech_power <= _EPS:
        return SNR_FLOOR_DB

    snr = 10.0 * np.log10(speech_power / noise_power)
    return _clamp_snr(float(snr))


# ---------------------------------------------------------------------------
# Method 2: WADA-SNR (Kim & Stern, 2008)
# ---------------------------------------------------------------------------

#: SNR grid (dB) for the Gamma(0.4) LUT shipped with the reference C++ code.
_WADA_DB_VALS = np.arange(-20, 101, dtype=np.float64)

#: LUT of E[|z|]-related statistic G(SNR) for Gamma(shape=0.4) speech.
#: Values taken from the published reference implementation (Kim & Stern).
_WADA_G_VALS = np.array([
    0.40974774, 0.40986926, 0.40998566, 0.40969089, 0.40986186, 0.40999006,
    0.41027138, 0.41052627, 0.41101024, 0.41143264, 0.41231718, 0.41337272,
    0.41526426, 0.41781920, 0.42077252, 0.42452799, 0.42918886, 0.43510373,
    0.44234195, 0.45161485, 0.46221153, 0.47491647, 0.48883809, 0.50509236,
    0.52353709, 0.54372088, 0.56532427, 0.58847532, 0.61346212, 0.63954496,
    0.66750818, 0.69583724, 0.72454762, 0.75414799, 0.78323148, 0.81240985,
    0.84219775, 0.87166406, 0.90030504, 0.92880418, 0.95655449, 0.98353490,
    1.01047155, 1.03620950, 1.06136425, 1.08579312, 1.10948190, 1.13277995,
    1.15472826, 1.17627308, 1.19703503, 1.21671694, 1.23535898, 1.25364313,
    1.27103891, 1.28718029, 1.30302865, 1.31839527, 1.33294817, 1.34700935,
    1.36057270, 1.37345513, 1.38577122, 1.39733504, 1.40856397, 1.41959619,
    1.42983624, 1.43958467, 1.44902176, 1.45804831, 1.46669568, 1.47486938,
    1.48269965, 1.49034339, 1.49748214, 1.50435106, 1.51076426, 1.51698915,
    1.52290970, 1.52857800, 1.53389835, 1.53912110, 1.54390650, 1.54858517,
    1.55310776, 1.55744391, 1.56164927, 1.56566348, 1.56938671, 1.57307767,
    1.57654764, 1.57980083, 1.58304129, 1.58602496, 1.58880681, 1.59162477,
    1.59419690, 1.59693155, 1.59944600, 1.60185011, 1.60408668, 1.60627134,
    1.60826199, 1.61004547, 1.61192472, 1.61369656, 1.61534074, 1.61688905,
    1.61838916, 1.61985374, 1.62135878, 1.62268119, 1.62390423, 1.62513143,
    1.62632463, 1.62740270, 1.62842767, 1.62945532, 1.63033070, 1.63128026,
    1.63204102,
], dtype=np.float64)


def wada_snr(audio: np.ndarray, eps: float = 1e-10) -> float:
    """
    Blind WADA-SNR estimate in dB (Kim & Stern, 2008).

    The waveform is peak-normalised, then the statistic
    ``v = log(E[|z|]) - E[log(|z|)]`` is mapped through the Gamma(shape=0.4)
    lookup table to a global SNR.  Short clips (< ~3 s) can be biased; for
    5–15 s segments this is acceptable (see ``docs/student2_snr_asr.md``).

    Returns:
        Estimated SNR in dB, clamped to ``[SNR_FLOOR_DB, SNR_CEILING_DB]``.
    """
    x = np.asarray(audio, dtype=np.float64).ravel()
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < eps:
        return SNR_FLOOR_DB

    z = np.abs(x / peak)
    z = np.clip(z, eps, None)

    v1 = max(eps, float(z.mean()))          # E[|z|]
    v2 = float(np.log(z).mean())            # E[log|z|]
    v3 = float(np.log(v1) - v2)             # statistic used by the LUT

    # Same bracketing/interpolation as the reference implementation.
    below = np.flatnonzero(_WADA_G_VALS < v3)
    if below.size == 0:
        est_db = float(_WADA_DB_VALS[0])
    elif below[-1] >= len(_WADA_DB_VALS) - 1:
        est_db = float(_WADA_DB_VALS[-1])
    else:
        i = int(below[-1])
        g0, g1 = _WADA_G_VALS[i], _WADA_G_VALS[i + 1]
        denom = (g1 - g0) if g1 != g0 else _EPS
        step = float(_WADA_DB_VALS[i + 1] - _WADA_DB_VALS[i])
        est_db = float(_WADA_DB_VALS[i] + (v3 - g0) / denom * step)

    total_energy = float(np.sum(x ** 2))
    factor = 10.0 ** (est_db / 10.0)
    noise_energy = total_energy / (1.0 + factor)
    signal_energy = total_energy * factor / (1.0 + factor)

    if noise_energy <= eps or signal_energy <= eps:
        return _clamp_snr(est_db)
    return _clamp_snr(10.0 * float(np.log10(signal_energy / noise_energy)))


# ---------------------------------------------------------------------------
# Quality labelling
# ---------------------------------------------------------------------------

def _clamp_snr(value: float, floor: float = SNR_FLOOR_DB, ceiling: float = SNR_CEILING_DB) -> float:
    return float(min(ceiling, max(floor, value)))


def label_quality(snr_db: float, threshold_db: float = DEFAULT_CLEAN_THRESHOLD_DB) -> str:
    """
    Map an SNR value to ``"clean"`` or ``"noisy"``.

    The 20 dB threshold comes from the course brief; it is deliberately a
    function argument so it can be tuned per corpus and justified in the report.
    """
    return "clean" if float(snr_db) >= float(threshold_db) else "noisy"


def estimate_segment_snr(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = DEFAULT_CLEAN_THRESHOLD_DB,
    aggregation: str = DEFAULT_AGGREGATION,
) -> Dict[str, Any]:
    """
    Run both SNR estimators and derive the clean/noisy label.

    Args:
        audio: mono waveform.
        sr: sample rate in Hz.
        threshold_db: clean/noisy decision threshold (default 20 dB).
        aggregation: which estimate drives the label: ``"mean"`` (default),
            ``"energy"`` or ``"wada"``.

    Returns:
        Dict with ``snr_energy_db``, ``snr_wada_db``, ``snr`` (primary
        estimate), ``quality``, ``snr_threshold_db`` and ``snr_aggregation``.
    """
    energy_db = energy_snr(audio, sr)
    wada_db = wada_snr(audio)

    aggregation = (aggregation or "mean").lower()
    if aggregation == "energy":
        primary = energy_db
    elif aggregation == "wada":
        primary = wada_db
    elif aggregation == "mean":
        primary = (energy_db + wada_db) / 2.0
    else:
        raise ValueError(f"Unknown SNR aggregation '{aggregation}' (use mean|energy|wada).")

    primary = _clamp_snr(primary)
    return {
        "snr_energy_db": round(energy_db, 2),
        "snr_wada_db": round(wada_db, 2),
        "snr": round(primary, 2),
        "snr_threshold_db": round(float(threshold_db), 2),
        "snr_aggregation": aggregation,
        "quality": label_quality(primary, threshold_db),
    }


def estimate_snr_from_file(
    audio_path: str | Path,
    threshold_db: float = DEFAULT_CLEAN_THRESHOLD_DB,
    aggregation: str = DEFAULT_AGGREGATION,
) -> Dict[str, Any]:
    """Convenience wrapper: load a WAV file and estimate its SNR."""
    audio, sr = load_mono_audio(audio_path)
    result = estimate_segment_snr(audio, sr, threshold_db=threshold_db, aggregation=aggregation)
    result["sample_rate"] = sr
    result["duration_seconds"] = round(audio.size / sr, 3) if sr else 0.0
    return result


if __name__ == "__main__":
    # Quick manual check on a single segment WAV.
    import sys

    wav_path: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    if wav_path and Path(wav_path).exists():
        print(estimate_snr_from_file(wav_path))
    else:
        print("Usage: python -m src.snr.snr_estimator <segment.wav>")
