"""
Step 3A: Audio Region Classification Module.
Classifies audio into 'speech', 'music', 'silence', and 'mixed' regions
with confidence scores (0 to 1) using PANNs Sound Event Detection.
Processes long audio files in chunks to remain memory-safe on 1+ hour recordings.
"""

import json
import urllib.request
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import soundfile as sf
import librosa
import torch


def _ensure_panns_assets() -> Path:
    """
    Download PANNs AudioSet labels and pretrained Cnn14_DecisionLevelMax weights
    using Python's urllib (fixes Windows 'wget is not recognized' issue in panns_inference).
    """
    panns_dir = Path.home() / "panns_data"
    panns_dir.mkdir(parents=True, exist_ok=True)

    labels_path = panns_dir / "class_labels_indices.csv"
    checkpoint_path = panns_dir / "Cnn14_DecisionLevelMax_mAP=0.385.pth"

    labels_url = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
    ckpt_url = "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"

    if not labels_path.exists() or labels_path.stat().st_size == 0:
        print("[INFO] Downloading AudioSet class labels...")
        urllib.request.urlretrieve(labels_url, str(labels_path))

    if not checkpoint_path.exists() or checkpoint_path.stat().st_size < 10_000_000:
        print("[INFO] Downloading PANNs Cnn14_DecisionLevelMax weights (~327 MB, first run only)...")
        urllib.request.urlretrieve(ckpt_url, str(checkpoint_path))
        print("[INFO] Model weights downloaded successfully.")

    return checkpoint_path


# Ensure assets exist BEFORE importing panns_inference
_CHECKPOINT_PATH = _ensure_panns_assets()

from panns_inference import SoundEventDetection, labels as panns_labels  # noqa: E402


SPEECH_KEYWORDS = {
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
}
MUSIC_KEYWORDS = {
    "Music",
    "Musical instrument",
    "Singing",
    "Background music",
    "Song",
}

SPEECH_INDICES = [i for i, name in enumerate(panns_labels) if name in SPEECH_KEYWORDS]
MUSIC_INDICES = [i for i, name in enumerate(panns_labels) if name in MUSIC_KEYWORDS]

# PANNs' Cnn14 applies five 2x2 pooling blocks. A chunk shorter than ~0.1 s
# produces too few mel frames and the last pool collapses to zero. Pad the
# trailing chunk to at least this length before inference.
MIN_INFERENCE_SEC = 1.0


def _classify_window(
    speech_prob: float,
    music_prob: float,
    rms_energy: float,
    speech_thresh: float = 0.35,
    music_thresh: float = 0.35,
    silence_rms_thresh: float = 0.003,
) -> tuple[str, float]:
    """Determine region label and confidence score (0-1) for a single time window."""
    if rms_energy < silence_rms_thresh and speech_prob < speech_thresh and music_prob < music_thresh:
        conf = float(np.clip(1.0 - max(speech_prob, music_prob), 0.5, 1.0))
        return "silence", round(conf, 4)

    is_speech = speech_prob >= speech_thresh
    is_music = music_prob >= music_thresh

    if is_speech and is_music:
        conf = float(np.clip((speech_prob + music_prob) / 2.0, 0.0, 1.0))
        return "mixed", round(conf, 4)
    if is_speech:
        return "speech", round(float(np.clip(speech_prob, 0.0, 1.0)), 4)
    if is_music:
        return "music", round(float(np.clip(music_prob, 0.0, 1.0)), 4)

    conf = float(np.clip(1.0 - max(speech_prob, music_prob), 0.0, 1.0))
    return "silence", round(conf, 4)


def _merge_adjacent_regions(windows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge consecutive 1-second windows that share the same class label."""
    if not windows:
        return []

    merged = []
    current = {
        "start": windows[0]["start"],
        "end": windows[0]["end"],
        "label": windows[0]["label"],
        "confidences": [windows[0]["confidence"]],
    }

    for w in windows[1:]:
        if w["label"] == current["label"]:
            current["end"] = w["end"]
            current["confidences"].append(w["confidence"])
        else:
            merged.append({
                "start": round(current["start"], 2),
                "end": round(current["end"], 2),
                "duration": round(current["end"] - current["start"], 2),
                "label": current["label"],
                "confidence": round(float(np.mean(current["confidences"])), 4),
            })
            current = {
                "start": w["start"],
                "end": w["end"],
                "label": w["label"],
                "confidences": [w["confidence"]],
            }

    merged.append({
        "start": round(current["start"], 2),
        "end": round(current["end"], 2),
        "duration": round(current["end"] - current["start"], 2),
        "label": current["label"],
        "confidence": round(float(np.mean(current["confidences"])), 4),
    })
    return merged


def classify_audio_regions(
    audio_path: str,
    output_dir: str = "data/processed",
    video_id: str = "video_1",
    window_sec: float = 1.0,
    chunk_sec: float = 30.0,
    speech_thresh: float = 0.35,
    music_thresh: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Classify an audio file into speech, music, silence, and mixed regions.
    """
    wav_path = Path(audio_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sed = SoundEventDetection(checkpoint_path=str(_CHECKPOINT_PATH), device=device)

    info = sf.info(str(wav_path))
    orig_sr = info.samplerate
    total_samples = info.frames
    chunk_samples = int(chunk_sec * orig_sr)

    raw_windows: List[Dict[str, Any]] = []

    with sf.SoundFile(str(wav_path), mode="r") as f:
        offset_samples = 0
        while offset_samples < total_samples:
            frames_to_read = min(chunk_samples, total_samples - offset_samples)
            audio_chunk = f.read(frames_to_read, dtype="float32")
            if audio_chunk.ndim > 1:
                audio_chunk = np.mean(audio_chunk, axis=1)

            chunk_start_time = offset_samples / orig_sr
            chunk_dur = len(audio_chunk) / orig_sr

            if chunk_dur < MIN_INFERENCE_SEC:
                pad_samples = int(MIN_INFERENCE_SEC * orig_sr) - len(audio_chunk)
                if pad_samples > 0:
                    audio_chunk = np.pad(audio_chunk, (0, pad_samples), mode="constant")

            inference_dur = len(audio_chunk) / orig_sr
            audio_32k = librosa.resample(audio_chunk, orig_sr=orig_sr, target_sr=32000)
            audio_tensor = audio_32k[None, :]

            framewise_output = sed.inference(audio_tensor)[0]
            num_frames = framewise_output.shape[0]
            frames_per_sec = num_frames / max(inference_dur, 1e-6)

            num_windows = max(1, int(np.ceil(chunk_dur / window_sec)))
            for w_idx in range(num_windows):
                w_start_local = w_idx * window_sec
                w_end_local = min((w_idx + 1) * window_sec, chunk_dur)
                if w_end_local - w_start_local < 0.2:
                    continue

                f_start = int(w_start_local * frames_per_sec)
                f_end = max(f_start + 1, int(w_end_local * frames_per_sec))
                win_probs = framewise_output[f_start:f_end]

                speech_prob = float(np.max(win_probs[:, SPEECH_INDICES]))
                music_prob = float(np.max(win_probs[:, MUSIC_INDICES]))

                s_start = int(w_start_local * orig_sr)
                s_end = min(int(w_end_local * orig_sr), len(audio_chunk))
                rms = float(np.sqrt(np.mean(audio_chunk[s_start:s_end] ** 2))) if s_end > s_start else 0.0

                label, conf = _classify_window(
                    speech_prob,
                    music_prob,
                    rms,
                    speech_thresh=speech_thresh,
                    music_thresh=music_thresh,
                )

                raw_windows.append({
                    "start": chunk_start_time + w_start_local,
                    "end": chunk_start_time + w_end_local,
                    "label": label,
                    "confidence": conf,
                })

            offset_samples += frames_to_read

    regions = _merge_adjacent_regions(raw_windows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    regions_file = out_path / f"{video_id}_regions.json"
    with open(regions_file, "w", encoding="utf-8") as out_f:
        json.dump(regions, out_f, indent=4)

    print(f"[SUCCESS] Classified {len(regions)} regions -> {regions_file.as_posix()}")
    return regions


if __name__ == "__main__":
    sample_wav = "data/processed/test_video.wav"
    if Path(sample_wav).exists():
        detected = classify_audio_regions(sample_wav, output_dir="data/processed", video_id="test_video")
        print(json.dumps(detected[:10], indent=2))
    else:
        print(f"[ERROR] Sample WAV not found at {sample_wav}. Run Step 2 first.")