"""
Step 4: Speech Segmentation Module (5–15 seconds at natural pauses).
Strictly adheres to:
1. Cut ONLY at real pauses between words or sentences (never mid-word).
2. Keep ~0.18 s (strictly within 0.1–0.2 s) of silence padding at each edge of a segment.
3. Applies a 15ms linear fade-in/fade-out at segment edges to eliminate audio clicks.
4. Uses Silero VAD on 'speech' and 'mixed' regions from Step 3.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


def _merge_nearby_target_regions(
    regions: List[Dict[str, Any]],
    target_labels: tuple[str, ...] = ("speech", "mixed"),
    max_bridge_silence_sec: float = 1.5,
) -> List[Dict[str, Any]]:
    """
    Merge adjacent 'speech'/'mixed' regions separated by short gaps so Silero VAD
    finds exact millisecond pauses instead of coarse 1-second PANNs borders.
    """
    filtered = [r for r in regions if r["label"] in target_labels]
    if not filtered:
        return []

    merged = [dict(filtered[0])]
    for reg in filtered[1:]:
        prev = merged[-1]
        gap = float(reg["start"]) - float(prev["end"])
        if gap <= max_bridge_silence_sec:
            prev_dur = float(prev["end"]) - float(prev["start"])
            reg_dur = float(reg["end"]) - float(reg["start"])
            total_dur = max(prev_dur + reg_dur, 1e-6)
            prev["confidence"] = round(
                (prev["confidence"] * prev_dur + reg["confidence"] * reg_dur) / total_dur, 4
            )
            if reg["label"] == "mixed":
                prev["label"] = "mixed"
            prev["end"] = reg["end"]
            prev["duration"] = round(float(prev["end"]) - float(prev["start"]), 2)
        else:
            merged.append(dict(reg))

    return merged


def _split_long_utterance_at_micro_pauses(
    audio_slice: np.ndarray,
    model: Any,
    sr: int,
    max_sec: float = 15.0,
    edge_pad_ms: int = 180,
) -> List[tuple[int, int]]:
    """
    If a single VAD chunk exceeds max_sec, re-run Silero VAD with higher sensitivity
    (min_silence_duration_ms=120, threshold=0.6) to find real inter-word micro-pauses.
    Never cuts inside a continuous word.
    """
    wav_tensor = torch.from_numpy(audio_slice)
    fine_ts = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=sr,
        threshold=0.60,
        min_silence_duration_ms=120,
        speech_pad_ms=edge_pad_ms,
    )
    if len(fine_ts) <= 1:
        return []

    sub_chunks: List[tuple[int, int]] = []
    cur_s, cur_e = fine_ts[0]["start"], fine_ts[0]["end"]
    for ts in fine_ts[1:]:
        if (ts["end"] - cur_s) / sr <= max_sec:
            cur_e = ts["end"]
        else:
            sub_chunks.append((cur_s, cur_e))
            cur_s, cur_e = ts["start"], ts["end"]
    sub_chunks.append((cur_s, cur_e))
    return sub_chunks


def segment_speech_regions(
    audio_path: str,
    regions: List[Dict[str, Any]],
    output_dir: str = "data/segments",
    metadata_dir: str = "data/processed",
    video_id: str = "video_1",
    min_duration: float = 5.0,
    max_duration: float = 15.0,
    edge_pad_ms: int = 180,  # 0.18 s silence padding (strictly within 0.1–0.2 s)
    target_labels: tuple[str, ...] = ("speech", "mixed"),
) -> List[Dict[str, Any]]:
    """
    Segment 'speech' and 'mixed' regions into 5–15s WAV clips strictly at real pauses.
    """
    wav_path = Path(audio_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    info = sf.info(str(wav_path))
    sr = info.samplerate
    total_file_samples = info.frames
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz audio for Silero VAD, got {sr} Hz.")

    model = load_silero_vad()
    merged_regions = _merge_nearby_target_regions(regions, target_labels=target_labels)

    seg_folder = Path(output_dir) / video_id
    seg_folder.mkdir(parents=True, exist_ok=True)
    for old_wav in seg_folder.glob("*.wav"):
        old_wav.unlink()

    segments_manifest: List[Dict[str, Any]] = []
    seg_counter = 1

    with sf.SoundFile(str(wav_path), mode="r") as f:
        for reg in merged_regions:
            # Expand 0.5s context around coarse PANNs region so edge utterances have full silence margins
            reg_start = max(0.0, float(reg["start"]) - 0.5)
            reg_end = min(total_file_samples / sr, float(reg["end"]) + 0.5)
            if reg_end - reg_start < min_duration:
                continue

            start_sample = int(reg_start * sr)
            num_samples = int((reg_end - reg_start) * sr)
            f.seek(start_sample)
            reg_audio = f.read(num_samples, dtype="float32")
            if reg_audio.ndim > 1:
                reg_audio = np.mean(reg_audio, axis=1)

            # Detect utterances separated by real sentence/clause pauses (>= 220 ms) and pad edges by 180 ms
            wav_tensor = torch.from_numpy(reg_audio)
            speech_ts = get_speech_timestamps(
                wav_tensor,
                model,
                sampling_rate=sr,
                threshold=0.50,
                min_silence_duration_ms=220,
                speech_pad_ms=edge_pad_ms,
            )

            if not speech_ts:
                continue

            # Resolve any utterance longer than max_duration using real micro-pauses only
            atomic_chunks: List[tuple[int, int]] = []
            for ts in speech_ts:
                c_start, c_end = ts["start"], ts["end"]
                if (c_end - c_start) / sr <= max_duration:
                    atomic_chunks.append((c_start, c_end))
                else:
                    sub = _split_long_utterance_at_micro_pauses(
                        reg_audio[c_start:c_end],
                        model,
                        sr,
                        max_sec=max_duration,
                        edge_pad_ms=edge_pad_ms,
                    )
                    for s_off, e_off in sub:
                        if (e_off - s_off) / sr <= max_duration:
                            atomic_chunks.append((c_start + s_off, c_start + e_off))

            if not atomic_chunks:
                continue

            # Group consecutive pause-bounded utterances into 5–15s segments
            cur_start, cur_end = atomic_chunks[0]
            final_bounds: List[tuple[int, int]] = []

            for nxt_start, nxt_end in atomic_chunks[1:]:
                proposed_dur = (nxt_end - cur_start) / sr
                gap_dur = (nxt_start - cur_end) / sr

                if proposed_dur <= max_duration and gap_dur <= 1.5:
                    cur_end = nxt_end
                else:
                    if min_duration <= (cur_end - cur_start) / sr <= max_duration:
                        final_bounds.append((cur_start, cur_end))
                    cur_start, cur_end = nxt_start, nxt_end

            if min_duration <= (cur_end - cur_start) / sr <= max_duration:
                final_bounds.append((cur_start, cur_end))

            for b_start, b_end in final_bounds:
                clip_audio = reg_audio[b_start:b_end].copy()
                abs_start = round(reg_start + (b_start / sr), 2)
                abs_end = round(reg_start + (b_end / sr), 2)
                duration = round(abs_end - abs_start, 2)

                if not (min_duration <= duration <= max_duration):
                    continue

                # Apply 15ms linear fade-in/fade-out to eliminate boundary clicks
                fade_len = min(int(0.015 * sr), len(clip_audio) // 4)
                if fade_len > 0:
                    clip_audio[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    clip_audio[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

                seg_id = f"{video_id}_seg_{seg_counter:04d}"
                seg_filename = seg_folder / f"{seg_id}.wav"
                sf.write(str(seg_filename), clip_audio, sr, subtype="PCM_16")

                segments_manifest.append({
                    "segment_id": seg_id,
                    "video_id": video_id,
                    "segment_path": str(seg_filename.as_posix()),
                    "start": abs_start,
                    "end": abs_end,
                    "duration": duration,
                    "region_label": reg["label"],
                    "region_confidence": reg["confidence"],
                })
                seg_counter += 1

    meta_out = Path(metadata_dir)
    meta_out.mkdir(parents=True, exist_ok=True)
    manifest_path = meta_out / f"{video_id}_segments.json"
    with open(manifest_path, "w", encoding="utf-8") as out_f:
        json.dump(segments_manifest, out_f, indent=4)

    print(f"[SUCCESS] Generated {len(segments_manifest)} pause-aligned speech segments -> {manifest_path.as_posix()}")
    return segments_manifest


if __name__ == "__main__":
    sample_wav = "data/processed/test_video.wav"
    sample_regions_file = "data/processed/test_video_regions.json"

    if Path(sample_wav).exists() and Path(sample_regions_file).exists():
        with open(sample_regions_file, "r", encoding="utf-8") as f:
            loaded_regions = json.load(f)
        segs = segment_speech_regions(
            sample_wav,
            regions=loaded_regions,
            output_dir="data/segments",
            metadata_dir="data/processed",
            video_id="test_video",
        )
        print(json.dumps(segs[:5], indent=2))
    else:
        print("[ERROR] Missing test_video.wav or test_video_regions.json. Run Steps 2 & 3 first.")