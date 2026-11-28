"""
Master Orchestrator for Student 1 Pipeline (Steps 1 to 4):
1. Download YouTube video & metadata (yt-dlp).
2. Extract standardized 16 kHz, mono, 16-bit PCM WAV audio (FFmpeg).
3. Classify audio regions into speech, music, silence, and mixed (PANNs) + generate Spectrogram.
4. Segment speech and mixed regions into 5–15s WAV clips at natural pauses (Silero VAD).
"""

import argparse
from pathlib import Path
from src.downloader.video_downloader import download_video
from src.audio.audio_extractor import extract_audio
from src.segmentation.region_classifier import classify_audio_regions
from src.audio.spectrogram_visualizer import plot_spectrogram_with_regions
from src.segmentation.speech_segmenter import segment_speech_regions


def run_pipeline(
    youtube_url: str,
    video_id: str,
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    segments_dir: str = "data/segments",
    spec_duration: float = 30.0,
) -> None:
    """Execute Steps 1–4 end-to-end for a single YouTube video."""
    print(f"\n{'='*60}")
    print(f"Starting Audio Ingestion & Segmentation Pipeline for: {video_id}")
    print(f"{'='*60}\n")

    # Step 1: Download video & metadata
    print("[Step 1/4] Downloading video and metadata...")
    download_meta = download_video(
        url=youtube_url,
        output_dir=raw_dir,
        video_id=video_id,
    )
    video_path = download_meta["video_path"]

    # Step 2: Extract 16 kHz mono 16-bit PCM WAV
    print("\n[Step 2/4] Extracting 16 kHz mono WAV audio...")
    audio_meta = extract_audio(
        video_path=video_path,
        output_dir=processed_dir,
        video_id=video_id,
    )
    wav_path = audio_meta["audio_path"]

    # Step 3A: Classify audio regions (Speech / Music / Silence / Mixed)
    print("\n[Step 3/4] Classifying audio regions & generating Log-Mel Spectrogram...")
    regions_json_path = str(Path(processed_dir) / f"{video_id}_regions.json")
    regions = classify_audio_regions(
        audio_path=wav_path,
        output_dir=processed_dir,
        video_id=video_id,
    )

    # Step 3B: Generate aligned spectrogram visualization
    spec_image_path = str(Path(processed_dir) / f"{video_id}_spectrogram.png")
    plot_spectrogram_with_regions(
        audio_path=wav_path,
        regions=regions,
        output_image_path=spec_image_path,
        max_duration_sec=spec_duration,
    )

    # Step 4: Segment speech and mixed regions into 5–15s WAV clips
    print("\n[Step 4/4] Segmenting speech/mixed regions into 5–15s clips...")
    segments = segment_speech_regions(
        audio_path=wav_path,
        regions=regions,
        output_dir=segments_dir,
        metadata_dir=processed_dir,
        video_id=video_id,
    )

    print(f"\n{'='*60}")
    print(f"[PIPELINE COMPLETE] {video_id}")
    print(f"  - Processed WAV : {wav_path}")
    print(f"  - Regions JSON  : {regions_json_path}")
    print(f"  - Spectrogram   : {spec_image_path}")
    print(f"  - Segments Count: {len(segments)} clips in {segments_dir}/{video_id}/")
    print(f"  - Manifest JSON : {processed_dir}/{video_id}_segments.json")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Steps 1–4 (Download, Audio Extraction, Region Classification, Speech Segmentation)."
    )
    parser.add_argument("--url", type=str, required=True, help="YouTube video URL")
    parser.add_argument("--id", type=str, required=True, help="Standardized video ID (e.g., vid_001)")
    parser.add_argument("--spec-sec", type=float, default=30.0, help="Seconds to plot in spectrogram")
    args = parser.parse_args()

    run_pipeline(youtube_url=args.url, video_id=args.id, spec_duration=args.spec_sec)
