"""
Step 1: Video Downloader Module.
Downloads online videos using yt-dlp and saves required metadata
(link, title, channel, duration, license) to a JSON file.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any
import yt_dlp


def download_video(
    url: str,
    output_dir: str = "data/raw",
    video_id: str = "video_1"
) -> Dict[str, Any]:
    """
    Download an online video and save its metadata to a JSON file.

    Args:
        url (str): Online video URL.
        output_dir (str): Directory to store downloaded video and metadata.
        video_id (str): Standardized identifier for the video (e.g., 'video_1').

    Returns:
        Dict[str, Any]: Extracted video metadata including local file path.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    output_template = str(out_path / f"{video_id}.%(ext)s")

    ydl_opts = {
        # High-quality audio paired with lightweight video (<=480p) to save bandwidth/storage
        "format": "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "retries": 10,
        "fragment_retries": 10,
        "socket_timeout": 60,
        "continuedl": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_file = ydl.prepare_filename(info)

        # Ensure file path points to the merged .mp4 file
        if not os.path.exists(downloaded_file):
            base, _ = os.path.splitext(downloaded_file)
            mp4_candidate = f"{base}.mp4"
            if os.path.exists(mp4_candidate):
                downloaded_file = mp4_candidate

    license_info = info.get("license") or "Standard / Unknown License"
    duration_sec = info.get("duration") or 0

    metadata = {
        "video_id": video_id,
        "link": url,
        "title": info.get("title", "Unknown Title"),
        "channel": info.get("uploader") or info.get("channel", "Unknown Channel"),
        "duration_seconds": duration_sec,
        "duration_minutes": round(duration_sec / 60.0, 2),
        "license": license_info,
        "video_path": str(Path(downloaded_file).as_posix()),
    }

    # Alert if license is not Creative Commons or Public Domain
    license_lower = license_info.lower()
    if "creative commons" not in license_lower and "public domain" not in license_lower:
        print(
            f"[WARNING] Video license is '{license_info}'. "
            "Prefer Creative Commons or Public Domain videos for the corpus."
        )

    metadata_path = out_path / f"{video_id}_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    print(f"[SUCCESS] Video downloaded to: {metadata['video_path']}")
    print(f"[SUCCESS] Metadata saved to: {metadata_path.as_posix()}")
    return metadata


if __name__ == "__main__":
    sample_url = input("Enter a short video URL to test Step 1: ").strip()
    if sample_url:
        result = download_video(sample_url, output_dir="data/raw", video_id="test_video")
        print(json.dumps(result, ensure_ascii=False, indent=2))
