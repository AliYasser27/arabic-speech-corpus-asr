"""
Step 2: Audio Extraction Module.
Extracts the audio track from a video file and converts it to
16 kHz, mono, 16-bit PCM WAV using FFmpeg via subprocess.
"""

import subprocess
from pathlib import Path
from typing import Dict, Any
import soundfile as sf


def extract_audio(
    video_path: str,
    output_dir: str = "data/processed",
    video_id: str = "video_1"
) -> Dict[str, Any]:
    """
    Extract audio from a video file and convert it to 16 kHz, mono, 16-bit WAV.

    Args:
        video_path (str): Path to the input video file.
        output_dir (str): Directory to save the extracted WAV file.
        video_id (str): Standardized identifier for naming the output WAV file.

    Returns:
        Dict[str, Any]: Dictionary containing output audio path and verified audio properties.
    """
    input_file = Path(video_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input video file not found: {video_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    output_wav = out_path / f"{video_id}.wav"

    # FFmpeg command:
    # -y: overwrite output file if it exists
    # -i: input video file
    # -vn: disable video stream (extract audio only)
    # -acodec pcm_s16le: 16-bit signed little-endian PCM WAV
    # -ar 16000: resample audio to 16 kHz
    # -ac 1: convert to mono (1 channel)
    command = [
        "ffmpeg",
        "-y",
        "-i", str(input_file),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(output_wav),
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{e.stderr}") from e

    # Verify the generated WAV properties using soundfile
    info = sf.info(str(output_wav))
    audio_metadata = {
        "video_id": video_id,
        "audio_path": str(output_wav.as_posix()),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype,
        "duration_seconds": round(info.duration, 2),
    }

    print(f"[SUCCESS] Audio extracted to: {audio_metadata['audio_path']}")
    print(
        f"[VERIFIED] Sample Rate: {info.samplerate} Hz | "
        f"Channels: {info.channels} | Format: {info.subtype} | "
        f"Duration: {audio_metadata['duration_seconds']} s"
    )
    return audio_metadata


if __name__ == "__main__":
    # Test Step 2 on the sample video downloaded in Step 1
    sample_video = "data/raw/test_video.mp4"
    if Path(sample_video).exists():
        extract_audio(sample_video, output_dir="data/processed", video_id="test_video")
    else:
        print(f"[ERROR] Sample video not found at {sample_video}. Run Step 1 first.")