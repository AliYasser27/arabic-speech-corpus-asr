"""
Step 3B: Spectrogram & Region Overlay Visualization Module.
Generates a Log-Mel Spectrogram in the frequency domain and overlays
classified regions (speech, music, silence, mixed) with vertical boundary lines
for clear visual alignment.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


REGION_COLORS = {
    "speech": "#2ecc71",   # Green
    "mixed": "#f39c12",    # Orange
    "music": "#3498db",    # Blue
    "silence": "#95a5a6",  # Gray
}


def plot_spectrogram_with_regions(
    audio_path: str,
    regions: Optional[List[Dict[str, Any]]] = None,
    output_image_path: str = "data/processed/test_video_spectrogram.png",
    max_duration_sec: float = 30.0,
) -> str:
    """
    Generate and save a spectrogram figure with aligned region overlays and boundary lines.
    """
    wav_path = Path(audio_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    y, sr = librosa.load(str(wav_path), sr=16000, mono=True, duration=max_duration_sec)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    fig, (ax_reg, ax_spec) = plt.subplots(
        2, 1, figsize=(14, 6), gridspec_kw={"height_ratios": [1, 5]}, sharex=True
    )

    plotted_duration = len(y) / sr
    ax_reg.set_xlim(0, plotted_duration)
    ax_reg.set_yticks([])
    ax_reg.set_ylabel("Region", fontweight="bold")
    ax_reg.set_title(
        f"Audio Region Classification & Log-Mel Spectrogram (First {plotted_duration:.0f}s)",
        fontweight="bold",
        pad=28,
    )

    # Place legend cleanly ABOVE the top strip so it never covers any region
    legend_handles = [
        mpatches.Patch(color=color, label=label.capitalize())
        for label, color in REGION_COLORS.items()
    ]
    ax_reg.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
    )

    img = librosa.display.specshow(
        mel_spec_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel", ax=ax_spec, cmap="magma"
    )
    ax_spec.set_xlim(0, plotted_duration)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Time (seconds)")

    if regions:
        for reg in regions:
            if reg["start"] >= plotted_duration:
                break
            r_start = reg["start"]
            r_end = min(reg["end"], plotted_duration)
            color = REGION_COLORS.get(reg["label"], "#bdc3c7")
            ax_reg.axvspan(r_start, r_end, color=color, alpha=0.9)

            # Draw vertical boundary lines across BOTH plots to visually connect them
            if r_start > 0:
                ax_reg.axvline(r_start, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
                ax_spec.axvline(r_start, color="cyan", linestyle="--", linewidth=0.9, alpha=0.75)

    fig.colorbar(img, ax=[ax_reg, ax_spec], format="%+2.0f dB", pad=0.015)

    out_img = Path(output_image_path)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_img), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[SUCCESS] Spectrogram saved to: {out_img.as_posix()}")
    return str(out_img.as_posix())


# Alias for pipeline compatibility
plot_aligned_spectrogram = plot_spectrogram_with_regions


if __name__ == "__main__":
    sample_wav = "data/processed/test_video.wav"
    sample_regions_file = "data/processed/test_video_regions.json"
    if Path(sample_wav).exists():
        regs = None
        if Path(sample_regions_file).exists():
            with open(sample_regions_file, "r", encoding="utf-8") as f:
                regs = json.load(f)
        plot_spectrogram_with_regions(
            sample_wav,
            regions=regs,
            output_image_path="data/processed/test_video_spectrogram.png",
            max_duration_sec=30.0,
        )
    else:
        print(f"[ERROR] Sample WAV not found at {sample_wav}.")