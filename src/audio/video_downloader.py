"""
Step 1: Video Downloader module (re-exported under src.audio for pipeline compatibility).
"""

from src.downloader.video_downloader import download_video

__all__ = ["download_video"]
