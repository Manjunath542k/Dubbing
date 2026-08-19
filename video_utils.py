"""
video_utils.py
==============
FFmpeg-based helpers for combining the final dubbed audio track with the
original video, and for validating that input media files are readable.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


class CorruptMediaError(RuntimeError):
    pass


def validate_media_file(path: str | Path) -> None:
    """Probe a media file with ffprobe to catch corrupt/unreadable inputs early."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input media not found: {path}")
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found on PATH (ships with FFmpeg).")

    cmd = ["ffprobe", "-v", "error", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CorruptMediaError(f"Input file appears corrupt or unreadable: {path}\n{result.stderr}")


def mux_audio_with_video(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    copy_video_codec: bool = True,
) -> Path:
    """
    Replace the audio track of `video_path` with `audio_path`, writing the
    result to `output_path`. Video stream is copied (no re-encode) by
    default for speed; falls back to re-encoding if the container/codec
    combination rejects a stream copy.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest",
    ]
    codec_args = ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"] if copy_video_codec else \
                 ["-c:v", "libx264", "-preset", "medium", "-c:a", "aac", "-b:a", "192k"]

    cmd = base_cmd + codec_args + [str(output_path)]
    logger.info(f"Muxing dubbed audio into video: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0 and copy_video_codec:
        logger.warning("Stream copy mux failed, retrying with video re-encode.")
        return mux_audio_with_video(video_path, audio_path, output_path, copy_video_codec=False)

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg mux failed:\n{result.stderr[-2000:]}")

    return output_path
