"""
audio_utils.py
==============
Low-level audio helpers used across stages: FFmpeg-based extraction,
duration-matching (time-stretch/speed-up while preserving pitch), and
loudness normalization for the final mix.

Time-stretching prefers `pyrubberband` (best quality, preserves pitch and
naturalness) and falls back to `librosa.effects.time_stretch` if
rubberband's CLI binary isn't installed on the host.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


class FFmpegNotFoundError(RuntimeError):
    pass


def check_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise FFmpegNotFoundError(
            "FFmpeg was not found on PATH. Install it: "
            "Linux: `apt install ffmpeg` | macOS: `brew install ffmpeg` | "
            "Windows: https://ffmpeg.org/download.html"
        )


def extract_audio(video_path: str | Path, output_wav: str | Path, sample_rate: int = 16000) -> Path:
    """Extract mono PCM audio from a video file using FFmpeg."""
    check_ffmpeg_available()
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(output_wav),
    ]
    logger.info(f"Extracting audio: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr[-2000:]}")
    return output_wav


def get_audio_duration(path: str | Path) -> float:
    """Return duration in seconds using ffprobe."""
    if shutil.which("ffprobe") is None:
        raise FFmpegNotFoundError("ffprobe not found on PATH (ships with FFmpeg).")
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    return float(result.stdout.strip())


def time_stretch_to_duration(
    input_wav: str | Path,
    output_wav: str | Path,
    target_duration: float,
    sample_rate: int = 24000,
) -> Path:
    """
    Stretch or compress `input_wav` so its duration matches `target_duration`,
    preserving pitch. Implements the required logic:

        if generated_duration > original_duration: speed_up_audio()
        if generated_duration < original_duration: stretch_audio()
    """
    import soundfile as sf

    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(str(input_wav))
    current_duration = len(audio) / sr
    if current_duration <= 0:
        raise ValueError(f"Zero-length audio: {input_wav}")

    rate = current_duration / target_duration  # >1 => speed up, <1 => slow down
    rate = float(np.clip(rate, 0.5, 2.0))  # guard against extreme, unnatural stretch

    stretched = _stretch_preserving_pitch(audio, sr, rate)
    sf.write(str(output_wav), stretched, sr)
    logger.debug(
        f"Time-stretched {input_wav.name if isinstance(input_wav, Path) else input_wav} "
        f"({current_duration:.2f}s -> target {target_duration:.2f}s, rate={rate:.3f})"
    )
    return output_wav


def _stretch_preserving_pitch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """Try pyrubberband first (higher quality), fall back to librosa."""
    try:
        import pyrubberband as pyrb

        return pyrb.time_stretch(audio, sr, rate)
    except Exception as exc:  # binary missing, or any runtime failure
        logger.warning(f"pyrubberband unavailable ({exc}); falling back to librosa.")
        import librosa

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return librosa.effects.time_stretch(audio.astype(np.float32), rate=rate)


def normalize_loudness(input_wav: str | Path, output_wav: str | Path, target_lufs: float = -20.0) -> Path:
    """Normalize integrated loudness to `target_lufs` LUFS using pyloudnorm."""
    import soundfile as sf
    import pyloudnorm as pyln

    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(str(input_wav))
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    normalized = pyln.normalize.loudness(audio, loudness, target_lufs)
    # Guard against clipping after gain adjustment.
    peak = np.max(np.abs(normalized)) if normalized.size else 0.0
    if peak > 1.0:
        normalized = normalized / peak
    sf.write(str(output_wav), normalized, sr)
    return output_wav


def mix_audio_tracks(
    tracks: list[tuple[np.ndarray, float]],
    total_duration: float,
    sample_rate: int,
) -> np.ndarray:
    """
    Overlay multiple (audio, start_time_seconds) tracks onto a single
    silent buffer of `total_duration` seconds. Used to place TTS segments
    at their timestamps and to mix in the accompaniment track.
    """
    total_samples = int(total_duration * sample_rate) + sample_rate  # 1s safety pad
    mix = np.zeros(total_samples, dtype=np.float32)

    for audio, start_time in tracks:
        start_sample = int(start_time * sample_rate)
        end_sample = start_sample + len(audio)
        if end_sample > len(mix):
            pad = end_sample - len(mix)
            mix = np.pad(mix, (0, pad))
        mix[start_sample:end_sample] += audio.astype(np.float32)

    peak = np.max(np.abs(mix)) if mix.size else 0.0
    if peak > 1.0:
        mix = mix / peak
    return mix
