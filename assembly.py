"""
pipelines/assembly.py
======================
STAGE 05: Assembly

Places every synthesized TTS segment at its original timestamp, mixes in
the accompaniment (background music/noise) track, normalizes loudness,
and muxes the final dubbed audio back into the original video.

Output:
    workspace/05_assembly/dubbed_audio.wav
    workspace/05_assembly/dubbed_video.mp4
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from utils.audio_utils import mix_audio_tracks, normalize_loudness, get_audio_duration
from utils.config_loader import PipelineConfig
from utils.file_utils import ensure_dir, load_json, write_checkpoint, checkpoint_exists, stage_output_exists
from utils.logger import get_logger, StageTimer
from utils.video_utils import mux_audio_with_video, validate_media_file

logger = get_logger(__name__)

STAGE_NAME = "05_assembly"


class AssemblyError(RuntimeError):
    pass


def run(
    cfg: PipelineConfig,
    manifest_path: str | Path,
    accompaniment_path: str | Path,
    original_video_path: str | Path,
) -> dict[str, Path]:
    """
    Assemble the final dubbed audio track and dubbed video file.

    Returns:
        {"dubbed_audio": Path, "dubbed_video": Path}
    """
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    dubbed_audio_path = out_dir / "dubbed_audio.wav"
    dubbed_video_path = out_dir / "dubbed_video.mp4"

    if (
        cfg.resume
        and checkpoint_exists(cfg.workspace_dir, STAGE_NAME)
        and stage_output_exists(dubbed_video_path)
    ):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return {"dubbed_audio": dubbed_audio_path, "dubbed_video": dubbed_video_path}

    with StageTimer(STAGE_NAME, logger):
        validate_media_file(original_video_path)

        manifest = load_json(manifest_path)
        if not manifest:
            raise AssemblyError("TTS manifest is empty; nothing to assemble.")

        video_duration = get_audio_duration(original_video_path)
        _build_dubbed_audio(manifest, accompaniment_path, video_duration, dubbed_audio_path, cfg.target_lufs)

        mux_audio_with_video(original_video_path, dubbed_audio_path, dubbed_video_path)

        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return {"dubbed_audio": dubbed_audio_path, "dubbed_video": dubbed_video_path}


def _build_dubbed_audio(
    manifest: list[dict[str, Any]],
    accompaniment_path: str | Path,
    total_duration: float,
    output_path: Path,
    target_lufs: float,
) -> None:
    # Determine a common sample rate from the accompaniment track (it's the
    # longest-running reference signal) and resample TTS clips to match.
    accompaniment, acc_sr = sf.read(str(accompaniment_path))
    if accompaniment.ndim > 1:
        accompaniment = np.mean(accompaniment, axis=1)  # downmix to mono for simple overlay

    tracks: list[tuple[np.ndarray, float]] = [(accompaniment, 0.0)]

    for seg in manifest:
        audio, sr = sf.read(seg["audio_path"])
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != acc_sr:
            audio = _resample(audio, sr, acc_sr)
        tracks.append((audio, seg["start"]))

    mixed = mix_audio_tracks(tracks, total_duration, acc_sr)

    tmp_path = output_path.with_suffix(".premix.wav")
    sf.write(str(tmp_path), mixed, acc_sr)
    normalize_loudness(tmp_path, output_path, target_lufs=target_lufs)
    tmp_path.unlink(missing_ok=True)

    logger.info(f"Assembled dubbed audio: {output_path} ({len(manifest)} segments mixed)")


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import librosa

    return librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)
