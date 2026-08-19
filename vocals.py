"""
pipelines/vocals.py
====================
STAGE 00: Vocal Extraction

Extracts the audio track from the input video with FFmpeg, then runs
Demucs (HDemucs / htdemucs) source separation to isolate vocals from
music and background noise.

Output:
    workspace/00_vocals/vocals.wav
    workspace/00_vocals/accompaniment.wav
"""

from __future__ import annotations

from pathlib import Path

from utils.audio_utils import extract_audio, check_ffmpeg_available
from utils.config_loader import PipelineConfig
from utils.file_utils import (
    ensure_dir,
    check_disk_space,
    write_checkpoint,
    checkpoint_exists,
    stage_output_exists,
    retry,
)
from utils.logger import get_logger, StageTimer, log_resource_usage

logger = get_logger(__name__)

STAGE_NAME = "00_vocals"


class VocalExtractionError(RuntimeError):
    pass


def run(cfg: PipelineConfig, video_path: str | Path) -> dict[str, Path]:
    """
    Run the full vocal-extraction stage.

    Returns:
        {"vocals": Path, "accompaniment": Path}
    """
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    vocals_path = out_dir / "vocals.wav"
    accompaniment_path = out_dir / "accompaniment.wav"

    if cfg.resume and checkpoint_exists(cfg.workspace_dir, STAGE_NAME) and stage_output_exists(vocals_path):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return {"vocals": vocals_path, "accompaniment": accompaniment_path}

    with StageTimer(STAGE_NAME, logger):
        check_ffmpeg_available()
        check_disk_space(out_dir, required_gb=1.0)

        raw_audio_path = out_dir / "_extracted_raw.wav"
        extract_audio(video_path, raw_audio_path, sample_rate=44100)
        log_resource_usage(logger)

        device = cfg.resolve_device()
        logger.info(f"Running Demucs source separation on device={device}")
        _run_demucs_separation(raw_audio_path, out_dir, device)

        if not vocals_path.exists() or not accompaniment_path.exists():
            raise VocalExtractionError(
                "Demucs did not produce expected vocals/accompaniment files."
            )

        if not cfg.keep_intermediate_files:
            raw_audio_path.unlink(missing_ok=True)

        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return {"vocals": vocals_path, "accompaniment": accompaniment_path}


@retry(times=2, delay_seconds=3.0)
def _run_demucs_separation(raw_audio_path: Path, out_dir: Path, device: str) -> None:
    """
    Use the `demucs` Python API (htdemucs model) to separate vocals from
    the rest of the mix. Falls back to CPU automatically if CUDA is
    requested but unavailable at call time.
    """
    try:
        import torch
        import torchaudio
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
    except ImportError as exc:
        raise VocalExtractionError(
            "Demucs is not installed. Run: pip install demucs"
        ) from exc

    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available; falling back to CPU for Demucs.")
        device = "cpu"

    model = get_model("htdemucs")
    model.to(device)
    model.eval()

    wav, sr = torchaudio.load(str(raw_audio_path))
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)  # htdemucs expects stereo

    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, progress=True)[0]

    # htdemucs source order: drums, bass, other, vocals
    source_names = model.sources
    vocals_idx = source_names.index("vocals")
    vocals = sources[vocals_idx]
    accompaniment = sum(sources[i] for i in range(len(source_names)) if i != vocals_idx)

    torchaudio.save(str(out_dir / "vocals.wav"), vocals.cpu(), model.samplerate)
    torchaudio.save(str(out_dir / "accompaniment.wav"), accompaniment.cpu(), model.samplerate)
