"""
pipelines/diarization.py
=========================
STAGE 01b: Speaker Diarization

Runs pyannote.audio's speaker-diarization pipeline on vocals.wav, then
merges the resulting speaker turns with the ASR transcript so every
transcript segment is tagged with a speaker label.

Output:
    workspace/01b_diarization/segments.json
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from utils.config_loader import PipelineConfig
from utils.file_utils import (
    ensure_dir,
    save_json,
    load_json,
    write_checkpoint,
    checkpoint_exists,
    stage_output_exists,
)
from utils.logger import get_logger, StageTimer, log_resource_usage

logger = get_logger(__name__)

STAGE_NAME = "01b_diarization"


class DiarizationError(RuntimeError):
    pass


def run(cfg: PipelineConfig, vocals_path: str | Path, transcript_path: str | Path) -> Path:
    """
    Diarize `vocals_path` and merge speaker turns into the ASR transcript.

    Returns the path to segments.json.
    """
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    segments_path = out_dir / "segments.json"

    if cfg.resume and checkpoint_exists(cfg.workspace_dir, STAGE_NAME) and stage_output_exists(segments_path):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return segments_path

    with StageTimer(STAGE_NAME, logger):
        transcript = load_json(transcript_path)
        turns = _diarize(cfg, vocals_path)

        if not turns:
            logger.warning("Diarization returned no speaker turns; assigning single default speaker.")
            merged = [
                {
                    "speaker": "SPEAKER_00",
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                }
                for seg in transcript
            ]
        else:
            merged = _merge_transcript_with_speakers(transcript, turns)

        save_json(merged, segments_path)
        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return segments_path


def _diarize(cfg: PipelineConfig, vocals_path: str | Path) -> list[dict[str, Any]]:
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DiarizationError(
            "pyannote.audio is not installed. Run: pip install pyannote.audio"
        ) from exc

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        logger.warning(
            "HF_TOKEN environment variable not set. pyannote's pretrained pipeline "
            "requires a HuggingFace token with access to "
            "'pyannote/speaker-diarization-3.1'. See README for setup."
        )

    device = cfg.resolve_device()
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=hf_token
        )
    except Exception as exc:
        raise DiarizationError(f"Failed to load pyannote diarization pipeline: {exc}") from exc

    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    log_resource_usage(logger)
    diarization = pipeline(
        str(vocals_path),
        min_speakers=cfg.min_speakers,
        max_speakers=cfg.max_speakers,
    )

    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    return turns


def _merge_transcript_with_speakers(
    transcript: list[dict[str, Any]], turns: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Assign each ASR segment the speaker whose diarization turn has the
    greatest temporal overlap with that segment.
    """
    merged = []
    for seg in transcript:
        seg_start, seg_end = seg["start"], seg["end"]
        best_speaker = "SPEAKER_00"
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg_end, turn["end"]) - max(seg_start, turn["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]

        merged.append(
            {
                "speaker": best_speaker,
                "start": seg_start,
                "end": seg_end,
                "text": seg["text"],
            }
        )
    return merged
