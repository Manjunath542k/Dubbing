"""
pipelines/asr.py
=================
STAGE 01: Automatic Speech Recognition

Transcribes workspace/00_vocals/vocals.wav using faster-whisper
(CTranslate2 backend), producing segment-level and word-level timestamps
plus automatic language detection.

Output:
    workspace/01_asr/transcript.json
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.config_loader import PipelineConfig
from utils.file_utils import ensure_dir, save_json, write_checkpoint, checkpoint_exists, stage_output_exists
from utils.logger import get_logger, StageTimer, log_resource_usage

logger = get_logger(__name__)

STAGE_NAME = "01_asr"


class ASRError(RuntimeError):
    pass


def run(cfg: PipelineConfig, vocals_path: str | Path) -> Path:
    """
    Transcribe `vocals_path` and write workspace/01_asr/transcript.json.

    Returns the path to transcript.json.
    """
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    transcript_path = out_dir / "transcript.json"

    if cfg.resume and checkpoint_exists(cfg.workspace_dir, STAGE_NAME) and stage_output_exists(transcript_path):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return transcript_path

    with StageTimer(STAGE_NAME, logger):
        segments = _transcribe(cfg, vocals_path)

        if not segments:
            logger.warning("ASR produced zero segments — vocals track may be silent.")

        save_json(segments, transcript_path)
        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return transcript_path


def _transcribe(cfg: PipelineConfig, vocals_path: str | Path) -> list[dict[str, Any]]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ASRError("faster-whisper is not installed. Run: pip install faster-whisper") from exc

    device = cfg.resolve_device()
    compute_type = "float16" if device == "cuda" else "int8"

    logger.info(f"Loading faster-whisper model='{cfg.asr_model}' device={device} compute_type={compute_type}")
    try:
        model = WhisperModel(cfg.asr_model, device=device, compute_type=compute_type)
    except Exception as exc:
        if device == "cuda":
            logger.warning(f"CUDA load failed ({exc}); retrying ASR on CPU.")
            model = WhisperModel(cfg.asr_model, device="cpu", compute_type="int8")
        else:
            raise ASRError(f"Failed to load Whisper model '{cfg.asr_model}': {exc}") from exc

    language = None if cfg.source_language == "auto" else cfg.source_language

    log_resource_usage(logger)
    segments_iter, info = model.transcribe(
        str(vocals_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,  # skip silent/non-speech regions
        beam_size=5,
    )

    detected_language = info.language
    logger.info(f"Detected language: {detected_language} (p={info.language_probability:.2f})")

    results: list[dict[str, Any]] = []
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        entry: dict[str, Any] = {
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": text,
            "language": detected_language,
        }
        if seg.words:
            entry["words"] = [
                {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word}
                for w in seg.words
            ]
        results.append(entry)

    return results
