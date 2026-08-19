#!/usr/bin/env python3
"""
main.py
=======
CLI entry point for the automatic multilingual video dubbing pipeline.

Orchestrates the six stages in order:

    00_vocals -> 01_asr -> 01b_diarization -> 03_translation -> 04_tts -> 05_assembly

Usage:
    python main.py --config config/config.yaml
    python main.py --config config/config.yaml --video my_video.mp4 --target-lang ta
    python main.py --config config/config.yaml --resume
    python main.py --config config/config.yaml --stage tts   # run a single stage
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from utils.config_loader import load_config, ConfigError, PipelineConfig
from utils.file_utils import check_disk_space, InsufficientDiskSpaceError
from utils.logger import get_logger, setup_logging
from utils.video_utils import validate_media_file, CorruptMediaError
from utils.audio_utils import check_ffmpeg_available, FFmpegNotFoundError

from pipelines import vocals, asr, diarization, translation, tts, assembly

logger = get_logger("main")

STAGE_ORDER = ["vocals", "asr", "diarization", "translation", "tts", "assembly"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automatic multilingual video dubbing pipeline")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--video", default=None, help="Override input_video from config")
    parser.add_argument("--target-lang", default=None, help="Override target_language from config")
    parser.add_argument(
        "--stage",
        choices=STAGE_ORDER,
        default=None,
        help="Run a single stage only (requires prior stage outputs to already exist in workspace/)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from last successful checkpoint")
    parser.add_argument("--no-resume", action="store_true", help="Force re-run all stages, ignoring checkpoints")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def apply_overrides(cfg: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    if args.video:
        cfg.input_video = args.video
    if args.target_lang:
        cfg.target_language = args.target_lang
    if args.resume:
        cfg.resume = True
    if args.no_resume:
        cfg.resume = False
    return cfg


def preflight_checks(cfg: PipelineConfig) -> None:
    """Fail fast on missing FFmpeg, missing/corrupt input, or low disk space."""
    check_ffmpeg_available()

    video_path = Path(cfg.input_video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    validate_media_file(video_path)

    check_disk_space(cfg.workspace_dir, required_gb=3.0)
    logger.info("Preflight checks passed: FFmpeg found, input media valid, sufficient disk space.")


def run_pipeline(cfg: PipelineConfig, only_stage: str | None = None) -> Path:
    """Run all stages (or a single stage) and return the final dubbed video path."""
    video_path = Path(cfg.input_video)

    vocals_out = cfg.workspace_path("00_vocals", "vocals.wav")
    accompaniment_out = cfg.workspace_path("00_vocals", "accompaniment.wav")
    transcript_out = cfg.workspace_path("01_asr", "transcript.json")
    segments_out = cfg.workspace_path("01b_diarization", "segments.json")
    translated_out = cfg.workspace_path("03_translation", "translated.json")
    manifest_out = cfg.workspace_path("04_tts", "manifest.json")

    def should_run(stage: str) -> bool:
        return only_stage is None or only_stage == stage

    if should_run("vocals"):
        result = vocals.run(cfg, video_path)
        vocals_out, accompaniment_out = result["vocals"], result["accompaniment"]

    if should_run("asr"):
        transcript_out = asr.run(cfg, vocals_out)

    if should_run("diarization"):
        segments_out = diarization.run(cfg, vocals_out, transcript_out)

    if should_run("translation"):
        translated_out = translation.run(cfg, segments_out)

    if should_run("tts"):
        manifest_out = tts.run(cfg, translated_out, vocals_out)

    dubbed_video_path = cfg.workspace_path("05_assembly", "dubbed_video.mp4")
    if should_run("assembly"):
        result = assembly.run(cfg, manifest_out, accompaniment_out, video_path)
        dubbed_video_path = result["dubbed_video"]

    return dubbed_video_path


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)

    try:
        cfg = load_config(args.config)
        cfg = apply_overrides(cfg, args)
    except ConfigError as exc:
        logger.error(f"Configuration error: {exc}")
        return 1

    logger.info(
        f"Loaded config: input='{cfg.input_video}', target_lang='{cfg.target_language}', "
        f"asr='{cfg.asr_model}', translation='{cfg.translation_model}', tts='{cfg.tts_model}', "
        f"device='{cfg.resolve_device()}'"
    )

    try:
        preflight_checks(cfg)
    except (FFmpegNotFoundError, FileNotFoundError, CorruptMediaError, InsufficientDiskSpaceError) as exc:
        logger.error(f"Preflight check failed: {exc}")
        return 1

    try:
        dubbed_video = run_pipeline(cfg, only_stage=args.stage)
    except Exception as exc:
        logger.error(f"Pipeline failed: {exc}")
        logger.debug(traceback.format_exc())
        logger.error(
            "Tip: re-run with --resume to continue from the last completed stage "
            "once the underlying issue is fixed."
        )
        return 1

    logger.info(f"[bold green]Done![/] Dubbed video written to: {dubbed_video}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
