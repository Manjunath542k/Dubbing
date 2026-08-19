"""
config_loader.py
=================
Loads and validates the pipeline's YAML configuration file into a
strongly-typed, dot-accessible object. Centralizing config access here
means every pipeline stage reads settings the same way, with the same
defaults and the same validation rules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class ConfigError(Exception):
    """Raised when the configuration file is missing, malformed, or invalid."""


@dataclass
class PipelineConfig:
    """Strongly-typed representation of config.yaml."""

    input_video: str = "input.mp4"
    source_language: str = "auto"
    target_language: str = "ta"

    asr_model: str = "large-v3"
    translation_model: str = "nllb"
    tts_model: str = "xtts"

    use_voice_cloning: bool = True
    batch_size: int = 16
    device: str = "cuda"  # "cuda" | "cpu" | "auto"

    keep_intermediate_files: bool = True

    workspace_dir: str = "workspace"
    models_dir: str = "models"

    # Diarization tuning
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None

    # Resume / checkpointing
    resume: bool = True

    # Loudness target for final mix (LUFS)
    target_lufs: float = -20.0

    extra: Dict[str, Any] = field(default_factory=dict)

    def resolve_device(self) -> str:
        """Resolve 'auto'/'cuda' requests against actual hardware availability."""
        if self.device == "cpu":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def workspace_path(self, *parts: str) -> Path:
        return Path(self.workspace_dir).joinpath(*parts)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


_KNOWN_FIELDS = set(PipelineConfig.__dataclass_fields__.keys()) - {"extra"}


def load_config(path: str | os.PathLike = "config/config.yaml") -> PipelineConfig:
    """
    Load configuration from a YAML file, falling back to defaults for any
    missing keys. Unknown keys are preserved under `.extra` rather than
    raising, so the config file can be extended without code changes.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(
            f"Config file not found at '{config_path}'. "
            "Copy config/config.yaml.example or create one from the README."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        try:
            raw: Dict[str, Any] = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML config: {exc}") from exc

    known_kwargs = {k: v for k, v in raw.items() if k in _KNOWN_FIELDS}
    extra = {k: v for k, v in raw.items() if k not in _KNOWN_FIELDS}

    cfg = PipelineConfig(**known_kwargs, extra=extra)
    _validate(cfg)
    return cfg


def _validate(cfg: PipelineConfig) -> None:
    supported_targets = {
        "hi", "ta", "te", "kn", "ml", "es", "fr", "de", "ar", "ja", "zh", "ko", "en",
    }
    if cfg.target_language not in supported_targets:
        raise ConfigError(
            f"Unsupported target_language '{cfg.target_language}'. "
            f"Supported: {sorted(supported_targets)}"
        )

    supported_asr = {"tiny", "base", "small", "medium", "large-v3"}
    if cfg.asr_model not in supported_asr:
        raise ConfigError(f"Unsupported asr_model '{cfg.asr_model}'. Supported: {sorted(supported_asr)}")

    supported_translation = {"nllb", "seamless", "m2m100", "marian"}
    if cfg.translation_model not in supported_translation:
        raise ConfigError(
            f"Unsupported translation_model '{cfg.translation_model}'. "
            f"Supported: {sorted(supported_translation)}"
        )

    supported_tts = {"xtts", "melotts", "piper", "bark"}
    if cfg.tts_model not in supported_tts:
        raise ConfigError(f"Unsupported tts_model '{cfg.tts_model}'. Supported: {sorted(supported_tts)}")

    if cfg.batch_size < 1:
        raise ConfigError("batch_size must be >= 1")

    if cfg.device not in {"cuda", "cpu", "auto"}:
        raise ConfigError("device must be one of: cuda, cpu, auto")
