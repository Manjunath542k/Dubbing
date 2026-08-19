"""
pipelines/tts.py
=================
STAGE 04: Text-to-Speech (+ duration matching)

Synthesizes speech for each translated segment, one voice per speaker.
Model preference order:

    1. XTTS-v2    (coqui-tts, supports zero-shot voice cloning)
    2. MeloTTS
    3. Piper
    4. Bark

When `use_voice_cloning` is enabled, a short reference clip is extracted
per speaker from the original vocals track (using diarization timestamps)
and passed as the XTTS speaker-reference so dubbed voices resemble the
original speakers.

After synthesis, each segment is time-stretched (pitch-preserved) to fit
its original timing window (see utils.audio_utils.time_stretch_to_duration).

Output:
    workspace/04_tts/speaker_XX/seg_NNN.wav
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import soundfile as sf

from utils.audio_utils import get_audio_duration, time_stretch_to_duration
from utils.config_loader import PipelineConfig
from utils.file_utils import ensure_dir, save_json, load_json, write_checkpoint, checkpoint_exists, stage_output_exists
from utils.logger import get_logger, StageTimer, log_resource_usage

logger = get_logger(__name__)

STAGE_NAME = "04_tts"


class TTSError(RuntimeError):
    pass


def run(
    cfg: PipelineConfig,
    translated_path: str | Path,
    vocals_path: str | Path,
) -> Path:
    """
    Synthesize dubbed speech for every segment and return a manifest JSON
    path describing where each generated (and duration-matched) clip lives.
    """
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    manifest_path = out_dir / "manifest.json"

    if cfg.resume and checkpoint_exists(cfg.workspace_dir, STAGE_NAME) and stage_output_exists(manifest_path):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return manifest_path

    with StageTimer(STAGE_NAME, logger):
        segments = load_json(translated_path)
        engine = _load_tts_engine(cfg)

        speaker_refs: dict[str, Path] = {}
        if cfg.use_voice_cloning:
            speaker_refs = _extract_speaker_reference_clips(cfg, segments, vocals_path, out_dir)

        manifest = _synthesize_all(cfg, segments, engine, speaker_refs, out_dir)
        save_json(manifest, manifest_path)
        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return manifest_path


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

class _TTSEngine:
    supports_cloning = False

    def synth(self, text: str, language: str, out_path: Path, speaker_ref: Path | None) -> None:
        raise NotImplementedError


class _XTTSEngine(_TTSEngine):
    supports_cloning = True

    def __init__(self, cfg: PipelineConfig):
        from TTS.api import TTS

        self.device = cfg.resolve_device()
        logger.info(f"Loading XTTS-v2 on {self.device}")
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)

    def synth(self, text: str, language: str, out_path: Path, speaker_ref: Path | None) -> None:
        kwargs: dict[str, Any] = {"text": text, "language": language, "file_path": str(out_path)}
        if speaker_ref is not None:
            kwargs["speaker_wav"] = str(speaker_ref)
        else:
            kwargs["speaker"] = self.tts.speakers[0] if getattr(self.tts, "speakers", None) else None
        self.tts.tts_to_file(**kwargs)


class _MeloTTSEngine(_TTSEngine):
    supports_cloning = False

    def __init__(self, cfg: PipelineConfig):
        from melo.api import TTS as MeloTTS

        self.device = cfg.resolve_device()
        # MeloTTS ships per-language checkpoints; language chosen at synth time.
        self._models: dict[str, Any] = {}
        self._MeloTTS = MeloTTS

    def _get_model(self, language: str):
        if language not in self._models:
            self._models[language] = self._MeloTTS(language=language.upper(), device=self.device)
        return self._models[language]

    def synth(self, text: str, language: str, out_path: Path, speaker_ref: Path | None) -> None:
        model = self._get_model(language)
        speaker_ids = model.hps.data.spk2id
        default_speaker = next(iter(speaker_ids.values()))
        model.tts_to_file(text, default_speaker, str(out_path))


class _PiperEngine(_TTSEngine):
    supports_cloning = False

    def __init__(self, cfg: PipelineConfig):
        import piper  # noqa: F401  (import check only; CLI invoked per-call)

        self.models_dir = Path(cfg.models_dir) / "piper"

    def synth(self, text: str, language: str, out_path: Path, speaker_ref: Path | None) -> None:
        import subprocess

        model_path = self.models_dir / f"{language}.onnx"
        if not model_path.exists():
            raise TTSError(
                f"Piper voice model for '{language}' not found at {model_path}. "
                "Download from https://github.com/rhasspy/piper/releases"
            )
        cmd = ["piper", "--model", str(model_path), "--output_file", str(out_path)]
        subprocess.run(cmd, input=text.encode("utf-8"), check=True)


class _BarkEngine(_TTSEngine):
    supports_cloning = True

    def __init__(self, cfg: PipelineConfig):
        from bark import generate_audio, preload_models

        self.device = cfg.resolve_device()
        preload_models()
        self._generate_audio = generate_audio

    def synth(self, text: str, language: str, out_path: Path, speaker_ref: Path | None) -> None:
        audio_array = self._generate_audio(text)
        sf.write(str(out_path), audio_array, 24000)


def _load_tts_engine(cfg: PipelineConfig) -> _TTSEngine:
    order = [cfg.tts_model, "xtts", "melotts", "piper", "bark"]
    seen = set()
    last_exc: Exception | None = None

    for backend in order:
        if backend in seen:
            continue
        seen.add(backend)
        try:
            if backend == "xtts":
                return _XTTSEngine(cfg)
            if backend == "melotts":
                return _MeloTTSEngine(cfg)
            if backend == "piper":
                return _PiperEngine(cfg)
            if backend == "bark":
                return _BarkEngine(cfg)
        except Exception as exc:
            logger.warning(f"TTS backend '{backend}' unavailable ({exc}); trying next.")
            last_exc = exc
            continue

    raise TTSError(f"No TTS backend could be loaded. Last error: {last_exc}")


# ---------------------------------------------------------------------------
# Voice-cloning reference clips
# ---------------------------------------------------------------------------

def _extract_speaker_reference_clips(
    cfg: PipelineConfig,
    segments: list[dict[str, Any]],
    vocals_path: str | Path,
    out_dir: Path,
) -> dict[str, Path]:
    """
    For each speaker, cut a representative reference clip (their longest
    segment, up to 12s) from the original vocals track for XTTS/Bark
    zero-shot voice cloning.
    """
    import soundfile as sf

    audio, sr = sf.read(str(vocals_path))

    best_seg_per_speaker: dict[str, dict[str, Any]] = {}
    for seg in segments:
        spk = seg["speaker"]
        duration = seg["end"] - seg["start"]
        if spk not in best_seg_per_speaker or duration > (
            best_seg_per_speaker[spk]["end"] - best_seg_per_speaker[spk]["start"]
        ):
            best_seg_per_speaker[spk] = seg

    refs_dir = ensure_dir(out_dir / "_speaker_refs")
    refs: dict[str, Path] = {}
    for spk, seg in best_seg_per_speaker.items():
        start_sample = int(seg["start"] * sr)
        end_sample = min(int(seg["start"] * sr) + int(min(12.0, seg["end"] - seg["start"]) * sr), len(audio))
        clip = audio[start_sample:end_sample]
        ref_path = refs_dir / f"{spk}.wav"
        sf.write(str(ref_path), clip, sr)
        refs[spk] = ref_path
        logger.debug(f"Speaker reference clip for {spk}: {ref_path} ({(end_sample - start_sample) / sr:.1f}s)")

    return refs


# ---------------------------------------------------------------------------
# Synthesis loop
# ---------------------------------------------------------------------------

def _synthesize_all(
    cfg: PipelineConfig,
    segments: list[dict[str, Any]],
    engine: _TTSEngine,
    speaker_refs: dict[str, Path],
    out_dir: Path,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    log_resource_usage(logger)

    for idx, seg in enumerate(segments, start=1):
        speaker = seg["speaker"]
        text = seg["translated"].strip()
        if not text:
            logger.warning(f"Segment {idx} has empty translated text; skipping synthesis.")
            continue

        speaker_dir = ensure_dir(out_dir / speaker.lower())
        raw_path = speaker_dir / f"seg_{idx:03d}_raw.wav"
        final_path = speaker_dir / f"seg_{idx:03d}.wav"

        speaker_ref = speaker_refs.get(speaker) if engine.supports_cloning else None

        try:
            engine.synth(text, cfg.target_language, raw_path, speaker_ref)
        except Exception as exc:
            logger.error(f"TTS synthesis failed for segment {idx} ({speaker}): {exc}")
            continue

        original_duration = seg["end"] - seg["start"]
        generated_duration = get_audio_duration(raw_path)

        if generated_duration > 0 and original_duration > 0:
            time_stretch_to_duration(raw_path, final_path, original_duration)
        else:
            final_path = raw_path  # nothing to stretch; use as-is

        manifest.append(
            {
                "speaker": speaker,
                "start": seg["start"],
                "end": seg["end"],
                "text": text,
                "audio_path": str(final_path),
            }
        )
        logger.info(f"Synthesized segment {idx}/{len(segments)} ({speaker})")

    return manifest
