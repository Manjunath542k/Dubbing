"""
pipelines/translation.py
=========================
STAGE 03: Translation

Translates each diarized transcript segment into the configured target
language using open-source MT models. Model preference order:

    1. NLLB-200        (facebook/nllb-200-distilled-600M or larger)
    2. SeamlessM4T      (facebook/seamless-m4t-v2-large)
    3. M2M100           (facebook/m2m100_418M)
    4. MarianMT         (Helsinki-NLP/opus-mt-*)

Output:
    workspace/03_translation/translated.json
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.config_loader import PipelineConfig
from utils.file_utils import ensure_dir, save_json, load_json, write_checkpoint, checkpoint_exists, stage_output_exists
from utils.logger import get_logger, StageTimer, log_resource_usage

logger = get_logger(__name__)

STAGE_NAME = "03_translation"

# ISO-639-1 -> NLLB FLORES-200 codes for the languages this project supports.
NLLB_LANG_CODES = {
    "en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml", "te": "tel_Telu",
    "kn": "kan_Knda", "ml": "mal_Mlym", "es": "spa_Latn", "fr": "fra_Latn",
    "de": "deu_Latn", "ar": "arb_Arab", "ja": "jpn_Jpan", "zh": "zho_Hans",
    "ko": "kor_Hang",
}

M2M100_LANG_CODES = {
    "en": "en", "hi": "hi", "ta": "ta", "te": "te", "kn": "kn", "ml": "ml",
    "es": "es", "fr": "fr", "de": "de", "ar": "ar", "ja": "ja", "zh": "zh", "ko": "ko",
}


class TranslationError(RuntimeError):
    pass


def run(cfg: PipelineConfig, segments_path: str | Path) -> Path:
    out_dir = ensure_dir(cfg.workspace_path(STAGE_NAME))
    translated_path = out_dir / "translated.json"

    if cfg.resume and checkpoint_exists(cfg.workspace_dir, STAGE_NAME) and stage_output_exists(translated_path):
        logger.info(f"[{STAGE_NAME}] Checkpoint found, skipping (resume=True).")
        return translated_path

    with StageTimer(STAGE_NAME, logger):
        segments = load_json(segments_path)
        translator = _load_translator(cfg)
        results = _translate_segments(cfg, segments, translator)
        save_json(results, translated_path)
        write_checkpoint(cfg.workspace_dir, STAGE_NAME)

    return translated_path


class _Translator:
    """Thin wrapper so all backends share a uniform `.translate_batch()` API."""

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        raise NotImplementedError


def _load_translator(cfg: PipelineConfig) -> _Translator:
    order = [cfg.translation_model, "nllb", "seamless", "m2m100", "marian"]
    seen = set()
    last_exc: Exception | None = None

    for backend in order:
        if backend in seen:
            continue
        seen.add(backend)
        try:
            if backend == "nllb":
                return _NLLBTranslator(cfg)
            if backend == "seamless":
                return _SeamlessTranslator(cfg)
            if backend == "m2m100":
                return _M2M100Translator(cfg)
            if backend == "marian":
                return _MarianTranslator(cfg)
        except Exception as exc:
            logger.warning(f"Translation backend '{backend}' unavailable ({exc}); trying next.")
            last_exc = exc
            continue

    raise TranslationError(f"No translation backend could be loaded. Last error: {last_exc}")


class _NLLBTranslator(_Translator):
    def __init__(self, cfg: PipelineConfig):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_name = "facebook/nllb-200-distilled-600M"
        self.device = cfg.resolve_device()
        logger.info(f"Loading NLLB-200 ({model_name}) on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        tgt_code = NLLB_LANG_CODES.get(target_lang)
        if tgt_code is None:
            raise TranslationError(f"NLLB has no mapping for target language '{target_lang}'")

        self.tokenizer.src_lang = "eng_Latn"  # source auto-detected upstream; NLLB needs a hint
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        forced_bos = self.tokenizer.convert_tokens_to_ids(tgt_code)
        outputs = self.model.generate(**inputs, forced_bos_token_id=forced_bos, max_length=256)
        return [self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]


class _SeamlessTranslator(_Translator):
    def __init__(self, cfg: PipelineConfig):
        from transformers import AutoProcessor, SeamlessM4Tv2Model

        model_name = "facebook/seamless-m4t-v2-large"
        self.device = cfg.resolve_device()
        logger.info(f"Loading SeamlessM4T v2 ({model_name}) on {self.device}")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = SeamlessM4Tv2Model.from_pretrained(model_name).to(self.device)

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        outputs = []
        for text in texts:
            inputs = self.processor(text=text, src_lang="eng", return_tensors="pt").to(self.device)
            generated = self.model.generate(**inputs, tgt_lang=target_lang, generate_speech=False)
            outputs.append(self.processor.decode(generated[0].tolist()[0], skip_special_tokens=True))
        return outputs


class _M2M100Translator(_Translator):
    def __init__(self, cfg: PipelineConfig):
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

        model_name = "facebook/m2m100_418M"
        self.device = cfg.resolve_device()
        logger.info(f"Loading M2M100 ({model_name}) on {self.device}")
        self.tokenizer = M2M100Tokenizer.from_pretrained(model_name)
        self.model = M2M100ForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        tgt_code = M2M100_LANG_CODES.get(target_lang)
        if tgt_code is None:
            raise TranslationError(f"M2M100 has no mapping for target language '{target_lang}'")
        self.tokenizer.src_lang = "en"
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        outputs = self.model.generate(
            **inputs, forced_bos_token_id=self.tokenizer.get_lang_id(tgt_code), max_length=256
        )
        return [self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]


class _MarianTranslator(_Translator):
    """Last-resort fallback: MarianMT needs one model per language pair."""

    _MODEL_MAP = {
        "es": "Helsinki-NLP/opus-mt-en-es", "fr": "Helsinki-NLP/opus-mt-en-fr",
        "de": "Helsinki-NLP/opus-mt-en-de", "ar": "Helsinki-NLP/opus-mt-en-ar",
        "hi": "Helsinki-NLP/opus-mt-en-hi", "zh": "Helsinki-NLP/opus-mt-en-zh",
        "ko": "Helsinki-NLP/opus-mt-en-ko", "ja": "Helsinki-NLP/opus-mt-en-jap",
    }

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self._models: dict[str, Any] = {}

    def _get_model(self, target_lang: str):
        from transformers import MarianMTModel, MarianTokenizer

        model_name = self._MODEL_MAP.get(target_lang)
        if model_name is None:
            raise TranslationError(
                f"MarianMT has no bundled model for '{target_lang}' "
                "(no direct en->{ta,te,kn,ml} MarianMT model exists)."
            )
        if target_lang not in self._models:
            tok = MarianTokenizer.from_pretrained(model_name)
            mod = MarianMTModel.from_pretrained(model_name).to(self.device)
            self._models[target_lang] = (tok, mod)
        return self._models[target_lang]

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        tok, mod = self._get_model(target_lang)
        inputs = tok(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        outputs = mod.generate(**inputs, max_length=256)
        return [tok.decode(o, skip_special_tokens=True) for o in outputs]


def _translate_segments(
    cfg: PipelineConfig, segments: list[dict[str, Any]], translator: _Translator
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    batch_size = cfg.batch_size
    log_resource_usage(logger)

    for i in range(0, len(segments), batch_size):
        batch = segments[i : i + batch_size]
        texts = [s["text"] for s in batch]
        translated_texts = translator.translate_batch(texts, cfg.target_language)

        for seg, translated in zip(batch, translated_texts):
            results.append(
                {
                    "speaker": seg["speaker"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "source": seg["text"],
                    "translated": translated,
                }
            )
        logger.info(f"Translated {min(i + batch_size, len(segments))}/{len(segments)} segments")

    return results
