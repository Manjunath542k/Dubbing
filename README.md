# Automatic Multilingual Video Dubbing Pipeline

A fully local, open-source pipeline that takes any MP4/MKV/MOV video and
produces a time-aligned, speaker-preserved dubbed video in a target
language — no paid APIs, no cloud services.

```
00_vocals → 01_asr → 01b_diarization → 03_translation → 04_tts → 05_assembly
```

| Stage | What happens | Models used |
|---|---|---|
| **00_vocals** | Extract audio, separate vocals from music/noise | Demucs (`htdemucs`) |
| **01_asr** | Transcribe speech with word/segment timestamps | faster-whisper (CTranslate2) |
| **01b_diarization** | Detect speakers, tag transcript segments | pyannote.audio 3.1 |
| **03_translation** | Translate each segment to the target language | NLLB-200 → SeamlessM4T → M2M100 → MarianMT |
| **04_tts** | Synthesize dubbed speech per speaker (voice cloning optional) | XTTS-v2 → MeloTTS → Piper → Bark |
| **05_assembly** | Time-align, mix, normalize loudness, mux into video | ffmpeg, pyloudnorm, pyrubberband |

## 1. Requirements

- Python 3.11+
- FFmpeg (and `ffprobe`) on `PATH`
- (Optional but recommended) NVIDIA GPU with CUDA 12.x for real-time-ish
  performance. Everything falls back to CPU automatically.
- `rubberband-cli` system binary for highest-quality time-stretching
  (falls back to `librosa` if absent)
- A free HuggingFace account + access token (for pyannote's gated
  diarization model)

## 2. Installation

### Linux / macOS

```bash
git clone <this-repo> dubbing-pipeline
cd dubbing-pipeline

python3.11 -m venv venv
source venv/bin/activate

# Install PyTorch matching your CUDA version (or CPU-only build):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
# CPU only: pip install torch torchaudio

pip install -r requirements.txt

# System packages
sudo apt install ffmpeg rubberband-cli   # Debian/Ubuntu
brew install ffmpeg rubberband           # macOS
```

### Windows

```powershell
git clone <this-repo> dubbing-pipeline
cd dubbing-pipeline

python -m venv venv
venv\Scripts\activate

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Download FFmpeg from https://ffmpeg.org/download.html and add it to `PATH`.
`pyrubberband` needs the Rubber Band CLI binary on `PATH` too, or the
pipeline will transparently fall back to `librosa` time-stretching.

### HuggingFace token (for diarization)

1. Create a free account at https://huggingface.co
2. Accept the model terms at
   `https://huggingface.co/pyannote/speaker-diarization-3.1`
3. Create a read token at https://huggingface.co/settings/tokens
4. Export it:
   ```bash
   export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx        # Linux/macOS
   setx HF_TOKEN "hf_xxxxxxxxxxxxxxxxxxxx"         # Windows
   ```

Model weights (Demucs, Whisper, NLLB, XTTS, pyannote) are downloaded
automatically on first use and cached locally by each library (mostly
under `~/.cache`). No manual download step is required beyond the
HF token above.

## 3. Configuration

Edit `config/config.yaml`:

```yaml
input_video: input.mp4
source_language: auto
target_language: ta        # hi, ta, te, kn, ml, es, fr, de, ar, ja, zh, ko
asr_model: large-v3        # tiny | base | small | medium | large-v3
translation_model: nllb    # nllb | seamless | m2m100 | marian
tts_model: xtts            # xtts | melotts | piper | bark
use_voice_cloning: true
batch_size: 16
device: cuda               # cuda | cpu | auto
keep_intermediate_files: true
```

## 4. Running

```bash
# Full pipeline, using config/config.yaml as-is
python main.py --config config/config.yaml

# Override input video and target language from the CLI
python main.py --config config/config.yaml --video my_video.mp4 --target-lang hi

# Resume a run that failed partway through (skips completed stages)
python main.py --config config/config.yaml --resume

# Force a clean re-run, ignoring any checkpoints
python main.py --config config/config.yaml --no-resume

# Run a single stage only (useful for debugging/tuning one step)
python main.py --config config/config.yaml --stage tts

# Verbose logs
python main.py --config config/config.yaml --log-level DEBUG
```

Final output: `workspace/05_assembly/dubbed_video.mp4`

### Docker

```bash
docker build -t dubbing-pipeline .
docker run --gpus all -e HF_TOKEN=hf_xxx \
  -v $(pwd)/workspace:/app/workspace \
  -v $(pwd)/input.mp4:/app/input.mp4 \
  dubbing-pipeline --config config/config.yaml
```

## 5. Project structure

```
project/
├── config/
│   └── config.yaml
├── pipelines/
│   ├── vocals.py         # Stage 00
│   ├── asr.py             # Stage 01
│   ├── diarization.py     # Stage 01b
│   ├── translation.py     # Stage 03
│   ├── tts.py              # Stage 04 (+ duration matching)
│   └── assembly.py        # Stage 05
├── models/                 # local model cache (gitignored)
├── utils/
│   ├── logger.py
│   ├── audio_utils.py
│   ├── video_utils.py
│   ├── file_utils.py
│   └── config_loader.py
├── workspace/               # per-run stage outputs + checkpoints
├── requirements.txt
├── Dockerfile
├── main.py
└── README.md
```

## 6. Resilience & performance

- **Device selection**: every stage calls `cfg.resolve_device()`, which
  checks `torch.cuda.is_available()` and transparently falls back to CPU.
- **Checkpointing/resume**: each stage writes a marker in
  `workspace/.checkpoints/` on success; `--resume` skips stages whose
  output and checkpoint already exist.
- **Retries**: flaky operations (e.g. Demucs model load) are wrapped with
  an exponential-backoff retry decorator (`utils.file_utils.retry`).
- **Preflight checks**: missing FFmpeg, missing/corrupt input file, and
  low disk space are all detected and reported before any GPU work starts.
- **Duration matching**: generated TTS clips are time-stretched
  (pitch-preserved via `pyrubberband`, with a `librosa` fallback) to fit
  each segment's original timing window.
- **Resource logging**: CPU/RAM/VRAM usage is logged at debug level
  around the heaviest stages (`--log-level DEBUG` to see it).

## 7. Known limitations

- MarianMT (fallback tier) has no direct English→Tamil/Telugu/Kannada/
  Malayalam checkpoint on HuggingFace; if NLLB, SeamlessM4T, and M2M100
  all fail to load, translation for those four languages will raise a
  clear `TranslationError` rather than silently mistranslating.
- Voice cloning quality depends on the length/cleanliness of the
  extracted per-speaker reference clip; very short or overlapping-speech
  segments produce weaker clones.
- Extreme duration mismatches (generated speech more than 2x longer/
  shorter than the original segment) are clamped to a 0.5x–2.0x stretch
  ratio to avoid unnatural-sounding audio, which may cause minor drift
  from the original timing in those cases.

## 8. License note

This project's own code has no license restrictions implied here beyond
what you choose to apply. However, several bundled *models* (e.g.
pyannote's pretrained diarization pipeline, XTTS-v2) have their own
usage terms — check each model card on HuggingFace before commercial use.
