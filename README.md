# Irodori-TTS (Fork)

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

日本語版はこちら → [README_ja.md](README_ja.md)

> **This project is a fork of [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS).**
> The fork adopts the upstream **v5 Small** core (split voice/style captions, inline tags, continuation) as the current inference and training path, while keeping full support for the v1–v4 generations (v4-Small / v3-VoiceDesign etc.) through the legacy path (`irodori_tts/legacy_v4/`) — inference, training, LoRA training and merging included. Fork-exclusive features (LoRA training, model/LoRA merging, EMA, dataset tools, extended Gradio GUI, version management) remain available.
> Model weights are subject to the license of each Hugging Face model card. Models are downloaded automatically on first launch.

Training and inference code for **Irodori-TTS**, a Flow Matching-based Text-to-Speech model. The architecture and training design largely follow [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/), using [DACVAE](https://github.com/facebookresearch/dacvae) continuous latents as the generation target.

---

## Features

### v5 (current core, upstream-based)

- **Multi-version Model Support** — one codebase for v1 / v2 / v3 / v2 & v3-VoiceDesign / v4-Small / v4.1-Small / **v5-Small** checkpoints. The generation is detected from the checkpoint's embedded config: v5 runs on the upstream-derived `irodori_tts/` core, v1–v4 on `irodori_tts/legacy_v4/` (see the model support table below)
- **Voice caption / Style caption** — describe the speaker and the delivery (emotion, pace, manner) as two separate natural-language captions (`--voice-caption` / `--style-caption`); combinable with a speaker reference
- **Voice cloning** — from reference audio (single / multiple concatenated), precomputed latents, or a Speaker Inversion embedding
- **Inline tags** — `[soft breathy giggle]` free-form descriptions and the seven scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`, each with a closing tag) inside the text; frequent tags are listed in [docs/tags.csv](docs/tags.csv)
- **Continuation** — generate what follows an existing recording, given the recording and its transcript (`--continuation-wav` / `--original-text`)
- **Up to 60 seconds per generation** — a single pass up to the training clip length (60 s for v5); automatic length via the Duration Predictor, manual control via `--seconds` / `--duration-scale`
- **MeanFlow Distillation (v5 / v4.1)** — distill an RF-trained checkpoint into a few-step student (`configs/train_v5_small_meanflow.yaml` for v5, `configs/train_v4_small_meanflow.yaml` for v4.1). MeanFlow checkpoints are sampled automatically at 4 NFE
- **Fine-tuning (v5)** — full fine-tuning, LoRA, and Speaker Inversion (`.speaker.safetensors`, used with `--ref-embed`); five `configs/train_v5_*.yaml` presets bundled
- **Quantization** — create (via `quantize_checkpoint.py`) and load INT8 / INT4 / FP8 torchao checkpoints (`--extra quantization` required)

### Fork-exclusive & legacy (v1–v4) features

- **Flow Matching TTS** — Rectified Flow Diffusion Transformer (RF-DiT) over continuous DACVAE latents
- **Voice Cloning (v1–v4)** — zero-shot voice cloning from reference audio
- **Voice Design (caption conditioning, v2 & v3-VoiceDesign / v4 family)** — describe voice style/emotion in natural language. v3-VoiceDesign / v4-Small support 3-factor control: text + reference speech + caption
- **Duration Predictor (v3 and later)** — automatic output length on supported models
- **Speaker Inversion (v4 family & v5)** — trainable speaker tokens that replace the reference-latent speaker encoder (`.speaker.safetensors`); training, inference (`infer.py --ref-embed`), and a Gradio reference tab are supported
- **Pretrained Text Encoder (v4 family)** — loads pretrained backbone + projector (v4-Small/v4.1-Small use `sbintuitions/modernbert-ja-310m`); separate lower LR for the backbone, and the encoder config is embedded into saved checkpoints for offline re-loading
- **Emoji Style Control (v1–v4)** — emotion and sound-effect control via emojis in the input text (`EMOJI_ANNOTATIONS` compatible, see `docs/EMOJI_ANNOTATIONS.md`)
- **Emotion Style Presets** — one-click presets (Normal / Strong / Calm / Bright / Whisper) with fine-grained CFG control
- **Speaker Library** — register reference audio as named speaker profiles (`speakers/`) and reuse them
- **Multi-Candidate Generation** — up to 8 candidates per run (batched sampling)
- **Multiline Split Generation** — per-line individual output, or concatenation with silence gaps
- **Watermarking** — SilentCipher (v5 / dim32 models) / DACVAE (dim128), toggleable in UI and CLI where supported
- **LoRA Fine-tuning (v1–v5)** — `peft`-based adapters with resume, EMA, Early Stopping, per-module disable, adapter merge/bake-in (v5 bases supported; defaults are the upstream `diffusion_attn` preset with `auto` targets)
- **Full Fine-tuning** — Multi-GPU DDP, Muon/AdamW/Lion/AdEMAMix/SGD, WSD/Cosine schedulers, gradient checkpointing (with `store_every` partial activation retention), TensorBoard & metrics logging (legacy path; v5 trains through the upstream pipeline)
- **Dataset Tools** — Silero VAD slicing, Whisper captioning, LLM-based emoji annotation, VoiceDesign "voice analysis caption" generation, and v5 voice/style caption (JP/EN multi-candidate) + text-column inline tag generation
- **Model Merging** — Weighted Average, SLERP, Task Arithmetic, per-group partial merge, LoRA-style difference injection (v1–v5; cross-generation merges are rejected)
- **Gradio Web UI / Dark Mode** — all features accessible from a single GUI

---

## Model Support

The loaded checkpoint's metadata (`model_config` / `text_encoder_config_json` / quantization metadata) determines the model generation and conditioning automatically. v5 runs on the upstream-derived core; v1–v4 run on `irodori_tts/legacy_v4/`.

| Model | Hugging Face repo | Codec (latent dim) | Conditioning | Duration<br>Predictor | Inference | Full training | LoRA training |
|---|---|---|---|---|---|---|---|
| **v5-Small** | `Aratako/Irodori-TTS-v5-Small` | `Aratako/Semantic-DACVAE-Japanese-32dim` (dim32) | Text + Voice/Style captions + Reference + Continuation (inline tags) | ✅ | ✅ | ✅ | ✅ |
| v4.1-Small | `Aratako/Irodori-TTS-v4.1-Small` (Gradio default) | same as above (dim32) | Text + Reference + Caption + Speaker tokens | ✅ | ✅ | ✅ | ✅ |
| v4-Small | `Aratako/Irodori-TTS-v4-Small` | same as above (dim32) | Text + Reference + Caption + Speaker tokens | ✅ | ✅ | ✅ | ✅ |
| v3 | `Aratako/Irodori-TTS-500M-v3` | same as above (dim32) | Text + Reference | ✅ | ✅ | ✅ | ✅ |
| v3-VoiceDesign | `Aratako/Irodori-TTS-600M-v3-VoiceDesign` | same as above (dim32) | Text + Reference + Caption | ✅ | ✅ | ✅ | ✅ |
| v2 | `Aratako/Irodori-TTS-500M-v2` | same as above (dim32) | Text + Reference | – | ✅ | ✅ | ✅ |
| v2-VoiceDesign | `Aratako/Irodori-TTS-500M-v2-VoiceDesign` | same as above (dim32) | Text + Caption | – | ✅ | ✅ | ✅ |
| v1 | `Aratako/Irodori-TTS-500M` | `facebook/dacvae-watermarked` (dim128) | Text + Reference | – | ✅ | ✅ | ✅ |

**Notes**

- **Quantized checkpoints** (torchao format, e.g. `Aratako/Irodori-TTS-v5-Small-Quantized` or `Aratako/Irodori-TTS-v4-Small-Quantized`) are **inference-only**. Loading them requires `uv sync --extra quantization` (torchao). They cannot be used with `--init-checkpoint` for training — train on the full-precision base, merge, then quantize.
- Manifest preparation modes (`prepare_manifest.py` / Prepare Manifest tab): `model_v1` (dim128) / `model_v2` / `model_v3` / `model_v4` (default; speaker + caption columns) / `model_v5` (speaker + voice/style caption columns) / `voice_design` (caption column required). For v5 training use `model_v5` mode (dim32 latents are shared with v4; the Dataset Creation tab's v5 CSV can be used as input directly — see the [v5 training workflow](#v5-training-workflow)).
- Training configs can set `use_caption_condition`, `use_duration_predictor`, `text_encoder_type: pretrained`, etc. in the `model:` section of the YAML (v1–v4 legacy path). v5 training configs follow the upstream schema ([docs/parameters.md](docs/parameters.md)).
- **v4-Large training configs** — `configs/train_v4_large.yaml` / `configs/train_v4_large_duration.yaml` are bundled (pretrained text encoder `google/t5gemma-2-1b-1b`, Muon for both the main model and the pretrained text encoder). The upstream HF release is still forthcoming, so only the configs are provided (no model code changes required).
- **MeanFlow checkpoints** — checkpoints produced by distillation carry `flow_parameterization: meanflow` in their metadata; inference (infer.py / Gradio) automatically uses the 4 NFE sampler. Runtime CFG is ignored (CFG is fused into the teacher target during training). For v5 use `configs/train_v5_small_meanflow.yaml`; for v4.1, `configs/train_v4_small_meanflow.yaml` (legacy details in `docs/meanflow.md`).
- **Running v5 and v1–v4 side by side** — every entry script (`infer.py`, `train.py`, `lora_train.py`, `merge.py`, `lora_merge.py`, `convert_checkpoint_to_safetensors.py`, `quantize_checkpoint.py`) is a shared entry point with generation detection. Mixing generations (v5 ↔ v1–v4) in merges or conversions is rejected with an explicit error.

---

## Architecture

### v5 (current core)

A v5 model has five conditions, each optional: the text, a speaker reference, a Voice caption, a Style caption, and the preceding audio of a continuation.

1. **Text encoder** — a pretrained ModernBERT backbone (`sbintuitions/modernbert-ja-310m`) + projector; the scoped tags are control tokens added to its vocabulary
2. **Caption encoder** — a second, independent ModernBERT backbone encoding the Voice caption and the Style caption separately, each with its own projector
3. **Speaker reference encoder** — a Transformer over patched reference latents
4. **Prefix encoder** — a Transformer of the same design over the preceding audio of a continuation
5. **Diffusion Transformer** — joint-attention blocks with separate key/value projections per condition, low-rank AdaLN timestep conditioning, half-RoPE, and SwiGLU MLPs
6. **Duration Predictor** — a tag-aware predictor of the output length

Audio is represented by the 32-dimensional latents of [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) at 25 frames per second, decoded to a 48 kHz waveform. See [docs/architecture.md](docs/architecture.md) (figure: `docs/images/architecture.svg`).

### v1–v4 (legacy path, `irodori_tts/legacy_v4/`)

The model consists of up to four main components (availability varies by model generation):

1. **Text Encoder** — Scratch-trained (v1–v3: token embeddings initialized from `llm-jp/llm-jp-3-150m`, self-attention + SwiGLU layers with RoPE), or a pretrained backbone + projector (v4 family: `sbintuitions/modernbert-ja-310m`)
2. **Reference Latent Encoder** — Encodes patched reference audio latents for speaker/style conditioning. In v4-Small it can be replaced by learned speaker tokens (Speaker Inversion)
3. **Diffusion Transformer** — Joint-attention DiT blocks with Low-Rank AdaLN, half-RoPE, and SwiGLU MLPs; 3-branch conditioning from text / caption / speaker
4. **Duration Predictor** — Predicts audio duration from text plus speaker/caption conditioning (variable-length training, v3 and later)

Audio is represented as continuous latent sequences via the DACVAE codec. v2 and later use 32-dim latents (48 kHz); v1 uses 128-dim latents.

---

## Installation

### Windows (recommended)

Double-click `install.bat` — it creates the virtual environment, installs dependencies (including the quantization extra), and verifies torch/CUDA/torchao/ffmpeg.
If `uv` is not installed it attempts to install it via `winget` (otherwise install [uv](https://docs.astral.sh/uv/) first).

### Manual (all platforms)

```bash
git clone <this-repo>
cd Irodori-TTS
uv sync --extra quantization   # includes torchao (int8/int4/float8 checkpoints)
```

- Python is **auto-selected in order 3.13 → 3.12 → 3.11** (multiple entries in `.python-version`; the first one present in your environment is used, and if none exist uv downloads 3.13 automatically). The same `uv.lock` resolution applies to every listed version — torch/torchao/torchcodec etc. ship wheels for 3.11–3.13, so dependency consistency is preserved.
- On Linux/Windows with CUDA, PyTorch 2.9.1 is installed from the **cu130 index** automatically (macOS/CPU use the default PyTorch build).
  - For GTX 10XX / Volta (sm_70 or older) GPUs, change the `pytorch-cu130` index in `pyproject.toml` to `pytorch-cu126` (CUDA 13 dropped support below Turing sm_75).
- float8 quantization requires sm_89+ (Ada/Blackwell); use int8 / int4 on RTX 30XX and older.
- ffmpeg is required for audio slicing / Whisper captioning (on Windows, add `ffmpeg-7.1-full_build\bin` to PATH).

---

## Quick Start

### Gradio Web UI

```bash
uv run python gradio_app.py --server-name 0.0.0.0 --server-port 7860 --open-browser
# On Windows, double-clicking start.bat also works (it opens the browser once the server is up)
```

Access the UI at `http://localhost:7860`. If no checkpoint is found, `Aratako/Irodori-TTS-v4.1-Small` is downloaded by default (falls back to v4-Small / v3 / v2 / v1 if already present locally); any HF repo ID can also be entered in the UI's download box.

| Flag | Description |
|---|---|
| `--server-name` | Bind address (default: `127.0.0.1`) |
| `--server-port` | Port number (default: `7860`) |
| `--share` | Create a public Gradio link |
| `--debug` | Enable Gradio debug mode |
| `--open-browser` | Open the browser automatically once the server is up |

### CLI Inference

`infer.py` detects the checkpoint's generation and runs with the v5 or the legacy (v1–v4) option set.

v5 — a voice from a caption (with a style):

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --voice-caption "落ち着いた低めの声の男性" \
  --style-caption "穏やかに、ゆっくりと話す" \
  --output-wav outputs_gradio/sample.wav
```

v5 — a cloned voice with inline tags:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample_tags.wav
```

v5 — continuation (`--text` is only what is spoken next):

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --original-text "元の音声で読み上げている文章です。" \
  --continuation-wav path/to/original.wav \
  --text "これはその続きとして生成する文章です。" \
  --output-wav outputs_gradio/sample_continuation.wav
```

How to write v5 captions and tags is explained in [docs/inference.md](docs/inference.md).

v1–v4 (legacy path) — voice cloning from reference audio:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-500M-v3 \
  --text "今日はいい天気ですね。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

Voice Design model with a caption:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-600M-v3-VoiceDesign \
  --text "こんにちは、今日はいい天気ですね。" \
  --caption "明るく弾んだ声。少し早めの話速" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

v1–v4 without reference audio (`--no-ref`):

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-500M-v3 \
  --text "今日はいい天気ですね。" \
  --no-ref \
  --output-wav outputs_gradio/sample.wav
```

Local checkpoints (`.pt` / `.safetensors` / quantized safetensors) are also supported (the same applies to v5):

```bash
uv run python infer.py \
  --checkpoint checkpoints/Aratako_Irodori-TTS-500M-v3/model.safetensors \
  --text "今日はいい天気ですね。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

With a Speaker Inversion embedding (no reference audio needed; produced by `--speaker-inversion` training for the v4 family and v5):

```bash
uv run python infer.py \
  --checkpoint checkpoints/Aratako_Irodori-TTS-v4-Small/model.safetensors \
  --ref-embed outputs_train/speaker_inversion/checkpoint_final.speaker.safetensors \
  --text "今日はいい天気ですね。" \
  --caption "clear bright female voice" \
  --output-wav outputs_gradio/sample.wav
```

---

## Inference Parameters (infer.py)

`infer.py` detects the checkpoint's generation and switches its option set accordingly (`--help` output is per generation as well). Options are split into shared, v5-only, and v1–v4-only.

### Shared by all generations

| Parameter | Default | Description |
|---|---|---|
| `--checkpoint` / `--hf-checkpoint` | *(required, mutually exclusive)* | Local checkpoint (`.pt` / `.safetensors`) / HF repo ID (`repo/subfolder` selects quantized variants) |
| `--text` | *(required)* | Text to synthesize (v5: inline tags / v1–v4: emoji style control) |
| `--ref-wav` / `--ref-wavs` / `--ref-latent` / `--ref-latents` / `--ref-embed` | *(optional, mutually exclusive)* | Reference audio (single / multiple concatenated) / pre-computed latent (.pt) (single / multiple concatenated) / Speaker Inversion embedding (`.speaker.safetensors`, v4 family & v5) |
| `--max-ref-seconds` | `None` (auto) | Maximum reference duration. Defaults to the cap the checkpoint was trained with (120 s for v5 / v4, 30 s for older checkpoints). <=0 disables the cap |
| `--ref-normalize-db` | `-16.0` | Reference loudness normalization target (`none` to disable) |
| `--ref-ensure-max` | `True` | Scale reference down only when peak exceeds 1.0 |
| `--max-text-len` | checkpoint value → training default | Maximum text conditioning token length (v5 default 1024 / legacy default 256) |
| `--lora-adapter` | `None` | Dynamically apply a PEFT adapter per request (not merged into the base checkpoint) |
| `--model-device` / `--codec-device` | auto | Device (`cuda` / `mps` / `xpu` / `cpu`) |
| `--model-precision` / `--codec-precision` | `fp32` | Precision (`fp32` / `bf16`) |
| `--codec-repo` | `Aratako/Semantic-DACVAE-Japanese-32dim` | Decoding codec (auto-selected to match the model) |
| `--codec-deterministic-encode/-decode` | `True` | Deterministic DACVAE encode/decode paths |
| `--num-steps` | `None` (auto) | Number of Euler integration steps. Auto-selected when omitted: 4 for MeanFlow checkpoints / 40 for RF checkpoints |
| `--t-schedule-mode` / `--sway-coeff` | `linear` / `-1.0` | RF sampler timestep schedule (`sway` = denser at low-noise side) and its coefficient |
| `--num-candidates` | `1` | Candidates generated per batched pass |
| `--decode-mode` | `sequential` | Candidate decoding (`sequential` = lower VRAM / `batch` = faster) |
| `--seconds` | `None` | Manual output length (Duration Predictor used when the checkpoint has one) |
| `--duration-scale` | `1.0` | Multiplier on predicted duration (>1 longer, <1 shorter) |
| `--cfg-scale-text` / `--cfg-scale-speaker` | `3.0` / `5.0` \* | CFG scale for text / speaker conditioning |
| `--cfg-min-t` / `--cfg-max-t` | `0.5` / `1.0` \* | Timestep range where CFG is applied |
| `--context-kv-cache` | `True` | Cache text/speaker KV projections across steps |
| `--truncation-factor` | `None` | Initial noise scaling (expression range control) |
| `--rescale-k` / `--rescale-sigma` | `None` | Temporal score rescaling (Xu et al. 2025) |
| `--speaker-kv-scale` | `None` | Speaker KV attention scale (>1 strengthens speaker identity) |
| `--speaker-kv-min-t` | `0.9` | Timestep at which speaker KV scaling stops |
| `--speaker-kv-max-layers` | `None` | Number of leading layers to apply speaker KV scale |
| `--speaker-uncond-mode` | `mask` | Unconditional speaker embedding formulation (`mask` = zero / `noise` = Gaussian noise) |
| `--trim-tail` | `True` | Trim trailing silence via flattening heuristic |
| `--tail-window-size` / `--tail-std-threshold` / `--tail-mean-threshold` | `20` / `0.05` / `0.1` | Tail trimming thresholds |
| `--seed` | random | Random seed for reproducibility |
| `--show-timings` | `True` | Print per-stage timings |

\* These defaults are the legacy-path values. The v5-path defaults follow the SamplingRequest defaults in [docs/parameters.md](docs/parameters.md).

### v5-only options

| Parameter | Default | Description |
|---|---|---|
| `--voice-caption` | `None` | Voice description (mutually exclusive with speaker references) |
| `--style-caption` | `None` | Delivery/emotion/pace description (combinable with any voice source) |
| `--max-voice-len` / `--max-style-len` | checkpoint value → 256 | Maximum caption token lengths |
| `--original-text` | `None` | Transcript of the continuation audio (`--text` is only the new text) |
| `--continuation-wav` / `--continuation-latent` | `None` | Existing audio (wav / latent .pt) to continue from; only the new speech is output. A continuation is at most 59 s long |
| `--max-seconds` | checkpoint training clip length | Upper bound for generated audio (60 s in the released v5 configuration; can be lowered) |
| `--cfg-scale-voice` / `--cfg-scale-style` / `--cfg-scale-tag` | see docs/parameters.md | CFG scales for the voice / style / all inline tags |
| `--cfg-min-t-voice` / `--cfg-min-t-style` / `--cfg-min-t-tag` | see docs/parameters.md | Per-condition CFG start timestep (t=1 is noise; text/reference use `--cfg-min-t`) |
| `--cfg-guidance-mode` | `independent` | `independent` / `alternating` only (`joint` is legacy-only) |
| `--split-rare-tokens` | `False` | Encode the text without rare long tokens of the modernbert tokenizer (captions and tags unaffected). The rule was tuned on v4.1 and is not yet evaluated on v5 |

### v1–v4 (legacy path) options

| Parameter | Default | Description |
|---|---|---|
| `--caption` | `None` | Caption for VoiceDesign models (v5 uses `--voice-caption` / `--style-caption` instead) |
| `--no-ref` | — | Run without speaker reference conditioning (in v5, simply omitting the reference options leaves the voice unconstrained) |
| `--max-caption-len` | checkpoint value → `--max-text-len` | Maximum caption conditioning token length |
| `--cfg-scale-caption` | `3.0` | CFG scale for caption conditioning |
| `--cfg-guidance-mode` | `independent` | `independent` / `joint` / `alternating` |
| `--cfg-scale` | — | Deprecated. If set, overrides the text/caption/speaker CFG scales |
| `--lora-path` / `--lora-scale` / `--lora-disabled-modules` | `None` / `1.0` / `""` | LoRA adapter loading, scaling, per-module disable (v5 uses `--lora-adapter` only) |
| `--compile-model` / `--compile-dynamic` | `False` | Enable torch.compile |
| `--enable-watermark` | `False` | DACVAE watermark branch (dim128 models). For v5/dim32 models SilentCipher is attempted automatically |

The v5 control guide (tags, captions, guidance) is [docs/inference.md](docs/inference.md); the full option definitions are in [docs/parameters.md](docs/parameters.md).

---

## Gradio UI — Tab Reference

### Tab 1: Inference (🔊)

- **Model loading** — Select a checkpoint under `checkpoints/`, or download directly by HF repo ID. Device and precision selection. Codec auto-selection, quantized checkpoint detection, and model generation (v5 / v1–v4) detection are automatic and shown in the header.
- **Version/type field gating** — The selected checkpoint's generation (v5 / v1–v4) and sampler type (MeanFlow / RF) are detected from its header, and some fields switch display/enablement accordingly (v2.70). For v5 checkpoints the emoji palette (v1–v4 emoji style control inserting annotations at the text cursor; see [docs/EMOJI_ANNOTATIONS.md](docs/EMOJI_ANNOTATIONS.md)) is hidden and a note pointing to the v5 panel's inline tags (`<whisper>…</whisper>` scoped tags, `[…]` description tags) is shown instead. For MeanFlow checkpoints the CFG-related controls (emotion style presets, style sliders, CFG settings, timestep schedule, truncation/rescale/speaker-KV) are disabled because they are baked in at training time (the engine ignores them too) and an explanatory note is shown in the panel. For v5 MeanFlow checkpoints the Voice caption field is also hidden (the engine rejects it).
- **LoRA adapter** — Select an adapter under `lora/`, adjust scale (0.0–2.0), disable specific modules.
- **Reference audio** — ① Direct upload ② Speaker library ③ Speaker registration (saves `ref.wav` / `ref.pt` / `profile.json` under `speakers/{name}/`) ④ Speaker Inversion embedding (select a `*.speaker.safetensors` produced by v4-family / v5 speaker-inversion training; no reference audio needed).
- **v5 section** — Shown only when a v5 checkpoint is loaded: Voice caption / Style caption fields, continuation (original audio + transcript), tag completion in the text field (suggestions from [docs/tags.csv](docs/tags.csv), scoped-tag buttons), and the Voice / Style / tag CFG controls.
- **Voice Design** — Caption field and caption CFG appear only when a legacy caption-compatible model is loaded.
- **Emotion style presets** — Normal / Strong / Calm / Bright / Whisper.
- **Style sliders** — Text expressiveness, emotion strength, speaker adherence, expression range.
- **Sampling** — Steps (0=auto: MeanFlow=4 / RF=40, or 1–120), seed, candidate count (1–8), multiline split generation (individual / concatenated with silence gaps).
- **CFG settings** — Guidance mode, text/speaker CFG, timestep range, KV cache, score rescaling, speaker KV scale.
- Generated audio is saved under `outputs_gradio/`.

### Tab 2: Dataset Creation (🎙️)

**Slice** — Splits long audio into segments using Silero VAD.

| Parameter | Description |
|---|---|
| Min / Max duration (sec) | Acceptable segment length range |
| VAD threshold | Speech detection sensitivity (0.5 recommended) |
| Min silence duration (ms) | Minimum silence length to trigger a split |
| Speech pad (ms) | Padding added before/after each segment |
| Target sample rate | Optional resampling |
| Recursive | Search subdirectories |

**Caption** — Transcribes segments with Whisper and outputs a manifest.

| Parameter | Description |
|---|---|
| Whisper model | `tiny` / `base` / `small` / `medium` / `large-v3` |
| Language | Language code (e.g. `ja`) or auto-detect |
| Model version | v1–v5. Decides output CSV column layout (v4 = speaker+caption columns, v5 = speaker+voice_captions/style_captions columns) |
| Output format | `CSV` or `JSONL` |

**Pipeline** — Runs slice → caption in sequence.

**Emoji Caption** — Extracts acoustic features (pitch, energy, speech rate, MFCC delta, ZCR) per segment and calls an LLM API to annotate text with Irodori-TTS compatible emotion emojis. Supported APIs: `lm_studio` / `groq` / `openai` / `together`.

**Voice Analysis Caption (VoiceDesign)** — In VoiceDesign mode, a second LLM pass generates a voice-quality caption (`caption` column) from acoustic features only (no spoken content).

**v5 tag captions** — With model version = v5, an inline-tag caption panel replaces the emoji-caption UI. The LLM generates the `voice_captions` (what the voice sounds like) and `style_captions` (how it is spoken) columns from the transcript text and acoustic features, producing 2–4 Japanese and English caption candidates per column (multiple candidates are stored in a CSV cell as a JSON array; a single candidate is stored as plain text. Importable via the Prepare Manifest tab's `--voice-caption-column` / `--style-caption-column`). It also proposes inline tags for the text column (`[free-form tags]` and `<whisper>`-style scoped tags), accepted only when removing the tags reproduces the original transcript exactly (otherwise the original text is kept; unknown or unbalanced scoped tags are rejected). The system prompt comes from `gui_setting/system_prompt_tag.txt` (overridable in the ⚙️ Settings tab, JSON output contract). The resulting CSV feeds the Prepare Manifest tab's `model_v5` mode directly.

> Emoji Caption requires CSV output and runs automatically after the main captioning job.

### Tab 3: Prepare Manifest (📂)

Converts audio data to DACVAE latents and produces a JSONL training manifest.

Data sources: local CSV (`audiofolder` format), local JSONL, or Hugging Face dataset. Column names for audio, text, and speaker ID are auto-detected from the header.

| Mode | Codec | Description |
|---|---|---|
| `model_v5` | dim32 | Speaker + voice_captions/style_captions columns, for v5-Small / v5.1 (custom column names via the Caption field as "voiceCol,styleCol"; standard names by default) |
| `model_v4` | dim32 (default) | Speaker + caption columns, for v4-Small / v4.1-Small |
| `model_v3` | dim32 | Speaker-conditioned, for v3 models |
| `model_v2` | dim32 | Speaker-conditioned, for v2 models |
| `model_v1` | dim128 | Speaker-conditioned, for v1 models |
| `voice_design` | dim32 | Caption-conditioned (caption column required) |

> **v5 manifests**: `model_v5` mode writes `voice_captions` / `style_captions` (lists of strings) directly. The Dataset Creation tab with model version = v5 produces a `metadata.csv` with the same column names (see the [v5 training workflow](#v5-training-workflow)).

```bash
# CLI equivalent
uv run python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --audio-column audio \
  --text-column text \
  --output-manifest my_manifest/train_manifest.jsonl \
  --latent-dir my_manifest/latents \
  --device cuda
```

Output manifest format:

```json
{"text": "こんにちは", "latent_path": "my_manifest/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750}
```

### Tab 4: Training (🏋️)

Full fine-tuning with optional Multi-GPU DDP. `train.py` detects the model generation from `--config`: **v5 configs are delegated to the upstream training pipeline (`irodori_tts/training/`)**, while v1–v4 train with the legacy implementation. EMA, validation and Early Stopping are available for both generations (the v5 port is a fork extension, v2.80). Generation-specific fields toggle automatically with the model-version selection: selecting v5 hides the metrics-JSONL logging, Attention Backend, `max_latent_steps`/`fixed_target` options and the `lion`/`ademamix`/`sgd` optimizers, while selecting a legacy generation hides the v5-only fields (voice/style captions etc.; see [docs/training.md](docs/training.md) for the v5 workflow).

| Group | Options |
|---|---|
| Base model | Resume from `.safetensors` (step 0) or `.pt` checkpoint (step/optimizer state restored). Quantized checkpoints not allowed |
| Batch | Batch size, gradient accumulation, DataLoader workers |
| Optimizer | `muon` / `adamw` / `lion` / `ademamix` / `sgd` (legacy; via YAML config; the CLI flag accepts `muon`/`adamw` only. v5 accepts `muon`/`adamw` only, and the GUI choices follow the generation selection) |
| Scheduler | `wsd` (warmup→stable→decay) / `cosine` / `none` |
| Precision | `bf16` / `fp32` |
| Attention backend | `sdpa` (recommended) / `flash2` / `eager` (legacy only; the v5 stack has no such concept and the field is hidden) |
| Regularization | Text/caption/speaker condition dropout, timestep stratified sampling |
| Duration training | `duration_loss_weight` etc. (Duration Predictor models) |
| Validation | Validation split ratio, validation interval, Early Stopping (both v1–v5; the v5 port is a fork extension, v2.80) |
| EMA | EMA for inference-quality checkpoints (EMA-only by default; `--save-full` also saves a resumable full checkpoint). Both v1–v5 (v5 keeps the main `.pt` plus a `<stem>_ema.pt` sidecar; `--save-full` is accepted as a no-op) |
| Checkpoint | Save interval, EMA-only or EMA+Full |
| Logging | Metrics JSONL (`logs/`), log interval, live loss/LR graph, TensorBoard events on completion (legacy-only fields; v5 reports through the upstream pipeline) |

Presets (YAML under `configs/`) can be selected, saved, and updated from the dropdown. A live command preview shows the exact CLI being run.

Single-GPU:

```bash
uv run python train.py \
  --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/irodori_tts
```

Multi-GPU DDP:

```bash
uv run torchrun --nproc_per_node 4 train.py \
  --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/irodori_tts \
  --device cuda
```

### Tab 5: LoRA Training (🚀)

Trains a LoRA adapter on top of a frozen base model (`peft` bundled).

| Setting | Default | Description |
|---|---|---|
| Model version | `v5` | Explicitly select the base model generation (v2.61). `auto` detects the version from the base checkpoint (the detected version is shown in the UI). An explicit selection must match the base model (start-time error otherwise). It also switches the LoRA defaults of that generation |
| LoRA rank | `16` | Low-rank dimension |
| lora_alpha | `32.0` | Scaling factor |
| lora_dropout | `0.05` | Dropout rate |
| Target modules | `auto` | `auto` = per-version default (v1–v3: `wq,wk,wv,wo` / v4: diffusion-attention-only regex, pretrained backbone excluded / v5: upstream `diffusion_attn` preset with `auto` targets). Comma-separated lists and a single `^`-anchored regex are also accepted |
| modules_to_save | `auto` | Modules fully trained without LoRA. `auto` = v4: `duration_predictor` / v5: upstream defaults / others: none |
| Optimizer | `adamw` | `adamw` / `muon` (v5 bases = the upstream v5 optimizers; others are rejected at start). `lion` / `ademamix` also selectable for v1–v4 bases. Choices follow the generation selection (v2.85) |
| Save mode | EMA only | `EMA only` (inference) or `EMA + full` (resumable) |
| Attention backend | `sdpa` | `sdpa` / `flash2` / `sage` / `eager` (legacy only; hidden for v5 bases and not applied on the v5 path) |
| EMA / Early Stopping / Resume | — | Continue training from an existing `_full` adapter folder; early stop on validation loss (the save contract, EMA and early stopping also apply to v5 bases) |

Ready-made presets are provided at `configs/train_v5_small_lora.yaml` (v5) and `configs/train_v4_small_lora.yaml` (v4).

Presets (YAML with a `lora:` section) can be saved to and loaded from `configs/`.
In the Inference tab, the **LoRA Disabled Modules** field zeroes out selected LoRA weights per module without reloading the model.

### Tab 6: Model Merge (🔀)

Merges two checkpoints (`.pt` / `.safetensors`) after an architecture compatibility check.

| Method | Description |
|---|---|
| `weighted_average` | `result = α × A + (1 − α) × B` |
| `slerp` | Spherical linear interpolation; falls back to weighted average near zero vectors |
| `task_arithmetic` | `result = base + λA × (A − base) + λB × (B − base)`. Requires a separate base model |

**Partial merge** — Apply a different method per layer group (v1–v4: `text` / `speaker` / `diffusion_core` / `io` / v5: `text_backbone` / `caption` / `style` / `prefix` / `duration` etc., with the v4-compatible names kept). The group table is selected automatically from the generations of the loaded checkpoints.
**LoRA-style injection** — `result = base + scale × (donor − base)` with selectable target groups.
Output format: `.safetensors` (recommended) or `.pt`. v5 checkpoints are written in the v5 format (`config_json` + `text_encoder_config_json`, tokenizer bundled). **Merging checkpoints of different generations (v5 ↔ v1–v4) is rejected with an error.**

### Tab 7: LoRA Merge (🧬)

- **Standard LoRA Merge** — Merges two LoRA adapters into a new adapter (not baked into the base). Same merge methods as model merge, with per-group partial merge. Adapter generations are detected (trainer_state of `_full` folders → adapter-specific keys), cross-generation merges are rejected, and v5 adapters use the v5 group table. Output goes to `lora/lora_merged_*/`.
- **Bake into Base Model** — Fuses one or two LoRA adapters (each with an independent scale) into a base model checkpoint, with optional post-bake merge between two baked results and partial baking. Output goes to `checkpoints/lora_merged/`.

### Tab 8: Checkpoint Conversion (🔄)

- **Normal conversion** — Converts a training `.pt` checkpoint to inference-only `.safetensors` (model config embedded in metadata). The root `convert_checkpoint_to_safetensors.py` detects the generation: **v5 uses the upstream conversion (including LoRA adapter bake-in and tokenizer bundling)**, **v1–v4 use the legacy implementation (`irodori_tts/legacy_v4/convert_checkpoint_to_safetensors.py`, unchanged behaviour)**.

```bash
uv run python convert_checkpoint_to_safetensors.py outputs_train/irodori_tts/checkpoint_final.pt
# Output: checkpoint_final.safetensors (use --force to overwrite)
```

- **LoRA conversion** — Converts a `_full` LoRA checkpoint directory (with optimizer state) to an inference `_ema` adapter format.

### Tab 9: Model Quantization (⚖️)

Converts an inference-only `.safetensors` checkpoint into a torchao-quantized checkpoint (int8 / int4 / float8). The output can be loaded directly in the Inference tab and CLI. Quantized checkpoints are inference-only and cannot be used to resume training or to re-quantize. Requires `uv sync --extra quantization`.

| Parameter | Description |
|---|---|
| Quantization | `int8-weight-only` (recommended) / `int8-dynamic` / `int4-weight-only` / `float8-weight-only` / `float8-dynamic` |
| Profile | `core`: transformer blocks only (projectors, AdaLN and duration prediction stay BF16) / `all-linear`: every compatible Linear |
| INT4 group size | Only used with `int4-weight-only` (32 / 64 / 128 / 256) |

The same operation is available from the CLI. The root `quantize_checkpoint.py` (upstream v5 version) is the entry point: it detects the generation and routes v1–v4 inputs to the legacy path (`irodori_tts/legacy_v4/quantize_checkpoint.py`). The run output reports the model generation and quantization path.

```bash
uv run python quantize_checkpoint.py checkpoints/model.safetensors --quantization int8-weight-only
# Output: model.int8-weight-only.safetensors (use --force to overwrite)
```

### Tab 10: Settings (⚙️)

Shows fork build information (version from the version ledger, environment info), manages the GUI theme, input value restore, and the externalized LLM system prompts used by the dataset tools (`gui_setting/`).

---

## Training Workflow

### v5 training workflow

The full procedure is in [docs/training.md](docs/training.md) and the config keys in [docs/parameters.md](docs/parameters.md) (v5 configs follow the upstream schema).

1. **Prepare the manifest.** `prepare_manifest.py --mode model_v5` generates the DACVAE latents (dim32) and a manifest with `voice_captions` / `style_captions` (lists of strings; multiple candidates allowed) directly. CSV column names are set with `--voice-caption-column` / `--style-caption-column` (standard names by default). The CSV produced by the Dataset Creation tab (model version = v5) can be used as-is. The `speaker_id` written for reference-audio training can be kept as-is.

```json
{"text": "こんにちは", "latent_path": "my_manifest/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750, "voice_captions": ["落ち着いた低めの声の男性"], "style_captions": ["穏やかに、ゆっくりと"]}
```

2. **RF training.** Starting from the released v4.1 weights is recommended (the v4.1 → v5 weight mapping is applied automatically):

```bash
uv run python train.py \
  --config configs/train_v5_small.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --init-checkpoint checkpoints/Aratako_Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/v5_rf
```

3. **Duration training → MeanFlow distillation (optional).** `configs/train_v5_small_duration.yaml` (trains a Duration Predictor on top of the frozen RF model) and `configs/train_v5_small_meanflow.yaml` (distills into a few-step model). Chain the stages as described in docs/training.md.

4. **Fine-tuning (three ways, presets bundled).**

| Method | How to run | Output |
|---|---|---|
| LoRA | `lora_train.py --base-model <v5 model.safetensors>` (defaults are the upstream `diffusion_attn` preset with `auto` targets; settings in `configs/train_v5_small_lora.yaml`) | An adapter to apply or merge at inference |
| Speaker Inversion | `train.py --config configs/train_v5_small_speaker_inversion.yaml` | A `.speaker.safetensors` for `--ref-embed` |
| Full | The RF/Duration stages above | A new checkpoint |

5. **Conversion & quantization.** `convert_checkpoint_to_safetensors.py` / `quantize_checkpoint.py` auto-detect the generation, so v5 training outputs work with the same commands (output in the v5 format, tokenizer bundled, etc.).

### v1–v4 training workflow (legacy path)

#### 1. Prepare Manifest

```bash
uv run python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --mode model_v5 \
  --audio-column audio \
  --text-column text \
  --speaker-column speaker \
  --voice-caption-column voice_captions \
  --style-caption-column style_captions \
  --output-manifest my_manifest/train_manifest.jsonl \
  --latent-dir my_manifest/latents \
  --device cuda
```

#### 2. Training (Full / LoRA / Speaker Inversion / MeanFlow Distillation)

```bash
# Full (v3)
uv run python train.py --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts

# Full (v4-Small / v4.1-Small; pretrained text encoder gets a separate lower LR via
# pretrained_text_encoder_learning_rate, and its config is embedded into saved checkpoints)
uv run python train.py --config configs/train_v4_small.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts_v4

# LoRA (base checkpoint version is auto-detected; v4 defaults target the
# diffusion attention only and fully train the duration predictor)
uv run python lora_train.py \
  --base-model checkpoints/Aratako_Irodori-TTS-v4.1-Small/model.safetensors \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir lora/my_run \
  --target-modules auto --modules-to-save auto \
  --lora-rank 16 --lora-alpha 32.0 --max-steps 1000

# Speaker Inversion (v4; freezes everything except learned speaker tokens and
# writes <step>.speaker.safetensors next to each checkpoint; use with infer.py --ref-embed)
uv run python train.py --config configs/train_v4_small_speaker_inversion.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --init-checkpoint checkpoints/Aratako_Irodori-TTS-v4-Small/model.safetensors \
  --output-dir outputs_train/speaker_inversion

# MeanFlow distillation (v4.1; initializes both student and teacher from an RF-trained
# checkpoint and trains only the DiT. The teacher builds targets with CFG-fused Euler
# rollout; resulting checkpoints are sampled at 4 NFE automatically. train.teacher_checkpoint
# is required in the config; resume distillation with --resume)
uv run python train.py --config configs/train_v4_small_meanflow.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/meanflow

# v4-Large (t5gemma-2-1b-1b based; the pretrained text encoder also runs on Muon)
uv run python train.py --config configs/train_v4_large.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts_v4_large
```

#### 3. Checkpoint Conversion (if needed)

```bash
uv run python convert_checkpoint_to_safetensors.py outputs_train/irodori_tts/checkpoint_final.pt
```

---

## Project Structure

```text
Irodori-TTS/
├── train.py                              # Full training entry (generation detection → v5 delegates to the upstream pipeline, v1–v4 use the legacy implementation)
├── lora_train.py                         # LoRA training entry (v1–v5, base generation auto-detected)
├── infer.py                              # CLI inference (generation auto-detected)
├── gradio_app.py                         # Gradio web UI (all features)
├── mani_gui.py                           # Simple manifest GUI (superseded → use the Prepare Manifest tab)
├── prepare_manifest.py                   # Audio → DACVAE latent preprocessing (model_v1–v5 / voice_design modes)
├── dataset_tools.py                      # Slice / Whisper caption / emoji, voice-analysis, v5 voice/style captions
├── merge.py                              # Model merge (per-generation group tables, cross-generation rejected)
├── lora_merge.py                         # LoRA adapter merge / bake-in (adapter generation detected)
├── convert_checkpoint_to_safetensors.py  # .pt → .safetensors (v5 = upstream version, v1–v4 routed to legacy)
├── convert_lora_checkpoint.py            # LoRA _full → _ema conversion
├── quantize_checkpoint.py                # torchao quantization (v1–v4 inputs routed to the legacy path)
├── install.bat                           # Environment setup + sanity checks (Windows)
├── start.bat                             # Gradio launcher, opens browser (Windows)
│
├── irodori_tts/                          # Core library (upstream v5 core + fork extensions)
│   ├── model.py                          # TextToLatentRFDiT (v5: text/caption backbones, prefix, DP)
│   ├── config.py                         # Model / Train config dataclasses (v5 schema)
│   ├── encoders.py                       # Pretrained backbones, projectors, latent encoders
│   ├── duration_predictor.py             # Duration Predictor (tag-aware)
│   ├── rf.py / meanflow.py / guidance.py # Rectified Flow / MeanFlow distillation, samplers, CFG
│   ├── inference_runtime.py              # Cached, thread-safe inference runtime
│   ├── request.py                        # SamplingRequest (inference requests and validation)
│   ├── checkpoint.py / initialization.py # Checkpoint formats, downloads, v4.1→v5 weight mapping
│   ├── dataset.py                        # Dataset/collator reading voice_captions / style_captions
│   ├── lora.py / speaker_inversion.py    # LoRA presets (diffusion_attn etc.), learned speaker tokens
│   ├── quantization.py                   # torchao quantized checkpoint parsing / quantization
│   ├── text_normalization.py             # Text normalization & tag processing
│   ├── model_version.py                  # Single source of the fork version (FORK_VERSION), generation detection
│   ├── training/                         # Upstream v5 training pipeline (train.py delegates to entry.py)
│   ├── legacy_v4/                        # v1–v4 implementation (model, inference, training, conversion, quantization)
│   └── …                               # attention / codec / optim / watermark etc. follow the upstream layout
│
├── configs/                              # Training / LoRA preset YAMLs
│   ├── train_v5_small{,_duration,_meanflow,_lora,_speaker_inversion}.yaml  # v5 (5 files)
│   └── train_v1.yaml / train_v3.yaml / train_v4_*.yaml …                   # v1–v4 presets
├── docs/                                 # Documentation (see the Documentation section)
├── gui_setting/                          # GUI settings infrastructure (externalized system prompts, environment info, theme, input restore)
├── tests/                                # Tests (v5 inference/training/LoRA/merge/quantization, dispatch, …)
├── checkpoints/                          # Downloaded and trained models (codecs/ tokenizers/ whisper/ caches)
├── lora/                                 # LoRA adapter outputs
├── speakers/                             # Named speaker profiles
├── logs/                                 # Training logs (JSONL, TensorBoard)
├── my_dataset/                           # Dataset processing output (metadata.csv, etc.)
├── my_manifest/                          # Manifest files and DACVAE latents
├── outputs_gradio/                       # Generated audio from the GUI
└── outputs_train/                        # Training outputs (checkpoints, config.json)
```

---

## Configuration Reference (training YAML)

> **This table applies to the v1–v4 (legacy path) `train.py` / `lora_train.py`.** v5 training (`configs/train_v5_*.yaml`) follows the upstream schema: key lists in [docs/parameters.md](docs/parameters.md), procedures in [docs/training.md](docs/training.md). (For example, the v5 default `max_text_len` is 1024, and the condition dropouts are named `voice_condition_dropout` / `style_condition_dropout` / `tag_dropout`.)

YAML files are organized into `model:` / `train:` sections (LoRA presets use a `lora:` section). `train.py --config` loads them; CLI flags override.

Main `train:` keys (defaults from `TrainConfig`):

| Key | Default | Description |
|---|---|---|
| `batch_size` | `8` | Per-GPU batch size |
| `gradient_accumulation_steps` | `1` | Effective batch = batch × accum |
| `optimizer` | `muon` | `muon` / `adamw` / `lion` / `ademamix` / `sgd` |
| `learning_rate` | `1e-4` | Peak learning rate |
| `pretrained_text_encoder_learning_rate` | `1e-5` | LR for the pretrained text encoder part (v4 family) |
| `pretrained_text_encoder_optimizer` | `adamw` | Optimizer for the pretrained text encoder split (`adamw` or `muon`; `muon` requires `optimizer: muon`) |
| `pretrained_projector_warmup_steps` | `0` | Freeze pretrained projectors (`text_encoder.*` / `caption_encoder.*` grads cleared) for the first N steps |
| `train_mode` | `rf` | `rf` / `duration_only` / `meanflow_distill` (MeanFlow distillation; see `docs/meanflow.md`) |
| `teacher_checkpoint` / `teacher_steps` | `None` / `40` | MeanFlow teacher checkpoint (must be an RF model; required) / teacher Euler steps |
| `meanflow_*` | see `docs/meanflow.md` | MeanFlow distillation parameters (time sampling / teacher rollout chunking & device offset / CFG fusion / adaptive loss weights, etc.) |
| `gradient_checkpointing_store_every` | `0` | Keep activations for 1 of every N blocks when gradient checkpointing is on (fewer recomputes; 0 = recompute all). CLI: `--grad-checkpoint-store-every` |
| `lr_scheduler` | `none` | `wsd` / `cosine` / `none` |
| `warmup_steps` / `stable_steps` / `min_lr_scale` | `0` / `0` / `0.1` | WSD schedule |
| `max_steps` | `200000` | Total training steps |
| `max_text_len` / `max_caption_len` | `256` / `None` | Maximum conditioning token lengths |
| `max_latent_steps` | `750` | Maximum latent frame length |
| `text_condition_dropout` / `caption_condition_dropout` / `speaker_condition_dropout` | `0.1` | CFG-training condition dropouts |
| `caption_warmup` / `caption_warmup_steps` | `false` / `0` | Delayed caption-condition training |
| `speaker_inversion_enabled` / `speaker_inversion_tokens` | `false` / `16` | Learned speaker tokens (v4). Freezes everything else; saves `*.speaker.safetensors` per checkpoint (use with `infer.py --ref-embed`). Requires `--init-checkpoint`, adamw, rf mode; `--resume` not supported |
| `speaker_inversion_init_std` / `speaker_inversion_init_embedding` | `0.02` / `None` | Embedding init std / initialize from an existing `.speaker.safetensors` |
| `duration_loss_weight` / `duration_huber_delta` | `0.1` / `0.1` | Duration Predictor training |
| `valid_ratio` / `valid_every` | `0.0` / `0` | Validation split and interval |
| `save_every` | `1000` | Checkpoint save interval |
| `precision` | `bf16` | Training precision |
| `gradient_checkpointing` | `false` | VRAM saving (~40% less, ~20% slower) |
| `compile_model` | `false` | torch.compile |
| `wandb_enabled` | `false` | Weights & Biases logging |

The `model:` section accepts `latent_dim`, `use_caption_condition`, `use_duration_predictor`, `text_encoder_type: pretrained`, `text_tokenizer_repo`, `flow_parameterization` (default `rf_velocity`; MeanFlow outputs are marked `meanflow` automatically), etc. When starting from an existing model's `.safetensors`, the embedded config is inherited automatically.

---

## Documentation

| File | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | v5 model architecture (same as upstream; figure: `docs/images/architecture.svg`) |
| [docs/inference.md](docs/inference.md) | v5 inference — how to write tags and captions, guidance control (same as upstream) |
| [docs/tags.csv](docs/tags.csv) | Frequent v5 inline tags (with tiers; also used by the Gradio completion) |
| [docs/training.md](docs/training.md) | v5 training guide (upstream text + fork notes) |
| [docs/parameters.md](docs/parameters.md) | Full v5 configuration reference (upstream text + fork notes) |
| [docs/meanflow.md](docs/meanflow.md) | MeanFlow distillation in the v4.1 legacy path |
| [docs/EMOJI_ANNOTATIONS.md](docs/EMOJI_ANNOTATIONS.md) | Emoji style-control list (v1–v4 legacy path) |
| [docs/version_management.md](docs/version_management.md) | Fork version management ledger |

---

## License

- **Code**: [MIT License](LICENSE)
- **Model weights**: Subject to the license of each Hugging Face model card (some are non-commercial). See the [Aratako/Irodori-TTS collection](https://huggingface.co/collections/Aratako/irodori-tts) for details.

---

## Acknowledgments

- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) — Original repository this fork is based on
- [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — Architecture and training design reference
- [DACVAE](https://github.com/facebookresearch/dacvae) — Audio VAE codec

---

## Citation

```bibtex
@misc{irodori-tts,
  author = {Chihiro Arata},
  title = {Irodori-TTS: A Flow Matching-based Text-to-Speech Model with Emoji-driven Style Control},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Aratako/Irodori-TTS}}
}
```
