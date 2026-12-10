#!/usr/bin/env python3
"""Command-line inference for Irodori-TTS (fork edition: v5 and legacy v1〜v4).

The checkpoint's generation selects the processing. v5 checkpoints use the
upstream v5 contract: every option is named after the field it sets
(``--cfg-scale-text`` sets ``SamplingRequest.cfg_scale_text``), and the runtime
key and the request are built from the parsed options by field name. v1〜v4
checkpoints use the legacy fork option set on top of ``irodori_tts.legacy_v4``.
Running with ``--help`` (or no arguments) shows the options of both lineages.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import MISSING, fields
from pathlib import Path

from irodori_tts import model_version
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
    save_wav,
)
from irodori_tts.legacy_v4.inference_runtime import (
    InferenceRuntime as LegacyInferenceRuntime,
    RuntimeKey as LegacyRuntimeKey,
    SamplingRequest as LegacySamplingRequest,
    resolve_cfg_scales,
)
from irodori_tts.legacy_v4.inference_runtime import save_wav as legacy_save_wav

# Options of this script itself; they are not fields of the runtime key or the request.
# (``--checkpoint`` is resolved to the path that becomes ``RuntimeKey.checkpoint``.)
CLI_ONLY_OPTIONS = {"checkpoint", "hf_checkpoint", "output_wav", "show_timings"}
# Request fields that have no option.
FIELDS_WITHOUT_OPTION = {"min_seconds"}

_FIELD_DEFAULTS = {
    field.name: field.default
    for cls in (RuntimeKey, SamplingRequest)
    for field in fields(cls)
    if field.default is not MISSING
}


def _parse_optional_float(value: str) -> float | None:
    raw = str(value).strip().lower()
    if raw in {"none", "null", "off", "disable", "disabled"}:
        return None
    try:
        out = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected float or one of [none, null, off, disable, disabled]."
        ) from exc
    if not math.isfinite(out):
        raise argparse.ArgumentTypeError(f"Expected finite float for value={value!r}.")
    return out


def _parse_module_list(value: str) -> tuple[str, ...]:
    """``--lora-disabled-modules`` value: comma-separated module names -> tuple."""
    return tuple(m.strip() for m in str(value).split(",") if m.strip())


def _print_timings(timings: list[tuple[str, float]], total_to_decode: float) -> None:
    print("[timing] ---- post-model-load to decode ----")
    for name, sec in timings:
        print(f"[timing] {name}: {sec * 1000.0:.1f} ms")
    print(f"[timing] total_to_decode: {total_to_decode:.3f} s")


def _resolve_checkpoint_path(args: argparse.Namespace) -> str:
    if args.checkpoint is not None:
        checkpoint_path = Path(str(args.checkpoint)).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        print(f"[checkpoint] using local file: {checkpoint_path}", flush=True)
        return str(checkpoint_path)

    repo_id = str(args.hf_checkpoint).strip()
    if repo_id == "":
        raise ValueError("hf_checkpoint must be non-empty.")

    checkpoint_path = download_hf_checkpoint(repo_id)
    print(
        f"[checkpoint] downloaded model.safetensors from hf://{repo_id} -> {checkpoint_path}",
        flush=True,
    )
    return str(checkpoint_path)


# ══════════════════════════════════════════════════════════════════════════════
# v5 系（上流 v5 Small の契約: オプション名 = フィールド名）
# ══════════════════════════════════════════════════════════════════════════════


def _add(group, field_name: str, **options) -> None:
    """Add the option of a ``RuntimeKey`` / ``SamplingRequest`` field: ``--field-name``,
    with the field's default unless ``options`` gives another."""
    if "default" not in options and not options.get("required"):
        options["default"] = _FIELD_DEFAULTS[field_name]
    group.add_argument("--" + field_name.replace("_", "-"), dest=field_name, **options)


def _add_flag(group, field_name: str, **options) -> None:
    """Add the ``--field-name`` / ``--no-field-name`` pair of a boolean field."""
    _add(group, field_name, action=argparse.BooleanOptionalAction, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inference for Irodori-TTS.", allow_abbrev=False)

    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument(
        "--checkpoint",
        default=None,
        help="Local model checkpoint path (.pt or .safetensors).",
    )
    checkpoint.add_argument(
        "--hf-checkpoint",
        default=None,
        help=(
            "Hugging Face model repo id or repo/subfolder containing model.safetensors "
            "(e.g. your-org/your-model or your-org/your-model/int8-weight-only)."
        ),
    )
    parser.add_argument("--output-wav", default="output.wav")
    parser.add_argument(
        "--show-timings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Print per-stage timings from post-model-load through latent decode (default: enabled)."
        ),
    )

    runtime = parser.add_argument_group("runtime (RuntimeKey)")
    _add(
        runtime,
        "model_device",
        default=default_runtime_device(),
        help="Model inference device (e.g. cuda, mps, cpu).",
    )
    _add(
        runtime,
        "model_precision",
        choices=["fp32", "bf16"],
        help="Model precision for weights/compute.",
    )
    _add(
        runtime,
        "codec_device",
        default=default_runtime_device(),
        help="Codec device for reference encode/decode (e.g. cuda, mps, cpu).",
    )
    _add(
        runtime,
        "codec_precision",
        choices=["fp32", "bf16"],
        help="Codec precision for weights/compute.",
    )
    _add_flag(
        runtime,
        "codec_deterministic_encode",
        help="Use deterministic DACVAE encode path (default: enabled).",
    )
    _add_flag(
        runtime,
        "codec_deterministic_decode",
        help="Use deterministic DACVAE decode path (default: enabled).",
    )
    _add(runtime, "codec_repo")
    _add_flag(
        runtime,
        "split_rare_tokens",
        help=(
            "Encode the text without rare long tokens of the modernbert-ja-310m tokenizer, "
            "which the model can misread; captions and annotation tags are unaffected. "
            "The rule was tuned by listening tests on v4.1 Small and is not yet evaluated "
            "on v5 (default: disabled; an error for checkpoints with another tokenizer)."
        ),
    )
    _add_flag(
        runtime,
        "enable_watermark",
        help=(
            "Apply the SilentCipher watermark to generated audio when the backend is "
            "available (default: enabled, matching the upstream runtime behavior; "
            "--no-enable-watermark keeps the audio unmarked)."
        ),
    )

    text = parser.add_argument_group("text and captions")
    _add(text, "text", required=True)
    _add(
        text,
        "voice_caption",
        help="Voice description; mutually exclusive with speaker references.",
    )
    _add(text, "style_caption")
    _add(
        text,
        "max_text_len",
        type=int,
        help=(
            "Maximum token length for text conditioning. "
            "Defaults to the max_text_len stored in the checkpoint, else the training default."
        ),
    )
    _add(text, "max_voice_len", type=int)
    _add(text, "max_style_len", type=int)
    _add(
        text,
        "lora_adapter",
        help=(
            "Optional PEFT LoRA adapter directory to load dynamically for this inference run. "
            "The adapter is applied at runtime and is not merged into the base checkpoint."
        ),
    )
    _add(
        text,
        "lora_scale",
        type=float,
        help=(
            "Multiplier for the loaded adapter's own per-module scaling "
            "(1.0 = as saved; a fork extension matching the legacy v1〜v4 runtime)."
        ),
    )
    _add(
        text,
        "lora_disabled_modules",
        type=_parse_module_list,
        metavar="MODULE[,MODULE...]",
        help=(
            "Comma-separated full module names of the loaded adapter to switch off for "
            "this run (names as in model.named_modules(); a fork extension)."
        ),
    )

    reference = parser.add_argument_group("speaker reference").add_mutually_exclusive_group()
    _add(reference, "ref_wav", help="Reference waveform path for speaker conditioning.")
    _add(
        reference,
        "ref_wavs",
        nargs="+",
        metavar="PATH",
        help=(
            "Reference waveform paths to encode separately and concatenate in input order "
            "before applying the checkpoint's maximum reference length."
        ),
    )
    _add(reference, "ref_latent", help="Reference latent (.pt) path for speaker conditioning.")
    _add(
        reference,
        "ref_latents",
        nargs="+",
        metavar="PATH",
        help=(
            "Reference latent (.pt) paths to concatenate in input order before applying "
            "the checkpoint's maximum reference length."
        ),
    )
    _add(
        reference,
        "ref_embed",
        help="Speaker Inversion embedding (.speaker.safetensors) path for speaker conditioning.",
    )

    reference_options = parser.add_argument_group("reference audio processing")
    _add(
        reference_options,
        "max_ref_seconds",
        type=float,
        help=(
            "Maximum reference duration in seconds. By default, use the cap the checkpoint "
            "was trained with. Set <=0 to disable the cap."
        ),
    )
    _add(
        reference_options,
        "ref_normalize_db",
        type=_parse_optional_float,
        help=(
            "Target loudness (dB/LUFS-like) for reference audio before DACVAE encode "
            "(e.g. -16.0). Set to 'none' to disable. Default: -16."
        ),
    )
    _add_flag(
        reference_options,
        "ref_ensure_max",
        help=(
            "Scale reference audio down only when peak exceeds 1.0 after optional loudness "
            "normalization. Effective only when --ref-normalize-db is none/null/off "
            "(default: enabled)."
        ),
    )

    continuation = parser.add_argument_group("continuation")
    _add(
        continuation,
        "original_text",
        help="Transcript of continuation audio; --text is the new text",
    )
    _add(continuation, "continuation_wav")
    _add(continuation, "continuation_latent")

    length = parser.add_argument_group("length")
    _add(
        length,
        "seconds",
        type=float,
        help=(
            "Manual output duration in seconds. If omitted, the Duration Predictor sets it; "
            "required for checkpoints without a trained Duration Predictor."
        ),
    )
    _add(
        length,
        "max_seconds",
        type=float,
        help="Upper bound for generated audio (default and maximum: the training clip length).",
    )
    _add(
        length,
        "duration_scale",
        type=float,
        help="Scale predicted duration when --seconds is omitted (>1 longer, <1 shorter).",
    )

    sampling = parser.add_argument_group("sampling")
    _add(
        sampling,
        "num_steps",
        type=int,
        help="Sampling steps. Defaults to 40 for RF and 4 for MeanFlow checkpoints.",
    )
    _add(
        sampling,
        "seed",
        type=int,
        help="Sampling seed. If omitted, a random seed is generated per request.",
    )
    _add(
        sampling,
        "num_candidates",
        type=int,
        help="Number of candidates to generate in a single batched sampling pass.",
    )
    _add(
        sampling,
        "t_schedule_mode",
        choices=["linear", "sway"],
        help="Timestep schedule for RF Euler sampling.",
    )
    _add(
        sampling,
        "sway_coeff",
        type=float,
        help="Sway Sampling coefficient used when --t-schedule-mode=sway.",
    )
    _add(
        sampling,
        "truncation_factor",
        type=float,
        help=(
            "Scale initial Gaussian noise before Euler sampling "
            "(e.g., 0.8 flat / 0.9 sharp). Default: disabled."
        ),
    )
    _add(
        sampling,
        "rescale_k",
        type=float,
        help=(
            "Temporal score rescaling k (Xu et al., 2025). "
            "Set together with --rescale-sigma. Default: disabled."
        ),
    )
    _add(
        sampling,
        "rescale_sigma",
        type=float,
        help=(
            "Temporal score rescaling sigma (Xu et al., 2025). "
            "Set together with --rescale-k. Default: disabled."
        ),
    )
    _add_flag(
        sampling,
        "context_kv_cache",
        help=(
            "Precompute per-layer text/speaker context K/V projections for faster sampling "
            "(default: enabled)."
        ),
    )

    guidance = parser.add_argument_group("classifier-free guidance (RF checkpoints)")
    _add(
        guidance,
        "cfg_guidance_mode",
        choices=["independent", "alternating"],
        help=(
            "CFG formulation. "
            "'independent': each enabled condition uses its own uncond pass, "
            "'alternating': alternate enabled condition unconds each step."
        ),
    )
    _add(guidance, "cfg_scale_text", type=float)
    _add(guidance, "cfg_scale_speaker", type=float)
    _add(guidance, "cfg_scale_voice", type=float)
    _add(guidance, "cfg_scale_style", type=float)
    _add(
        guidance,
        "cfg_scale_tag",
        type=float,
        help="RF guidance for all annotation tags together.",
    )
    _add(guidance, "cfg_min_t", type=float)
    _add(guidance, "cfg_max_t", type=float)
    for name in ("voice", "style", "tag"):
        _add(
            guidance,
            f"cfg_min_t_{name}",
            type=float,
            help=f"RF: {name} guidance starts at this t (t=1 is noise; text/ref use --cfg-min-t).",
        )
    _add(
        guidance,
        "speaker_kv_scale",
        type=float,
        help=(
            "Force-speaker mode: scale speaker K/V projections by this factor (>1 strengthens speaker identity). "
            "Default: disabled."
        ),
    )
    _add(
        guidance,
        "speaker_kv_min_t",
        type=float,
        default=0.9,
        help=(
            "Disable speaker KV scaling after crossing this timestep threshold "
            "(applies while t >= value). Default: 0.9."
        ),
    )
    _add(
        guidance,
        "speaker_kv_max_layers",
        type=int,
        help="Apply speaker KV scaling only to first N diffusion layers (default: all layers).",
    )
    _add(
        guidance,
        "speaker_uncond_mode",
        choices=["mask", "noise"],
        help=(
            "Unconditional speaker embedding formulation. "
            "'mask': zero out the embedding (default, lower VRAM). "
            "'noise': replace with Gaussian noise of the same stddev as the reference embedding."
        ),
    )

    decoding = parser.add_argument_group("decoding")
    _add(
        decoding,
        "decode_mode",
        choices=["sequential", "batch"],
        help=(
            "Codec decode mode. "
            "'sequential': decode each candidate one-by-one (lower VRAM), "
            "'batch': decode all candidates at once (faster, higher VRAM)."
        ),
    )
    _add_flag(
        decoding,
        "trim_tail",
        help=(
            "Trim trailing near-zero latent region with Echo-style flattening heuristic "
            "(default: enabled)."
        ),
    )
    _add(decoding, "tail_window_size", type=int)
    _add(decoding, "tail_std_threshold", type=float)
    _add(decoding, "tail_mean_threshold", type=float)
    return parser


def unmapped_names(args: argparse.Namespace) -> set[str]:
    """Names that break the option-to-field mapping: parsed options that set no field, and
    fields that no option sets. Empty when the parser is consistent."""
    parsed = set(vars(args))
    key_fields = {field.name for field in fields(RuntimeKey)}
    request_fields = {field.name for field in fields(SamplingRequest)}
    stray = parsed - key_fields - request_fields - CLI_ONLY_OPTIONS
    unset = (key_fields | request_fields) - parsed - FIELDS_WITHOUT_OPTION
    return stray | unset | (key_fields & request_fields)


def _fields_from_args(cls, args: argparse.Namespace) -> dict:
    """The parsed options that are fields of the dataclass ``cls``."""
    return {
        field.name: getattr(args, field.name) for field in fields(cls) if hasattr(args, field.name)
    }


def _main_v5(argv: list[str]) -> None:
    args = build_parser().parse_args(argv)
    if args.speaker_kv_scale is None:
        # The threshold belongs to the scaling; without it the request leaves it unset.
        args.speaker_kv_min_t = None

    key = RuntimeKey(
        **{**_fields_from_args(RuntimeKey, args), "checkpoint": _resolve_checkpoint_path(args)}
    )
    runtime = InferenceRuntime.from_key(key)
    result = runtime.synthesize(
        SamplingRequest(**_fields_from_args(SamplingRequest, args)), log_fn=None
    )

    print(f"[seed] used_seed: {result.used_seed}")
    if int(args.num_candidates) == 1:
        out_path = save_wav(args.output_wav, result.audio, result.sample_rate)
        print(f"Saved: {out_path}")
    else:
        base_path = Path(str(args.output_wav))
        suffix = base_path.suffix if base_path.suffix else ".wav"
        for i, audio in enumerate(result.audios, start=1):
            out_path = base_path.with_name(f"{base_path.stem}_{i:03d}{suffix}")
            saved = save_wav(out_path, audio, result.sample_rate)
            print(f"Saved[{i}]: {saved}")
    if args.show_timings:
        _print_timings(result.stage_timings, result.total_to_decode)


# ══════════════════════════════════════════════════════════════════════════════
# v1〜v4 レガシー系（フォーク版 CLI; irodori_tts.legacy_v4 使用、オプション仕様は変更なし）
# ══════════════════════════════════════════════════════════════════════════════


def _build_legacy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inference for Irodori-TTS.")
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument(
        "--checkpoint",
        default=None,
        help="Local model checkpoint path (.pt or .safetensors).",
    )
    checkpoint_group.add_argument(
        "--hf-checkpoint",
        default=None,
        help=(
            "Hugging Face model repo id or repo/subfolder containing model.safetensors "
            "(e.g. your-org/your-model or your-org/your-model/int8-weight-only)."
        ),
    )
    parser.add_argument(
        "--lora-adapter",
        default=None,
        help=(
            "Optional PEFT LoRA adapter directory to load dynamically for this inference run. "
            "The adapter is applied at runtime and is not merged into the base checkpoint."
        ),
    )
    parser.add_argument("--text", required=True)
    parser.add_argument(
        "--caption",
        default=None,
        help="Optional caption/style-control text for caption-enabled voice-design checkpoints.",
    )
    parser.add_argument("--output-wav", default="output.wav")
    parser.add_argument(
        "--model-device",
        default=default_runtime_device(),
        help="Model inference device (e.g. cuda, mps, cpu).",
    )
    parser.add_argument(
        "--model-precision",
        choices=["fp32", "bf16"],
        default="fp32",
        help="Model precision for weights/compute.",
    )
    parser.add_argument(
        "--codec-device",
        default=default_runtime_device(),
        help="Codec device for reference encode/decode (e.g. cuda, mps, cpu).",
    )
    parser.add_argument(
        "--codec-precision",
        choices=["fp32", "bf16"],
        default="fp32",
        help="Codec precision for weights/compute.",
    )
    parser.add_argument(
        "--codec-deterministic-encode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic DACVAE encode path (default: enabled).",
    )
    parser.add_argument(
        "--codec-deterministic-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic DACVAE decode path (default: enabled).",
    )
    parser.add_argument(
        "--enable-watermark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable DACVAE watermark branch during decode (default: disabled).",
    )
    parser.add_argument(
        "--max-ref-seconds",
        type=float,
        default=None,
        help=(
            "Maximum reference duration in seconds. By default, use the checkpoint "
            "recommendation (30 seconds for legacy checkpoints). Set <=0 to disable the cap."
        ),
    )
    parser.add_argument(
        "--ref-normalize-db",
        type=_parse_optional_float,
        default=-16.0,
        help=(
            "Target loudness (dB/LUFS-like) for reference audio before DACVAE encode "
            "(e.g. -16.0). Set to 'none' to disable. Default: -16."
        ),
    )
    parser.add_argument(
        "--ref-ensure-max",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Scale reference audio down only when peak exceeds 1.0 after optional loudness "
            "normalization. Effective only when --ref-normalize-db is none/null/off "
            "(default: enabled)."
        ),
    )
    parser.add_argument("--codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim")
    parser.add_argument(
        "--lora-path",
        default=None,
        help="LoRAアダプタフォルダパス (adapter_config.json を含むディレクトリ)。省略時はベースモデルのみ使用。",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRAスケール (0.0=無効 / 1.0=標準 / >1.0=強調)。デフォルト: 1.0。",
    )
    parser.add_argument(
        "--lora-disabled-modules",
        default="",
        help="LoRAを無効にするモジュール名のカンマ区切りリスト (例: blocks.0.attention)。省略時は全モジュール有効。",
    )
    parser.add_argument(
        "--max-text-len",
        type=int,
        default=None,
        help=(
            "Maximum token length for text conditioning. "
            "Defaults to checkpoint metadata max_text_len when available, else 256."
        ),
    )
    parser.add_argument(
        "--max-caption-len",
        type=int,
        default=None,
        help=(
            "Maximum token length for caption conditioning. "
            "Defaults to checkpoint metadata max_caption_len when available, else max_text_len."
        ),
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Sampling steps. Defaults to 40 for RF and 4 for MeanFlow checkpoints.",
    )
    parser.add_argument(
        "--t-schedule-mode",
        choices=["linear", "sway"],
        default="linear",
        help="Timestep schedule for RF Euler sampling.",
    )
    parser.add_argument(
        "--sway-coeff",
        type=float,
        default=-1.0,
        help="Sway Sampling coefficient used when --t-schedule-mode=sway.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help=(
            "Manual output duration in seconds. If omitted, duration-enabled checkpoints "
            "predict duration automatically; older checkpoints fall back to 30s."
        ),
    )
    parser.add_argument(
        "--duration-scale",
        type=float,
        default=1.0,
        help="Scale predicted duration when --seconds is omitted (>1 longer, <1 shorter).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=1,
        help="Number of candidates to generate in a single batched sampling pass.",
    )
    parser.add_argument(
        "--decode-mode",
        choices=["sequential", "batch"],
        default="sequential",
        help=(
            "Codec decode mode. "
            "'sequential': decode each candidate one-by-one (lower VRAM), "
            "'batch': decode all candidates at once (faster, higher VRAM)."
        ),
    )
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile for core inference methods (default: disabled).",
    )
    parser.add_argument(
        "--compile-dynamic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use dynamic=True for torch.compile (default: disabled).",
    )
    parser.add_argument("--cfg-scale-text", type=float, default=3.0)
    parser.add_argument("--cfg-scale-caption", type=float, default=3.0)
    parser.add_argument("--cfg-scale-speaker", type=float, default=5.0)
    parser.add_argument(
        "--cfg-guidance-mode",
        choices=["independent", "joint", "alternating"],
        default="independent",
        help=(
            "CFG formulation. "
            "'independent': each enabled condition uses its own uncond pass, "
            "'joint': drop all enabled conditions together (2x NFE), "
            "'alternating': alternate enabled condition unconds each step."
        ),
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=None,
        help="Deprecated. If set, overrides --cfg-scale-text/--cfg-scale-caption/--cfg-scale-speaker.",
    )
    parser.add_argument("--cfg-min-t", type=float, default=0.5)
    parser.add_argument("--cfg-max-t", type=float, default=1.0)
    parser.add_argument(
        "--truncation-factor",
        type=float,
        default=None,
        help=(
            "Scale initial Gaussian noise before Euler sampling "
            "(e.g., 0.8 flat / 0.9 sharp). Default: disabled."
        ),
    )
    parser.add_argument(
        "--rescale-k",
        type=float,
        default=None,
        help=(
            "Temporal score rescaling k (Xu et al., 2025). "
            "Set together with --rescale-sigma. Default: disabled."
        ),
    )
    parser.add_argument(
        "--rescale-sigma",
        type=float,
        default=None,
        help=(
            "Temporal score rescaling sigma (Xu et al., 2025). "
            "Set together with --rescale-k. Default: disabled."
        ),
    )
    parser.add_argument(
        "--context-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Precompute per-layer text/speaker context K/V projections for faster sampling "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--speaker-kv-scale",
        type=float,
        default=None,
        help=(
            "Force-speaker mode: scale speaker K/V projections by this factor (>1 strengthens speaker identity). "
            "Default: disabled."
        ),
    )
    parser.add_argument(
        "--speaker-kv-min-t",
        type=float,
        default=0.9,
        help=(
            "Disable speaker KV scaling after crossing this timestep threshold "
            "(applies while t >= value). Default: 0.9."
        ),
    )
    parser.add_argument(
        "--speaker-kv-max-layers",
        type=int,
        default=None,
        help="Apply speaker KV scaling only to first N diffusion layers (default: all layers).",
    )
    parser.add_argument(
        "--speaker-uncond-mode",
        choices=["mask", "noise"],
        default="mask",
        help=(
            "Unconditional speaker embedding formulation for speaker-conditioned checkpoints. "
            "'mask': zero out the embedding (default, lower VRAM). "
            "'noise': replace with Gaussian noise of the same stddev as the reference embedding."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed. If omitted, a random seed is generated per request.",
    )
    parser.add_argument(
        "--trim-tail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Trim trailing near-zero latent region with Echo-style flattening heuristic "
            "(default: enabled)."
        ),
    )
    parser.add_argument("--tail-window-size", type=int, default=20)
    parser.add_argument("--tail-std-threshold", type=float, default=0.05)
    parser.add_argument("--tail-mean-threshold", type=float, default=0.1)
    parser.add_argument(
        "--show-timings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Print per-stage timings from post-model-load through latent decode (default: enabled)."
        ),
    )
    ref_group = parser.add_mutually_exclusive_group(required=False)
    ref_group.add_argument(
        "--ref-wav",
        default=None,
        help="Reference waveform path for speaker conditioning.",
    )
    ref_group.add_argument(
        "--ref-wavs",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "Reference waveform paths to encode separately and concatenate in input order "
            "before applying the checkpoint's maximum reference length. For v4-Small long-reference "
            "cloning, prefer multiple shorter clips from the same speaker; this matches training. "
            "A single uninterrupted long recording is accepted but has not been evaluated."
        ),
    )
    ref_group.add_argument(
        "--ref-latent",
        default=None,
        help="Reference latent (.pt) path for speaker conditioning.",
    )
    ref_group.add_argument(
        "--ref-latents",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "Reference latent (.pt) paths to concatenate in input order before applying "
            "the checkpoint's maximum reference length."
        ),
    )
    ref_group.add_argument(
        "--ref-embed",
        default=None,
        help=(
            "Speaker Inversion embedding (.speaker.safetensors) path for speaker conditioning. "
            "Speaker Inversion 学習で生成された話者埋め込みを直接指定する。"
        ),
    )
    ref_group.add_argument(
        "--no-ref",
        action="store_true",
        help=(
            "Run without speaker reference conditioning. Valid for text-only or "
            "text+caption-only inference even when the checkpoint supports speaker conditioning."
        ),
    )
    return parser


def _main_legacy(argv: list[str]) -> None:
    parser = _build_legacy_parser()
    args = parser.parse_args(argv)

    checkpoint_path = _resolve_checkpoint_path(args)

    # LoRAアダプタパスの検証
    lora_path: str | None = None
    if args.lora_path is not None:
        _lp = Path(str(args.lora_path))
        if not _lp.is_dir():
            raise FileNotFoundError(f"LoRAアダプタフォルダが見つかりません: {_lp}")
        if not (_lp / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"adapter_config.json が見つかりません: {_lp / 'adapter_config.json'}"
            )
        lora_path = str(_lp)
        print(f"[lora] adapter: {lora_path}", flush=True)
        print(f"[lora] scale: {args.lora_scale}", flush=True)

    runtime = LegacyInferenceRuntime.from_key(
        LegacyRuntimeKey(
            checkpoint=checkpoint_path,
            model_device=str(args.model_device),
            codec_repo=str(args.codec_repo),
            model_precision=str(args.model_precision),
            codec_device=str(args.codec_device),
            codec_precision=str(args.codec_precision),
            codec_deterministic_encode=bool(args.codec_deterministic_encode),
            codec_deterministic_decode=bool(args.codec_deterministic_decode),
            enable_watermark=bool(args.enable_watermark),
            compile_model=bool(args.compile_model),
            compile_dynamic=bool(args.compile_dynamic),
            lora_path=lora_path,
        )
    )
    if runtime.model_cfg.use_speaker_condition_resolved and not (
        args.no_ref
        or args.ref_wav is not None
        or args.ref_wavs is not None
        or args.ref_latent is not None
        or args.ref_latents is not None
        or args.ref_embed is not None
    ):
        parser.error(
            "speaker-conditioned checkpoints require one reference option or --no-ref."
        )
    use_speaker_for_request = bool(
        runtime.model_cfg.use_speaker_condition_resolved and not args.no_ref
    )
    cfg_scale_text, cfg_scale_caption, cfg_scale_speaker, scale_messages = resolve_cfg_scales(
        cfg_guidance_mode=str(args.cfg_guidance_mode),
        cfg_scale_text=float(args.cfg_scale_text),
        cfg_scale_caption=float(args.cfg_scale_caption),
        cfg_scale_speaker=float(args.cfg_scale_speaker),
        cfg_scale=float(args.cfg_scale) if args.cfg_scale is not None else None,
        use_caption_condition=bool(
            runtime.model_cfg.use_caption_condition
            and args.caption is not None
            and str(args.caption).strip() != ""
        ),
        use_speaker_condition=use_speaker_for_request,
    )
    for msg in scale_messages:
        print(msg)

    # lora_disabled_modules: カンマ区切り文字列 → tuple[str, ...]
    _lora_disabled_raw = str(args.lora_disabled_modules).strip()
    lora_disabled_modules: tuple[str, ...] = (
        tuple(m.strip() for m in _lora_disabled_raw.split(",") if m.strip())
        if _lora_disabled_raw else ()
    )

    result = runtime.synthesize(
        LegacySamplingRequest(
            text=str(args.text),
            caption=None if args.caption is None else str(args.caption),
            ref_wav=args.ref_wav,
            ref_wavs=args.ref_wavs,
            ref_latent=args.ref_latent,
            ref_latents=args.ref_latents,
            ref_embed=args.ref_embed,
            no_ref=bool(args.no_ref),
            ref_normalize_db=args.ref_normalize_db,
            ref_ensure_max=bool(args.ref_ensure_max),
            num_candidates=int(args.num_candidates),
            decode_mode=str(args.decode_mode),
            seconds=None if args.seconds is None else float(args.seconds),
            duration_scale=float(args.duration_scale),
            max_ref_seconds=float(args.max_ref_seconds)
            if args.max_ref_seconds is not None
            else None,
            max_text_len=None if args.max_text_len is None else int(args.max_text_len),
            max_caption_len=None if args.max_caption_len is None else int(args.max_caption_len),
            num_steps=None if args.num_steps is None else int(args.num_steps),
            cfg_scale_text=cfg_scale_text,
            cfg_scale_caption=cfg_scale_caption,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_guidance_mode=str(args.cfg_guidance_mode),
            cfg_scale=None,
            cfg_min_t=float(args.cfg_min_t),
            cfg_max_t=float(args.cfg_max_t),
            truncation_factor=None
            if args.truncation_factor is None
            else float(args.truncation_factor),
            rescale_k=None if args.rescale_k is None else float(args.rescale_k),
            rescale_sigma=None if args.rescale_sigma is None else float(args.rescale_sigma),
            context_kv_cache=bool(args.context_kv_cache),
            speaker_kv_scale=None
            if args.speaker_kv_scale is None
            else float(args.speaker_kv_scale),
            speaker_kv_min_t=None
            if args.speaker_kv_scale is None
            else float(args.speaker_kv_min_t),
            speaker_kv_max_layers=None
            if args.speaker_kv_max_layers is None
            else int(args.speaker_kv_max_layers),
            speaker_uncond_mode=str(args.speaker_uncond_mode),
            seed=None if args.seed is None else int(args.seed),
            t_schedule_mode=str(args.t_schedule_mode),
            sway_coeff=float(args.sway_coeff),
            trim_tail=bool(args.trim_tail),
            tail_window_size=int(args.tail_window_size),
            tail_std_threshold=float(args.tail_std_threshold),
            tail_mean_threshold=float(args.tail_mean_threshold),
            lora_adapter=None if args.lora_adapter is None else str(args.lora_adapter),
            lora_scale=float(args.lora_scale),
            lora_disabled_modules=lora_disabled_modules,
        ),
        log_fn=None,
    )

    print(f"[seed] used_seed: {result.used_seed}")
    if int(args.num_candidates) == 1:
        out_path = legacy_save_wav(args.output_wav, result.audio, result.sample_rate)
        print(f"Saved: {out_path}")
    else:
        base_path = Path(str(args.output_wav))
        suffix = base_path.suffix if base_path.suffix else ".wav"
        for i, audio in enumerate(result.audios, start=1):
            out_path = base_path.with_name(f"{base_path.stem}_{i:03d}{suffix}")
            saved = legacy_save_wav(out_path, audio, result.sample_rate)
            print(f"Saved[{i}]: {saved}")
    if args.show_timings:
        _print_timings(result.stage_timings, result.total_to_decode)


# ══════════════════════════════════════════════════════════════════════════════
# バージョンディスパッチ（フォーク拡張: チェックポイントの世代で系を選ぶ）
# ══════════════════════════════════════════════════════════════════════════════


def _bootstrap_parser() -> argparse.ArgumentParser:
    """Parse only the checkpoint source options, to classify the generation first."""
    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", default=None)
    group.add_argument("--hf-checkpoint", default=None)
    return parser


def _read_checkpoint_config(path: Path) -> dict | None:
    """チェックポイントに埋め込まれたモデル設定を読む。読めない・無い場合は None。"""
    try:
        if path.suffix.lower() == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
            raw = metadata.get("config_json")
            config = json.loads(raw) if raw else None
        else:
            import torch

            payload = torch.load(str(path), map_location="cpu", weights_only=False)
            config = payload.get("model_config") if isinstance(payload, dict) else None
    except Exception:
        return None
    return config if isinstance(config, dict) else None


def _print_combined_help() -> None:
    print("Irodori-TTS: the checkpoint's generation selects the options.")
    print("=== v5 (current) options ===")
    build_parser().print_help()
    print()
    print("=== legacy v1〜v4 options ===")
    _build_legacy_parser().print_help()


def main() -> None:
    argv = list(sys.argv[1:])
    boot, extra = _bootstrap_parser().parse_known_args(argv)

    if "--help" in extra or "-h" in extra:
        _print_combined_help()
        raise SystemExit(0)
    if boot.checkpoint is None and boot.hf_checkpoint is None:
        # 世代が決められない（チェックポイント未指定）→ 両系のヘルプを表示。
        _print_combined_help()
        raise SystemExit(2)

    # システム表記（フォーク版の版数。台帳: docs/version_management.md）
    for _line in model_version.fork_version_lines():
        print(_line)

    if boot.checkpoint is not None:
        checkpoint_path = Path(str(boot.checkpoint)).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    else:
        repo_id = str(boot.hf_checkpoint).strip()
        if repo_id == "":
            raise ValueError("hf_checkpoint must be non-empty.")
        checkpoint_path = Path(download_hf_checkpoint(repo_id))

    info = model_version.classify_model_version(_read_checkpoint_config(checkpoint_path))
    if info is not None and info.key != "v5":
        print(f"[infer] モデル世代: {info.label} → レガシーランタイム（v4系）")
        _main_legacy(argv)
    elif info is None and checkpoint_path.suffix.lower() == ".pt":
        # 設定を読み取れない .pt は上流の変換前学習チェックポイント。レガシー系で扱う。
        print("[infer] モデル設定を読み取れず（.pt）→ レガシーランタイム（v4系）")
        _main_legacy(argv)
    else:
        # v5、および設定を持たない .safetensors（v5 のエラー表示が正しいため v5 系で試す）。
        print(f"[infer] モデル世代: {info.label if info is not None else '未判定'} → v5ランタイム")
        _main_v5(argv)


if __name__ == "__main__":
    main()
