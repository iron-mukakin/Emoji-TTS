#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import gradio as gr
import yaml

# torch.nn.utils.weight_norm deprecation warning (from upstream deps) is noisy
# but currently harmless for inference.
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.nn\.utils\.weight_norm` is deprecated in favor of `torch\.nn\.utils\.parametrizations\.weight_norm`\.",
    category=FutureWarning,
    module=r"torch\.nn\.utils\.weight_norm",
)

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False
    pd = None  # type: ignore

from merge import (
    run_merge,
    scan_checkpoints_for_merge,
    get_default_base_path,
    LAYER_GROUPS,
)

from lora_merge import (
    run_lora_merge,
    run_lora_lora_merge,
    scan_lora_adapters_for_merge,
    peek_adapter_version,
)

# 量子化タブは世代ディスパッチ入口（ルート quantize_checkpoint.py、フォーク拡張 v5対応 5/6）を使う。
# 定数は v5/legacy 両モジュールで同一値のため上流側の irodori_tts.quantization から取る。
from irodori_tts.quantization import (
    DEFAULT_INT4_GROUP_SIZE,
    INT4_GROUP_SIZES,
    QUANTIZATION_CLI_CHOICES,
    QUANTIZATION_PROFILES,
)
from quantize_checkpoint import (
    default_output_path,
    quantize_checkpoint,
)

from irodori_tts.legacy_v4.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    clear_cached_runtime,
    default_runtime_device,
    get_cached_runtime,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    save_wav,
)

# v5ランタイム（上流由来）。ckpt の版数でディスパッチし、v4以前は legacy_v4 側を使う。
# 上流のキャッシュ（irodori_tts.inference_runtime 内部）は独立で、legacy とは共有しない。
from irodori_tts.inference_runtime import (
    RuntimeKey as V5RuntimeKey,
    SamplingRequest as V5SamplingRequest,
    clear_cached_runtime as clear_v5_runtime,
    get_cached_runtime as get_v5_cached_runtime,
    save_wav as save_wav_v5,
)
from irodori_tts import model_version
from irodori_tts.legacy_v4.gradio_emoji_palette import EMOJI_PALETTE_CSS, build_emoji_palette

import dataset_tools

# ─────────────────────────────────────────────────────────────────────────────
# パス定数
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).resolve().parent
CHECKPOINTS_DIR  = BASE_DIR / "checkpoints"
CONFIGS_DIR      = BASE_DIR / "configs"
LOGS_DIR         = BASE_DIR / "logs"
OUTPUTS_DIR      = BASE_DIR / "outputs_gradio"
LORA_DIR         = BASE_DIR / "lora"
DEFAULT_HF_REPO  = "Aratako/Irodori-TTS-v4.1-Small"
DEFAULT_CONFIG   = "train_v5_small_general.yaml"
DEFAULT_PREPARE_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
PREPARE_CODEC_REPO_CHOICES = [
    "Aratako/Semantic-DACVAE-Japanese-32dim",  # v2/v3/v4 (dim32)
    "facebook/dacvae-watermarked",             # v1 (dim128)
]
# 追加学習・LoRA のデフォルトベースモデル探索順（新しい世代から）
DEFAULT_BASE_MODEL_CANDIDATES = [
    "Aratako_Irodori-TTS-v5-Small",
    "Aratako_Irodori-TTS-v4.1-Small",
    "Aratako_Irodori-TTS-v4-Small",
    "Aratako_Irodori-TTS-500M-v3",
]
FIXED_SECONDS    = 30.0
DATASET_TOOLS    = BASE_DIR / "dataset_tools.py"
DEFAULT_DATASET_DIR = BASE_DIR / "my_dataset"
SPEAKERS_DIR        = BASE_DIR / "speakers"

# GUI設定置き場（システムプロンプトの初期txtはリポジトリ同梱、一時設定ファイルはgit外）
GUI_SETTING_DIR           = BASE_DIR / "gui_setting"
GUI_SETTINGS_TEMP         = GUI_SETTING_DIR / "gui_settings_temp.json"
DEFAULT_EMOJI_PROMPT_FILE = dataset_tools.DEFAULT_EMOJI_PROMPT_FILE
DEFAULT_VOICE_PROMPT_FILE = dataset_tools.DEFAULT_VOICE_PROMPT_FILE
DEFAULT_TAG_PROMPT_FILE   = dataset_tools.DEFAULT_TAG_PROMPT_FILE

# ─────────────────────────────────────────────────────────────────────────────
# グローバルプロセス管理（学習・前処理の排他制御）
# ─────────────────────────────────────────────────────────────────────────────
_proc_lock  = threading.Lock()
_active_proc: subprocess.Popen | None = None
_active_log_path: Path | None = None


# ─────────────────────────────────────────────────────────────────────────────
# 共通ユーティリティ
# ─────────────────────────────────────────────────────────────────────────────

def _scan_checkpoints() -> list[str]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = sorted([
        *CHECKPOINTS_DIR.glob("**/*.pt"),
        *CHECKPOINTS_DIR.glob("**/*.safetensors"),
    ])
    result = []
    for p in candidates:
        parts = p.relative_to(CHECKPOINTS_DIR).parts
        if parts[0] in {"codecs", "tokenizers"}:
            continue
        result.append(str(p))
    return result


def _scan_configs() -> list[str]:
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(str(p) for p in CONFIGS_DIR.glob("*.yaml")) + \
           sorted(str(p) for p in CONFIGS_DIR.glob("*.yml"))


_METRICS_JSONL_NAMES = {"metrics_log.jsonl", "lora_metrics_log.jsonl"}

def _scan_manifests() -> list[str]:
    _manifest_dir = BASE_DIR / "my_manifest"
    _manifest_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        str(p) for p in _manifest_dir.glob("*.jsonl")
        if p.name not in _METRICS_JSONL_NAMES
    )


def _scan_train_checkpoints() -> list[str]:
    result = []
    for p in BASE_DIR.glob("**/*.pt"):
        if p.stat().st_size > 1024 * 1024:
            result.append(str(p))
    return sorted(result)


def _scan_lora_adapters() -> list[str]:
    """adapter_config.json と adapter_model.safetensors/.bin の両方が存在するフォルダを列挙。"""
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    _ADAPTER_STATES = ("adapter_model.safetensors", "adapter_model.bin")
    result = []
    for p in sorted(LORA_DIR.rglob("adapter_config.json")):
        parent = p.parent
        if any((parent / s).is_file() for s in _ADAPTER_STATES):
            result.append(str(parent))
    return result


def _scan_lora_full_adapters() -> list[str]:
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    result = []
    for p in sorted(LORA_DIR.rglob("adapter_config.json")):
        if p.parent.name.endswith("_full"):
            result.append(str(p.parent))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# スピーカーライブラリ ユーティリティ
# ─────────────────────────────────────────────────────────────────────────────

def _scan_speakers() -> list[str]:
    """speakers/ 配下のキャラクター名を列挙（ref.pt が存在するフォルダのみ）。"""
    SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
    return ["（使用しない）"] + sorted(
        d.name for d in SPEAKERS_DIR.iterdir()
        if d.is_dir() and (d / "ref.pt").exists()
    )


def _scan_speaker_inversion_embeds() -> list[str]:
    """*.speaker.safetensors（Speaker Inversion 学習出力）を列挙。"""
    result: list[str] = []
    for root in (OUTPUTS_DIR, CHECKPOINTS_DIR):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.speaker.safetensors")):
            result.append(str(p))
    return result


def _run_create_speaker(
    char_name: str,
    wav_path: str,
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
) -> str:
    """参照WAVをDACVAEエンコードして speakers/{char_name}/ に3ファイルを生成する。"""
    import shutil
    import torch
    import torchaudio

    char_name = str(char_name).strip()
    if not char_name:
        return "エラー: キャラクター名を入力してください。"
    if not wav_path or not Path(wav_path).is_file():
        return "エラー: WAVファイルを選択してください。"

    # ── ガードレール: キャッシュ済み runtime を直接使用（世代ディスパッチ） ──────
    # get_cached_runtime() による暗黙の再ロードを防止する。
    # 選択中チェックポイントの世代に対応するキャッシュ（v5 と legacy_v4 は独立）を参照し、
    # 未ロードの場合はエラーを返す。キャッシュ済みの場合は codec_repo も含めてそのまま流用する。
    # （フォーク拡張: v5対応 5/6）
    _ckpt_raw = str(checkpoint).strip()
    _spk_generation = _peek_model_version_from_checkpoint(_ckpt_raw)
    if _spk_generation == "v5":
        from irodori_tts.inference_runtime import (
            _RUNTIME_CACHE_KEY as _V5_RUNTIME_CACHE_KEY,
            _RUNTIME_CACHE_VALUE as _V5_RUNTIME_CACHE_VALUE,
        )
        _cached_runtime = _V5_RUNTIME_CACHE_VALUE
        _cached_key = _V5_RUNTIME_CACHE_KEY
    else:
        from irodori_tts.legacy_v4.inference_runtime import _RUNTIME_CACHE_KEY, _RUNTIME_CACHE_VALUE
        _cached_runtime = _RUNTIME_CACHE_VALUE
        _cached_key = _RUNTIME_CACHE_KEY

    if _cached_runtime is None or _cached_key is None:
        return (
            "エラー: 選択中のチェックポイントに対応するモデルが読み込まれていません。\n"
            "（v5 と v1〜v4 のランタイムは別々にキャッシュされます）\n"
            "推論タブで同じチェックポイントを選択して「📥 モデル読み込み」ボタンを押してください。"
        )

    # checkpoint / device / precision の一致確認（codec_repo はキャッシュから自動使用）
    try:
        if _spk_generation == "v5":
            # v5 の RuntimeKey にはウォーターマーク・LoRA・compile フィールドが無い
            # （推論タブの _load_model_v5 と同じ組み立て）。
            runtime_key = V5RuntimeKey(
                checkpoint=_resolve_checkpoint_path_infer(_ckpt_raw),
                model_device=str(model_device),
                codec_repo=_cached_key.codec_repo,
                model_precision=str(model_precision),
                codec_device=str(codec_device),
                codec_precision=str(codec_precision),
                split_rare_tokens=getattr(_cached_key, "split_rare_tokens", False),
            )
        else:
            runtime_key = _build_runtime_key(
                checkpoint, model_device, model_precision,
                codec_device, codec_precision, False, "（なし）",
                codec_repo=_cached_key.codec_repo,
            )
    except Exception as e:
        return f"エラー: チェックポイントパスが無効です。\n{e}"

    _codec_fields = ("checkpoint", "model_device", "codec_repo", "model_precision",
                     "codec_device", "codec_precision")
    _mismatch = [
        f for f in _codec_fields
        if getattr(_cached_key, f, None) != getattr(runtime_key, f, None)
    ]
    if _mismatch:
        return (
            f"エラー: 現在読み込み中のモデル設定と登録パネルの設定が一致しません。\n"
            f"不一致フィールド: {', '.join(_mismatch)}\n"
            "推論タブの設定と一致させてから「📥 モデル読み込み」を実行してください。"
        )

    codec = _cached_runtime.codec

    # モデルバージョン情報を取得してログに含める
    ldim = int(_cached_runtime.model_cfg.latent_dim)
    version_label = _model_version_label(_cached_runtime.model_cfg)

    try:
        wav, sr = torchaudio.load(wav_path)
    except Exception as e:
        return f"エラー: WAV読み込み失敗: {e}"

    # モノラル化
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # 最大30秒トリム
    max_samples = int(30.0 * sr)
    trimmed = wav.shape[1] > max_samples
    if trimmed:
        wav = wav[:, :max_samples]

    duration_sec = round(wav.shape[1] / sr, 2)

    try:
        with torch.inference_mode():
            latent = codec.encode_waveform(wav.unsqueeze(0), sample_rate=sr).cpu()
    except Exception as e:
        return f"エラー: DACVAEエンコード失敗: {e}"

    out_dir = SPEAKERS_DIR / char_name
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(wav_path, out_dir / "ref.wav")
    torch.save(latent, out_dir / "ref.pt")
    (out_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": char_name,
                "duration_sec": duration_sec,
                "latent_shape": list(latent.shape),
                "source_wav": str(wav_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    msg = f"✅ 登録完了: speakers/{char_name}/\n"
    msg += f"  ref.wav / ref.pt / profile.json\n"
    msg += f"  潜在 shape: {tuple(latent.shape)}  ({duration_sec}秒)\n"
    msg += f"  使用モデル: {version_label} (latent_dim={ldim}, codec={_cached_key.codec_repo})"
    if trimmed:
        msg += "\n  （30秒にトリム済み）"
    return msg


# ─────────────────────────────────────────────────────────────────────────────
# LoRAプリセット用ユーティリティ  ← 追加
# ─────────────────────────────────────────────────────────────────────────────

def _scan_lora_configs() -> list[str]:
    """configs/ 配下のYAMLのうち 'lora' セクションを持つものを列挙。"""
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    result = []
    for p in sorted(CONFIGS_DIR.glob("*.yaml")) + sorted(CONFIGS_DIR.glob("*.yml")):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            if "lora" in data:
                result.append(str(p))
        except Exception:
            pass
    return result


def _lora_config_from_ui(
    base_model, manifest, output_dir, run_name,
    lora_rank, lora_alpha, lora_dropout, target_modules,
    save_mode, attention_backend,
    use_early_stopping, es_patience, es_min_delta,
    use_ema, ema_decay,
    resume_enabled, resume_lora_path,
    batch_size, grad_accum, lr, optimizer,
    lr_scheduler, warmup_steps,
    max_steps, save_every, log_every,
    valid_ratio, valid_every,
    wandb_enabled, wandb_project, wandb_run_name,
    seed,
    model_version_choice="auto",
    modules_to_save="auto",
    grad_checkpoint=False, grad_ckpt_store_every=0,
    resource_logging=True,
) -> dict:
    return {
        "lora": {
            "lora_rank": int(lora_rank),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": str(target_modules),
            "modules_to_save": str(modules_to_save),
            "model_version": str(model_version_choice),
            "save_mode": str(save_mode),
            "attention_backend": str(attention_backend),
            "use_early_stopping": bool(use_early_stopping),
            "es_patience": int(es_patience),
            "es_min_delta": float(es_min_delta),
            "use_ema": bool(use_ema),
            "ema_decay": float(ema_decay),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr": float(lr),
            "optimizer": str(optimizer),
            "lr_scheduler": str(lr_scheduler),
            "warmup_steps": int(warmup_steps),
            "max_steps": int(max_steps),
            "save_every": int(save_every),
            "log_every": int(log_every),
            "valid_ratio": float(valid_ratio),
            "valid_every": int(valid_every),
            "wandb_enabled": bool(wandb_enabled),
            "wandb_project": str(wandb_project) if wandb_project else "",
            "wandb_run_name": str(wandb_run_name) if wandb_run_name else "",
            "seed": int(seed),
            "grad_checkpoint": bool(grad_checkpoint),
            "grad_ckpt_store_every": int(grad_ckpt_store_every),
            "resource_logging": bool(resource_logging),
        }
    }


def _save_lora_config(config_name: str, data: dict) -> str:
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    p = Path(config_name)
    if not p.suffix:
        p = p.with_suffix(".yaml")
    if not p.is_absolute():
        p = CONFIGS_DIR / p.name
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    return f"保存しました: {p}"


def _load_lora_config(config_path: str) -> dict:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return data.get("lora", {})


def _load_lora_preset(config_path: str):
    if not config_path:
        return (
            16, 32.0, 0.05, "auto",
            "EMAのみ", "sdpa",
            False, 3, 0.01,
            True, 0.9999,
            4, 1, 1e-4, "adamw",
            "none", 0,
            1000, 100, 10,
            0.0, 100,
            False, "", "",
            0,
            "auto", "auto",
            False, 0,
            True,
        )
    cfg = _load_lora_config(config_path)
    def g(k, fb):
        return cfg.get(k, fb)
    return (
        g("lora_rank", 16),
        g("lora_alpha", 32.0),
        g("lora_dropout", 0.05),
        g("target_modules", "auto"),
        g("save_mode", "EMAのみ"),
        g("attention_backend", "sdpa"),
        g("use_early_stopping", False),
        g("es_patience", 3),
        g("es_min_delta", 0.01),
        g("use_ema", True),
        g("ema_decay", 0.9999),
        g("batch_size", 4),
        g("grad_accum", 1),
        g("lr", 1e-4),
        g("optimizer", "adamw"),
        g("lr_scheduler", "none"),
        g("warmup_steps", 0),
        g("max_steps", 1000),
        g("save_every", 100),
        g("log_every", 10),
        g("valid_ratio", 0.0),
        g("valid_every", 100),
        g("wandb_enabled", False),
        g("wandb_project", "") or "",
        g("wandb_run_name", "") or "",
        g("seed", 0),
        g("model_version", "auto"),
        g("modules_to_save", "auto"),
        g("grad_checkpoint", False), g("grad_ckpt_store_every", 0),
        g("resource_logging", True),
    )


def _save_lora_preset(name: str, *cfg_args):
    cfg_data = _lora_config_from_ui(*cfg_args)
    return _save_lora_config(name, cfg_data)


# ─────────────────────────────────────────────────────────────────────────────
# 以降は元のコードと同じ（_ensure_default_model から build_ui まで）
# ─────────────────────────────────────────────────────────────────────────────

def _default_base_checkpoint() -> str:
    """追加学習・LoRA既定のベースモデルパス（存在する最新世代）。無ければ先頭候補（v5-Small）想定パス。"""
    for name in DEFAULT_BASE_MODEL_CANDIDATES:
        candidate = CHECKPOINTS_DIR / name / "model.safetensors"
        if candidate.is_file():
            return str(candidate)
    return str(CHECKPOINTS_DIR / DEFAULT_BASE_MODEL_CANDIDATES[0] / "model.safetensors")


def _model_version_info_from_cfg(model_cfg):
    """ModelConfig（dataclass）からモデル世代情報を取得。判定不能なら None。"""
    cfg_dict = {
        "latent_dim": getattr(model_cfg, "latent_dim", None),
        "text_encoder_type": getattr(model_cfg, "text_encoder_type", None),
        "use_duration_predictor": getattr(model_cfg, "use_duration_predictor", False),
        "use_caption_condition": getattr(model_cfg, "use_caption_condition", False),
    }
    # v5 の ModelConfig には prefix_dim がある（v1〜v4 の config にはこのキーは無い）。
    # classify_model_version はキーの存在で v5 判定するため、v4 系ではキー自体を追加しない。
    prefix_dim = getattr(model_cfg, "prefix_dim", None)
    if prefix_dim is not None:
        cfg_dict["prefix_dim"] = prefix_dim
    return model_version.classify_model_version(cfg_dict)


def _model_version_label(model_cfg) -> str:
    """UI表示用の短いバージョンラベル（例: v4-Small/v4.1-Small）。"""
    info = _model_version_info_from_cfg(model_cfg)
    if info is not None:
        return info.label
    ldim = int(getattr(model_cfg, "latent_dim", 0))
    return f"unknown(dim={ldim})"


def _detect_model_version_from_runtime() -> tuple[str, str, int] | None:
    """キャッシュ済み runtime からモデルバージョン情報を取得する。
    戻り値: (version_label, codec_repo, latent_dim) または None"""
    from irodori_tts.legacy_v4.inference_runtime import _RUNTIME_CACHE_VALUE
    runtime = _RUNTIME_CACHE_VALUE
    if runtime is None:
        return None
    ldim = int(runtime.model_cfg.latent_dim)
    version = _model_version_label(runtime.model_cfg)
    return version, runtime.key.codec_repo, ldim


def _runtime_condition_flags() -> tuple[bool, bool]:
    """読み込み済みモデルの (caption_enabled, speaker_enabled) を返す。

    caption-only モデル（v2-VoiceDesign等、上流README: "caption-only and intentionally
    ignores speaker/reference conditioning"）は speaker_enabled=False になる。
    v4系は caption+speaker の両方が True（参照音声・キャプション併用可）。
    """
    from irodori_tts.legacy_v4.inference_runtime import _RUNTIME_CACHE_VALUE

    runtime = _RUNTIME_CACHE_VALUE
    if runtime is None:
        return False, False
    cfg = runtime.model_cfg
    caption_enabled = bool(getattr(cfg, "use_caption_condition", False))
    speaker_enabled = bool(getattr(cfg, "use_speaker_condition_resolved", False))
    return caption_enabled, speaker_enabled


def _codec_repo_for_latent_dim(latent_dim: int) -> str:
    """latent_dim からデフォルト codec_repo を返す。"""
    if latent_dim == 32:
        return "Aratako/Semantic-DACVAE-Japanese-32dim"
    return "facebook/dacvae-watermarked"


def _validate_lora_compat_ui(lora_adapter: str) -> str:
    """
    LoRAアダプタとロード済みモデルの互換性をUIから検証する。
    戻り値: 状態メッセージ文字列（エラー時は ❌ プレフィックス）
    """
    import json as _json
    if not lora_adapter or lora_adapter.strip() in ("", "（なし）"):
        return ""

    lp = Path(lora_adapter.strip())
    if not lp.is_dir():
        return f"❌ フォルダが存在しません: {lp}"

    adapter_config_path = lp / "adapter_config.json"
    if not adapter_config_path.is_file():
        return "❌ adapter_config.json が見つかりません。"

    _ADAPTER_STATES = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((lp / s).is_file() for s in _ADAPTER_STATES):
        return "❌ adapter_model.safetensors / adapter_model.bin が見つかりません。"

    # 本家版 vs フォーク版の識別
    try:
        adapter_cfg = _json.loads(adapter_config_path.read_text(encoding="utf-8"))
    except Exception as e:
        return f"❌ adapter_config.json の読み込みに失敗: {e}"

    has_metadata = (lp / "irodori_lora_metadata.json").is_file()
    target_modules = adapter_cfg.get("target_modules")
    is_upstream = has_metadata or (
        isinstance(target_modules, str) and target_modules.startswith("^")
    )
    origin_label = "本家版" if is_upstream else "フォーク版"

    # ロード済みモデルとの latent_dim 照合
    info = _detect_model_version_from_runtime()
    if info is None:
        return f"⚠️ {origin_label}アダプタ検出。モデル未読み込みのため latent_dim 照合をスキップ。"

    version_label, _, ldim = info
    adapter_st_path = lp / "adapter_model.safetensors"
    if adapter_st_path.is_file():
        try:
            from safetensors import safe_open as _safe_open
            from irodori_tts.legacy_v4.inference_runtime import _RUNTIME_CACHE_VALUE
            runtime = _RUNTIME_CACHE_VALUE
            expected_patched = ldim * int(runtime.model_cfg.latent_patch_size)

            with _safe_open(str(adapter_st_path), framework="pt", device="cpu") as _h:
                all_keys = list(_h.keys())
            in_proj_key = next(
                (k for k in all_keys if "in_proj" in k and "lora_A" in k), None
            )
            if in_proj_key is not None:
                with _safe_open(str(adapter_st_path), framework="pt", device="cpu") as _h:
                    t = _h.get_tensor(in_proj_key)
                adapter_in = int(t.shape[1])
                if adapter_in != expected_patched:
                    return (
                        f"❌ 互換性エラー ({origin_label}): "
                        f"アダプタ in_features={adapter_in} ≠ "
                        f"モデル patched_latent_dim={expected_patched}。"
                        f"このLoRAはモデル {version_label} と非互換です。"
                    )
        except Exception as e:
            return f"⚠️ {origin_label}アダプタ / shape 検証スキップ: {e}"

    return f"✅ {origin_label}アダプタ ({version_label} モデルと互換)"


def _ensure_default_model() -> None:
    if _scan_checkpoints():
        return
    print(f"[gradio] モデル未検出。{DEFAULT_HF_REPO} を自動ダウンロードします...", flush=True)
    try:
        from huggingface_hub import hf_hub_download
        safe_name = DEFAULT_HF_REPO.replace("/", "_")
        local_dir = CHECKPOINTS_DIR / safe_name
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=DEFAULT_HF_REPO,
            filename="model.safetensors",
            local_dir=str(local_dir),
        )
        print(f"[gradio] 自動ダウンロード完了: {downloaded}", flush=True)
    except Exception as e:
        print(f"[gradio] 自動ダウンロード失敗: {e}", flush=True)


def _download_from_hf(repo_id_input: str) -> tuple[gr.Dropdown, str]:
    repo_id = str(repo_id_input).strip()
    if not repo_id:
        return gr.Dropdown(), "エラー: repo_id を入力してください。"
    try:
        from huggingface_hub import hf_hub_download
        safe_name = repo_id.replace("/", "_")
        local_dir = CHECKPOINTS_DIR / safe_name
        local_dir.mkdir(parents=True, exist_ok=True)
        dest = local_dir / "model.safetensors"
        if dest.is_file():
            msg = f"スキップ: すでに存在します\n{dest}"
        else:
            downloaded = hf_hub_download(
                repo_id=repo_id, filename="model.safetensors", local_dir=str(local_dir),
            )
            dest = Path(downloaded)
            msg = f"ダウンロード完了:\n{dest}"
        checkpoints = _scan_checkpoints()
        return gr.Dropdown(choices=checkpoints, value=str(dest)), msg
    except Exception as e:
        checkpoints = _scan_checkpoints()
        return gr.Dropdown(choices=checkpoints), f"エラー: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# 推論タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _default_model_device() -> str:
    return default_runtime_device()

def _precision_choices_for_device(device: str) -> list[str]:
    return list_available_runtime_precisions(device)

def _on_model_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])

def _on_codec_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])

def _parse_optional_float(raw: str | None, label: str) -> float | None:
    if raw is None: return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none": return None
    try: return float(text)
    except ValueError as exc: raise ValueError(f"{label} must be a float or blank.") from exc

def _parse_optional_int(raw: str | None, label: str) -> int | None:
    if raw is None: return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none": return None
    try: return int(text)
    except ValueError as exc: raise ValueError(f"{label} must be an int or blank.") from exc

def _format_timings(stage_timings: list[tuple[str, float]], total_to_decode: float) -> str:
    lines = [
        "[timing] ---- request ----",
        *[f"[timing] {name}: {sec * 1000.0:.1f} ms" for name, sec in stage_timings],
        f"[timing] total_to_decode: {total_to_decode:.3f} s",
    ]
    return "\n".join(lines)

def _resolve_checkpoint_path_infer(raw_checkpoint: str) -> str:
    checkpoint = str(raw_checkpoint).strip()
    if checkpoint == "":
        raise ValueError("チェックポイントが選択されていません。")
    suffix = Path(checkpoint).suffix.lower()
    if suffix in {".pt", ".safetensors"}:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"チェックポイントファイルが見つかりません: {checkpoint}")
        return checkpoint
    raise ValueError(f"サポートされていないファイル形式: {suffix}")

def _peek_checkpoint_config(checkpoint_path: str) -> dict | None:
    """チェックポイントを軽量に読み取り、埋め込まれたモデル設定dictを返す。失敗時はNone。
    （モデル本体はロードしない。UIの版数ディスパッチ用。）"""
    try:
        p = Path(checkpoint_path)
        if p.suffix.lower() == ".safetensors":
            from safetensors import safe_open as _safe_open
            with _safe_open(str(p), framework="pt", device="cpu") as h:
                meta = h.metadata() or {}
            cfg_raw = meta.get("config_json")
            if cfg_raw:
                return json.loads(cfg_raw)
        else:
            import torch as _torch
            ckpt = _torch.load(str(p), map_location="cpu", weights_only=True)
            model_cfg = ckpt.get("model_config", {})
            if model_cfg:
                return dict(model_cfg)
    except Exception:
        pass
    return None


def _peek_latent_dim_from_checkpoint(checkpoint_path: str) -> int | None:
    """チェックポイントを軽量に読み取りlatent_dimを返す。失敗時はNone。"""
    try:
        cfg = _peek_checkpoint_config(checkpoint_path)
        if cfg is not None and "latent_dim" in cfg:
            return int(cfg["latent_dim"])
    except Exception:
        pass
    return None


def _peek_model_version_from_checkpoint(checkpoint_path: str) -> str | None:
    """チェックポイント設定からモデル世代（v1〜v5）を判定する。判定不能ならNone。
    v5と判定された場合のみ上流v5ランタイムへディスパッチする（infer.pyと同じ規則）。"""
    cfg = _peek_checkpoint_config(checkpoint_path)
    info = model_version.classify_model_version(cfg)
    return info.key if info is not None else None

def _build_runtime_key(checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark, lora_adapter="（なし）", codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim"):
    checkpoint_path = _resolve_checkpoint_path_infer(checkpoint)
    lora_path = None
    if str(lora_adapter).strip() and str(lora_adapter).strip() != "（なし）":
        lp = Path(lora_adapter)
        if lp.is_dir() and (lp / "adapter_config.json").exists():
            lora_path = str(lp)
    return RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=str(model_device),
        codec_repo=str(codec_repo),
        model_precision=str(model_precision),
        codec_device=str(codec_device),
        codec_precision=str(codec_precision),
        codec_deterministic_encode=True,
        codec_deterministic_decode=True,
        enable_watermark=bool(enable_watermark),
        compile_model=False,
        compile_dynamic=False,
        lora_path=lora_path,
    )

def _load_model_v5(checkpoint, model_device, model_precision, codec_device, codec_precision,
                   split_rare_tokens=False) -> tuple[str, str]:
    """v5チェックポイントを上流v5ランタイムでロードする。戻り値: (status_text, codec_repo)。

    フォーク拡張: 上流gradioは単一入口だが、フォークはv4以前と共存するため
    版数ディスパッチのv5側として使う。ウォーターマークは上流仕様どおり
    利用可能な場合に自動適用される。"""
    info = model_version.version_info("v5")
    checkpoint_path = _resolve_checkpoint_path_infer(str(checkpoint).strip())
    key = V5RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=str(model_device),
        codec_repo=info.codec_repo,
        model_precision=str(model_precision),
        codec_device=str(codec_device),
        codec_precision=str(codec_precision),
        split_rare_tokens=bool(split_rare_tokens),
    )
    _, reloaded = get_v5_cached_runtime(key)
    status = "モデルを読み込みました" if reloaded else "モデルは既にロード済みです（再利用）"
    status_text = (
        f"{status}\n"
        f"checkpoint: {key.checkpoint}"
        f"\nモデルバージョン: {info.label} (latent_dim={info.latent_dim})\n"
        f"model_device: {key.model_device} / {key.model_precision}\n"
        f"codec_device: {key.codec_device} / {key.codec_precision}\n"
        f"codec_repo: {key.codec_repo}"
        "\nwatermark: SilentCipher（v5ランタイムは利用可能な場合自動適用）"
        "\ncaption: voice/style分割 / inline tags / continuation 対応"
    )
    return status_text, key.codec_repo


def _load_model(checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark, lora_adapter="（なし）", split_rare_tokens=False) -> tuple[str, str, bool, bool, bool]:
    """モデルをロードしてステータス・自動選択codec_repo・(caption_enabled, pure_voice_design, is_v5)を返す。"""
    # ロード前にlatent_dimを先読みして正しいcodec_repoを決定する
    _raw_cp = _resolve_checkpoint_path_infer(str(checkpoint).strip())
    # ckpt設定から版数を判定し、v5は上流v5ランタイムへディスパッチする（infer.pyと同じ規則）
    if _peek_model_version_from_checkpoint(_raw_cp) == "v5":
        status_text, auto_codec = _load_model_v5(
            checkpoint, model_device, model_precision,
            codec_device, codec_precision, split_rare_tokens,
        )
        # v5は上流UIのcaption欄を使うため、legacyのVoiceDesign欄は隠す
        return status_text, auto_codec, False, False, True
    _ldim_pre = _peek_latent_dim_from_checkpoint(_raw_cp)
    _initial_codec_repo = _codec_repo_for_latent_dim(_ldim_pre) if _ldim_pre is not None else "Aratako/Semantic-DACVAE-Japanese-32dim"
    runtime_key = _build_runtime_key(checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark, lora_adapter, codec_repo=_initial_codec_repo)
    _, reloaded = get_cached_runtime(runtime_key)
    status = "モデルを読み込みました" if reloaded else "モデルは既にロード済みです（再利用）"

    # ロード済みモデルからバージョン情報を取得
    info = _detect_model_version_from_runtime()
    version_str = ""
    auto_codec_repo = runtime_key.codec_repo
    if info is not None:
        version_label, codec_repo_used, ldim = info
        version_str = f"\nモデルバージョン: {version_label} (latent_dim={ldim})"
        auto_codec_repo = codec_repo_used
    else:
        ldim = None

    watermark_backend = "SilentCipher" if ldim == 32 else "DACVAE"

    lora_info = f"\nLoRAアダプタ: {runtime_key.lora_path}" if runtime_key.lora_path else ""
    caption_enabled, speaker_enabled = _runtime_condition_flags()
    pure_voice_design = caption_enabled and not speaker_enabled
    vd_line = (
        f"\ncaption_condition: {'enabled' if caption_enabled else 'disabled'}"
        f" / speaker_condition: {'enabled' if speaker_enabled else 'disabled'}"
        + ("（caption-only VoiceDesign: 参照音声非対応）" if pure_voice_design else "")
    )
    status_text = (
        f"{status}\n"
        f"checkpoint: {runtime_key.checkpoint}"
        f"{version_str}\n"
        f"model_device: {runtime_key.model_device} / {runtime_key.model_precision}\n"
        f"codec_device: {runtime_key.codec_device} / {runtime_key.codec_precision}\n"
        f"codec_repo: {auto_codec_repo}"
        f"\nwatermark: {watermark_backend} {'enabled' if runtime_key.enable_watermark else 'disabled'}"
        f"{vd_line}"
        f"{lora_info}"
    )
    return status_text, auto_codec_repo, caption_enabled, pure_voice_design, False

def _clear_runtime_cache() -> str:
    # 両方のランタイムキャッシュ（legacy と v5）を解放する
    clear_cached_runtime()
    clear_v5_runtime()
    return "モデルをメモリから解放しました"


def _clear_runtime_cache_ui():
    return (
        _clear_runtime_cache(),
        gr.update(visible=False, open=False),
        gr.update(visible=True, open=False),
    )


# 複数参照音声のパス解決（上流 gradio_app.py の移植）
def _coerce_gradio_file_path(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, dict):
        for key in ("path", "name"):
            candidate = value.get(key)
            if candidate is not None and str(candidate).strip():
                return str(candidate)
        return None
    candidate = getattr(value, "name", None)
    if candidate is not None and str(candidate).strip():
        return str(candidate)
    text = str(value).strip()
    return text or None


def _resolve_ref_wavs(uploaded_audio: object) -> list[str]:
    if uploaded_audio is None:
        return []
    values = uploaded_audio if isinstance(uploaded_audio, (list, tuple)) else [uploaded_audio]
    paths = [_coerce_gradio_file_path(value) for value in values]
    return [path for path in paths if path is not None]


def _run_generation(
    checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark,
    lora_adapter, lora_scale, lora_disabled_modules_raw,
    text, caption_text, uploaded_audio, spk_ref_latent_path, spk_ref_embed_path,
    num_steps, seed_raw, t_schedule_mode, sway_coeff,
    cfg_guidance_mode, cfg_scale_text, cfg_scale_speaker,
    cfg_scale_caption,
    cfg_scale_raw, cfg_min_t, cfg_max_t, context_kv_cache,
    max_caption_len_raw,
    truncation_factor_raw, rescale_k_raw, rescale_sigma_raw,
    speaker_kv_scale_raw, speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
    num_candidates: int = 1,
    multiline_mode: str = "デフォルト",
    silence_sec: float = 0.1,
    # v5専用入力（v5チェックポイント時のみ使用。フォーク拡張: 版数ディスパッチ）
    v5_voice_caption: str = "",
    v5_style_caption: str = "",
    v5_original_text: str = "",
    v5_continuation_wav: object = None,
    v5_max_seconds_raw: str = "",
    v5_split_rare_tokens: bool = False,
    v5_cfg_scale_voice: float = 3.0,
    v5_cfg_scale_style: float = 5.0,
    v5_cfg_scale_tag: float = 5.0,
) -> tuple[list[tuple[str, str]], str, str]:
    def stdout_log(msg: str) -> None:
        print(msg, flush=True)

    # ckpt設定からモデル版数を判定し、v5は上流v5ランタイム、v1〜v4はlegacyランタイムへ
    # ディスパッチする（infer.pyと同じ規則。フォーク拡張: 版数ディスパッチ）。
    _ckpt_path = _resolve_checkpoint_path_infer(str(checkpoint).strip())
    _is_v5 = _peek_model_version_from_checkpoint(_ckpt_path) == "v5"
    if _is_v5:
        _v5_info = model_version.version_info("v5")
        auto_codec_repo = _v5_info.codec_repo
        runtime_key = V5RuntimeKey(
            checkpoint=_ckpt_path,
            model_device=str(model_device),
            codec_repo=auto_codec_repo,
            model_precision=str(model_precision),
            codec_device=str(codec_device),
            codec_precision=str(codec_precision),
            split_rare_tokens=bool(v5_split_rare_tokens),
        )
        # v5のLoRAはSamplingRequest.lora_adapterでアダプタ単位に適用する
        _v5_lora_path = None
        _la = str(lora_adapter).strip() if lora_adapter else ""
        if _la and _la != "（なし）":
            _lp = Path(_la)
            if _lp.is_dir() and (_lp / "adapter_config.json").exists():
                _v5_lora_path = str(_lp)
    else:
        # ロード済みモデルの codec_repo を優先使用（v1/v2 自動対応）
        info = _detect_model_version_from_runtime()
        auto_codec_repo = (
            info[1] if info is not None
            else _codec_repo_for_latent_dim(32)  # フォールバック: v2
        )
        runtime_key = _build_runtime_key(
            checkpoint, model_device, model_precision,
            codec_device, codec_precision, enable_watermark,
            lora_adapter, codec_repo=auto_codec_repo,
        )
    if str(text).strip() == "":
        raise ValueError("テキストを入力してください。")

    cfg_scale        = _parse_optional_float(cfg_scale_raw, "cfg_scale")
    max_caption_len  = _parse_optional_int(max_caption_len_raw, "max_caption_len")
    truncation_factor= _parse_optional_float(truncation_factor_raw, "truncation_factor")
    rescale_k        = _parse_optional_float(rescale_k_raw, "rescale_k")
    rescale_sigma    = _parse_optional_float(rescale_sigma_raw, "rescale_sigma")
    speaker_kv_scale = _parse_optional_float(speaker_kv_scale_raw, "speaker_kv_scale")
    speaker_kv_min_t = _parse_optional_float(speaker_kv_min_t_raw, "speaker_kv_min_t")
    speaker_kv_max_layers = _parse_optional_int(speaker_kv_max_layers_raw, "speaker_kv_max_layers")
    seed = _parse_optional_int(seed_raw, "seed")

    if _is_v5 and cfg_scale is not None:
        # v5のSamplingRequestには一括上書きフィールドがないため、
        # テキスト・話者スケールを同値にして同じ挙動を再現する。
        cfg_scale_text = float(cfg_scale)
        cfg_scale_speaker = float(cfg_scale)

    # lora_disabled_modules: カンマ区切り文字列 → tuple[str, ...]
    _disabled_raw = str(lora_disabled_modules_raw).strip() if lora_disabled_modules_raw else ""
    lora_disabled_modules: tuple[str, ...] = (
        tuple(m.strip() for m in _disabled_raw.split(",") if m.strip())
        if _disabled_raw else ()
    )

    # 参照音声の優先順位: Speaker Inversion embedding > スピーカーライブラリ > 直接アップロード > no-reference
    _spk_embed = str(spk_ref_embed_path).strip() if spk_ref_embed_path else ""
    _spk_pt = str(spk_ref_latent_path).strip() if spk_ref_latent_path else ""
    ref_latent_path: str | None = None
    ref_embed_path: str | None = None
    ref_wavs: list[str] = []

    if _spk_embed and Path(_spk_embed).is_file():
        ref_embed_path = _spk_embed
        no_ref = False
    elif _spk_pt and Path(_spk_pt).is_file():
        ref_latent_path = _spk_pt
        no_ref = False
    else:
        # 複数参照音声: 表示順（ドラッグで並び替え可）で連結して使用（上流の ref_wavs 仕様）
        ref_wavs = _resolve_ref_wavs(uploaded_audio)
        no_ref = not ref_wavs
    if ref_wavs:
        stdout_log(f"[gradio] reference clips: {len(ref_wavs)}")

    # ── 改行分割モードの判定 ────────────────────────────────────────
    _multiline_mode = str(multiline_mode).strip()
    _use_multiline = _multiline_mode in (
        "改行ごとに連続生成で終了",
        "改行ごとに連続生成後に連結",
    )
    _use_concat = _multiline_mode == "改行ごとに連続生成後に連結"

    # 改行分割モード時は候補数を強制的に1に固定
    if _use_multiline:
        num_candidates = 1
    else:
        num_candidates = max(1, int(num_candidates))

    if _is_v5:
        runtime, reloaded = get_v5_cached_runtime(runtime_key)
    else:
        runtime, reloaded = get_cached_runtime(runtime_key)
    stdout_log(f"[gradio] runtime: {'reloaded' if reloaded else 'reused'}")
    # v5のcaptionはvoice/style分割の専用欄を使うため、legacyのcaption条件は使わない
    use_voice_design = (not _is_v5) and bool(getattr(runtime.model_cfg, "use_caption_condition", False))
    caption_value = str(caption_text).strip() if use_voice_design and caption_text is not None else ""

    # モデルバージョン情報をログに記録
    if _is_v5:
        _ver_str = f"{_v5_info.label} (latent_dim={_v5_info.latent_dim})"
    else:
        _ver_info = _detect_model_version_from_runtime()
        _ver_str = f"{_ver_info[0]} (latent_dim={_ver_info[2]})" if _ver_info else "unknown"
    stdout_log(f"[gradio] model_version: {_ver_str}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    gallery_items: list[tuple[str, str]] = []
    all_detail_lines: list[str] = [
        "runtime: reloaded" if reloaded else "runtime: reused",
        f"model_version: {_ver_str}",
        f"multiline_mode: {_multiline_mode}",
    ]
    if not _is_v5 and runtime_key.lora_path:
        all_detail_lines.append(f"lora: {Path(runtime_key.lora_path).name}")
    elif _is_v5 and _v5_lora_path:
        all_detail_lines.append(f"lora: {Path(_v5_lora_path).name}（v5: アダプタ内蔵のスケールが使用されます）")
    if _is_v5 and not enable_watermark:
        all_detail_lines.append("info: v5ランタイムはウォーターマークを自動適用します（利用可能な場合。チェックボックスの影響を受けません）")
    last_timing_text = ""
    _save_wav = save_wav_v5 if _is_v5 else save_wav

    # ── 共通のsynthesize呼び出しヘルパー ───────────────────────────
    def _synthesize_line(line_text: str, line_seed) -> object:
        request_seconds = None if getattr(runtime.model_cfg, "use_duration_predictor", False) else FIXED_SECONDS
        # 0 は自動設定（MeanFlow=4 / RF=40）。ランタイムの自動選択に委ねる。
        request_steps = None if int(num_steps) <= 0 else int(num_steps)
        if _is_v5:
            # v5パス: voice/style分割caption・continuation・秒上限（上流のrequestフィールド）
            _voice = str(v5_voice_caption).strip() if v5_voice_caption else ""
            _style = str(v5_style_caption).strip() if v5_style_caption else ""
            _orig_text = str(v5_original_text).strip() if v5_original_text else ""
            _cont_wav = _coerce_gradio_file_path(v5_continuation_wav)
            if bool(_cont_wav) != bool(_orig_text):
                raise ValueError(
                    "continuation 生成には continuation元テキスト と continuation元音声 の両方が必要です。"
                )
            return runtime.synthesize(
                V5SamplingRequest(
                    text=str(line_text),
                    ref_wavs=ref_wavs or None, ref_latent=ref_latent_path,
                    ref_embed=ref_embed_path,
                    voice_caption=_voice or None, style_caption=_style or None,
                    original_text=_orig_text or None, continuation_wav=_cont_wav or None,
                    max_seconds=_parse_optional_float(v5_max_seconds_raw, "max_seconds"),
                    seconds=request_seconds, duration_scale=1.0,
                    max_ref_seconds=None, max_text_len=None,
                    num_steps=request_steps, seed=line_seed, num_candidates=1,
                    cfg_guidance_mode=str(cfg_guidance_mode),
                    cfg_scale_text=float(cfg_scale_text),
                    cfg_scale_speaker=float(cfg_scale_speaker),
                    cfg_scale_voice=float(v5_cfg_scale_voice),
                    cfg_scale_style=float(v5_cfg_scale_style),
                    cfg_scale_tag=float(v5_cfg_scale_tag),
                    cfg_min_t=float(cfg_min_t), cfg_max_t=float(cfg_max_t),
                    truncation_factor=truncation_factor, rescale_k=rescale_k, rescale_sigma=rescale_sigma,
                    context_kv_cache=bool(context_kv_cache),
                    speaker_kv_scale=speaker_kv_scale, speaker_kv_min_t=speaker_kv_min_t,
                    speaker_kv_max_layers=speaker_kv_max_layers,
                    t_schedule_mode=str(t_schedule_mode), sway_coeff=float(sway_coeff),
                    trim_tail=True,
                    lora_adapter=_v5_lora_path,
                ),
                log_fn=stdout_log,
            )
        return runtime.synthesize(
            SamplingRequest(
                text=str(line_text), ref_wavs=ref_wavs or None, ref_latent=ref_latent_path, no_ref=bool(no_ref),
                ref_embed=ref_embed_path,
                t_schedule_mode=str(t_schedule_mode), sway_coeff=float(sway_coeff),
                seconds=request_seconds, duration_scale=1.0, max_ref_seconds=None, max_text_len=None,
                caption=caption_value or None,
                max_caption_len=max_caption_len,
                num_steps=request_steps,
                seed=line_seed,
                cfg_guidance_mode=str(cfg_guidance_mode),
                cfg_scale_text=float(cfg_scale_text),
                cfg_scale_caption=float(cfg_scale_caption),
                cfg_scale_speaker=float(cfg_scale_speaker),
                cfg_scale=cfg_scale, cfg_min_t=float(cfg_min_t), cfg_max_t=float(cfg_max_t),
                truncation_factor=truncation_factor, rescale_k=rescale_k, rescale_sigma=rescale_sigma,
                context_kv_cache=bool(context_kv_cache),
                speaker_kv_scale=speaker_kv_scale, speaker_kv_min_t=speaker_kv_min_t,
                speaker_kv_max_layers=speaker_kv_max_layers, trim_tail=True,
                lora_scale=float(lora_scale) if runtime_key.lora_path else 1.0,
                lora_disabled_modules=lora_disabled_modules if runtime_key.lora_path else (),
            ),
            log_fn=stdout_log,
        )

    # ── 改行分割モード ──────────────────────────────────────────────
    if _use_multiline:
        import torch as _torch

        lines = [ln for ln in str(text).split("\n") if ln.strip()]
        if not lines:
            raise ValueError("有効なテキスト行がありません。")

        all_detail_lines.append(f"分割行数: {len(lines)}")
        if _use_concat:
            all_detail_lines.append(f"無音区間: {silence_sec:.1f}秒")

        line_results = []
        for li, line in enumerate(lines):
            line_seed = None if seed is None else (seed + li)
            stdout_log(f"[gradio] generating line {li + 1}/{len(lines)}: {line[:40]!r} ...")
            result = _synthesize_line(line, line_seed)
            line_results.append(result)
            all_detail_lines.append(
                f"[行 {li + 1}] seed={result.used_seed}  text={line[:40]!r}"
            )
            for msg in result.messages:
                all_detail_lines.append(f"  {msg}")
            last_timing_text = _format_timings(result.stage_timings, result.total_to_decode)

        if _use_concat:
            # ── 連結モード: 無音区間を挟んで1ファイルに結合 ──────────
            sample_rate = line_results[0].sample_rate
            silence_samples = int(silence_sec * sample_rate)

            audio_segments = []
            for li, result in enumerate(line_results):
                audio_segments.append(result.audio.float())
                if li < len(line_results) - 1 and silence_samples > 0:
                    silence_tensor = _torch.zeros(
                        result.audio.shape[0] if result.audio.dim() > 1 else 1,
                        silence_samples,
                        dtype=_torch.float32,
                    ) if result.audio.dim() > 1 else _torch.zeros(
                        silence_samples,
                        dtype=_torch.float32,
                    )
                    audio_segments.append(silence_tensor)

            if line_results[0].audio.dim() > 1:
                concatenated = _torch.cat(audio_segments, dim=-1)
            else:
                concatenated = _torch.cat(audio_segments, dim=0)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = _save_wav(
                OUTPUTS_DIR / f"sample_{stamp}_concat.wav",
                concatenated,
                sample_rate,
            )
            caption = f"連結音声  {len(lines)}行  無音{silence_sec:.1f}秒"
            gallery_items.append((str(out_path), caption))
            all_detail_lines.append(f"連結保存: {out_path}")
            stdout_log(f"[gradio] concatenated saved: {out_path}")

        else:
            # ── 個別保存モード: 行ごとに別ファイルとして保存 ──────────
            stamp_base = datetime.now().strftime("%Y%m%d_%H%M%S")
            for li, result in enumerate(line_results):
                out_path = _save_wav(
                    OUTPUTS_DIR / f"sample_{stamp_base}_line{li + 1}.wav",
                    result.audio.float(),
                    result.sample_rate,
                )
                caption = f"行 {li + 1}  seed={result.used_seed}"
                gallery_items.append((str(out_path), caption))
                all_detail_lines.append(f"[行 {li + 1}] saved={out_path}")
                stdout_log(f"[gradio] line {li + 1} saved: {out_path}")

    # ── 通常モード（デフォルト） ────────────────────────────────────
    else:
        for i in range(num_candidates):
            candidate_seed = None if seed is None else (seed + i)
            stdout_log(f"[gradio] generating candidate {i + 1}/{num_candidates} ...")

            result = _synthesize_line(str(text), candidate_seed)

            stamp    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = _save_wav(
                OUTPUTS_DIR / f"sample_{stamp}_c{i + 1}.wav",
                result.audio.float(),
                result.sample_rate,
            )
            caption = f"候補 {i + 1}  seed={result.used_seed}"
            gallery_items.append((str(out_path), caption))

            all_detail_lines.append(
                f"[候補 {i + 1}] seed={result.used_seed}  saved={out_path}"
            )
            for msg in result.messages:
                all_detail_lines.append(f"  {msg}")

            last_timing_text = _format_timings(result.stage_timings, result.total_to_decode)
            stdout_log(f"[gradio] candidate {i + 1} saved: {out_path}")

    detail_text = "\n".join(all_detail_lines)
    return gallery_items, detail_text, last_timing_text


# ─────────────────────────────────────────────────────────────────────────────
# Prepare Manifest タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _read_csv_headers(file_path: str) -> list[str]:
    import csv as _csv
    import json as _json

    p = Path(file_path.strip()) if file_path else None
    if not p:
        return []
    try:
        if p.is_dir():
            for name in ("metadata.csv", "metadata.jsonl", "metadata.json"):
                candidate = p / name
                if candidate.is_file():
                    return _read_csv_headers(str(candidate))
            return []

        if not p.is_file():
            return []

        suffix = p.suffix.lower()
        if suffix == ".csv":
            # utf-8-sig: メモ帳等で追加され得る BOM を除いてヘッダーを読む
            with open(p, encoding="utf-8-sig", errors="replace", newline="") as f:
                headers = next(_csv.reader(f), [])
            return [h.strip() for h in headers if h.strip()]

        elif suffix in {".jsonl", ".json"}:
            lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            for line in lines:
                line = line.strip()
                if line:
                    obj = _json.loads(line)
                    return list(obj.keys())
    except Exception:
        pass
    return []


def _preview_dataset(dataset: str, split: str, audio_col: str, text_col: str) -> str:
    dataset = str(dataset).strip()
    if not dataset:
        return "データセットを入力してください。"

    p = Path(dataset)
    if p.is_file() and p.suffix in {".jsonl", ".json"}:
        try:
            lines = p.read_text(encoding="utf-8").strip().splitlines()
            count = len(lines)
            previews = []
            for line in lines[:3]:
                try:
                    obj = json.loads(line)
                    text = obj.get(text_col, "（テキストなし）")
                    previews.append(f"  • {str(text)[:80]}")
                except Exception:
                    previews.append("  • （パース失敗）")
            preview_str = "\n".join(previews)
            return f"✅ ローカルJSONL: {count} 件\n\n【サンプル（最大3件）】\n{preview_str}"
        except Exception as e:
            return f"❌ ファイル読み込みエラー: {e}"

    if p.is_dir():
        audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
        files = [f for f in p.rglob("*") if f.suffix.lower() in audio_exts]
        count = len(files)
        previews = [f"  • {f.name}" for f in sorted(files)[:3]]
        preview_str = "\n".join(previews) if previews else "  （ファイルなし）"
        return f"✅ ローカルフォルダ: 音声ファイル {count} 件\n\n【サンプル（最大3件）】\n{preview_str}"

    try:
        from datasets import load_dataset_builder
        builder = load_dataset_builder(dataset)
        info = builder.info
        splits_info = info.splits or {}
        split_info = splits_info.get(split)
        count = split_info.num_examples if split_info else "不明"
        name = info.dataset_name or dataset
        desc = (info.description or "")[:120]
        return (
            f"✅ HuggingFace Dataset: {name}\n"
            f"スプリット '{split}': {count} 件\n\n"
            f"【説明】\n{desc}..."
        )
    except ImportError:
        return "⚠️ `datasets` ライブラリが未インストールです。\n`pip install datasets` を実行してください。"
    except Exception as e:
        return f"⚠️ データセット情報の取得に失敗しました:\n{e}"


def _build_manifest_command(
    data_source_mode,
    dataset,
    split,
    prepare_mode,
    audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> list[str]:
    def _s(val, fallback=""):
        if val is None or isinstance(val, (dict, list)):
            return fallback
        s = str(val).strip()
        return s if s else fallback

    cmd = [sys.executable, str(BASE_DIR / "prepare_manifest.py")]

    ds_path = _s(dataset)
    if data_source_mode == "local_csv" or (
        data_source_mode == "local_jsonl" and ds_path.lower().endswith(".csv")
    ):
        # local_jsonl モードで CSV を指定した場合、json ビルダーでは CSV を解析できず
        # 分かりにくい JSON パースエラーになるため local_csv と同じ扱い (audiofolder) に寄せる
        csv_path = Path(ds_path)
        folder = str(csv_path.parent if csv_path.suffix.lower() == ".csv" else csv_path)
        cmd += ["--dataset", "audiofolder",
                "--data-files", folder,
                "--split", "train"]
    elif data_source_mode == "local_jsonl":
        cmd += ["--dataset", "json",
                "--data-files", ds_path,
                "--split", "train"]
    else:
        cmd += ["--dataset", ds_path,
                "--split",   _s(split, "train")]

    mode = str(prepare_mode).strip().lower()
    auto_codec_repo = str(codec_repo).strip()
    if mode in {"model_v5", "model_v4", "model_v3", "model_v2", "voice_design"}:
        auto_codec_repo = "Aratako/Semantic-DACVAE-Japanese-32dim"
    elif mode == "model_v1":
        auto_codec_repo = "facebook/dacvae-watermarked"
    if not auto_codec_repo:
        auto_codec_repo = DEFAULT_PREPARE_CODEC_REPO

    cmd += [
        "--audio-column",    _s(audio_col, "audio"),
        "--text-column",     _s(text_col, "text"),
        "--output-manifest", _s(output_manifest),
        "--latent-dir",      _s(latent_dir),
        "--device",          _s(device, "cpu"),
        "--codec-repo",      auto_codec_repo,
    ]
    if mode == "model_v5":
        # v5: v5コアcodec + voice_captions/style_captions 列（Dataset作成タブの v5 出力と同名）。
        # v5 に単一 caption 列は無いため caption_col 欄は使わず、標準列名のみ自動検出する。
        # 上流契約（irodori_tts/dataset.py）では caption列は任意（列無し=条件無しで学習）。
        # 標準列が無いのに渡すと「列が見つからない」で止まるため、無い列は渡さない。
        cmd += ["--mode", "model_v5"]
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
        # 標準列名: ローカルメタデータを読める場合は存在する列だけ渡す。
        # 読めない場合（HFデータセット等）は従来どおり両方渡す（後段の列検証に委ねる）。
        headers = set(_read_csv_headers(ds_path)) if ds_path else set()
        for flag, col in (("--voice-caption-column", "voice_captions"),
                          ("--style-caption-column", "style_captions")):
            if not headers or col in headers:
                cmd += [flag, col]
    elif mode == "voice_design":
        cap = _s(caption_col)
        if cap:
            cmd += ["--caption-column", cap]
    elif mode == "model_v4":
        # v4系は speaker + caption の両条件。両列を渡す。
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
        cap = _s(caption_col)
        if cap:
            cmd += ["--caption-column", cap]
    else:
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
    return cmd


def _validate_local_meta_columns(
    data_source_mode, dataset_path, speaker_col, caption_col, prepare_mode=None,
) -> str | None:
    """ローカルデータソースのメタデータ（metadata.csv/jsonl）列名を実行前に事前検証する。

    UI の初期値や古い自動補完値がそのまま渡ると prepare_manifest.py の内部で
    分かりにくい ValueError になるため、起動前に検出して分かりやすいメッセージを返す。
    列名を取得できない場合は None（後段のエラーチェックに委ねる）。
    """
    if data_source_mode not in {"local_csv", "local_jsonl"}:
        return None
    headers = _read_csv_headers(str(dataset_path))
    if not headers:
        return None
    # audiofolder は読み込み時に file_name 列を audio 列へリネームする
    mapped = {("audio" if h == "file_name" else h) for h in headers}
    problems = []
    checks = [("話者ID", str(speaker_col or "").strip())]
    # model_v5 は caption 列指定欄を使わない（標準列のみ自動検出）ため caption を検証しない。
    if str(prepare_mode or "").strip().lower() != "model_v5":
        cap_raw = str(caption_col or "").strip()
        checks += [("Caption", cap_raw)]
    for label, col in checks:
        if col and col not in mapped:
            problems.append(f"{label}列 '{col}' がメタデータに存在しません")
    # model_v5 の標準 caption列（voice_captions/style_captions）は任意:
    # 上流契約（irodori_tts/dataset.py）では列無し=条件無しでの学習であり、
    # コマンド生成側で存在する列のみ渡すためここでは要求しない。
    if not problems:
        return None
    return (
        "❌ " + " / ".join(problems) + "\n"
        f"利用可能な列: {sorted(mapped)}\n"
        "列名設定を再取得するか、該当欄を空にしてから実行してください。"
    )


def _manifest_cmd_preview(
    data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> str:
    return " ".join(_build_manifest_command(
        data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
        output_manifest, latent_dir, device, codec_repo,
    ))


def _run_manifest(
    data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> tuple[str, str]:
    global _active_proc, _active_log_path
    cmd_list = _build_manifest_command(
        data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
        output_manifest, latent_dir, device, codec_repo,
    )
    cmd_str = " ".join(cmd_list)
    col_error = _validate_local_meta_columns(data_source_mode, dataset, speaker_col, caption_col,
                                             prepare_mode)
    if col_error:
        return col_error, cmd_str
    with _proc_lock:
        if _active_proc is not None and _active_proc.poll() is None:
            return "別のプロセスが実行中です。停止してから再実行してください。", cmd_str

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOGS_DIR / f"manifest_{stamp}.log"
        _active_log_path = log_path

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）
        proc = subprocess.Popen(
            cmd_list,
            shell=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _active_proc = proc

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()

    threading.Thread(target=_stream, daemon=True).start()
    return f"実行開始 (PID {proc.pid})\nログ: {log_path}", cmd_str


def _read_manifest_log() -> str:
    global _active_log_path, _active_proc
    if _active_log_path is None or not _active_log_path.exists():
        return ""
    text = _active_log_path.read_text(encoding="utf-8", errors="replace")
    if _active_proc is not None and _active_proc.poll() is not None:
        rc = _active_proc.returncode
        text += f"\n\n--- プロセス終了 (returncode={rc}) ---"
    return text


def _stop_process() -> str:
    global _active_proc
    with _proc_lock:
        if _active_proc is None or _active_proc.poll() is not None:
            return "実行中のプロセスはありません。"
        _active_proc.terminate()
        return f"プロセス (PID {_active_proc.pid}) に停止シグナルを送信しました。"


# ─────────────────────────────────────────────────────────────────────────────
# 学習タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

_TRAIN_LOG_PATH: Path | None = None
_TRAIN_PROC: subprocess.Popen | None = None
_TRAIN_LOG_LOCK = threading.Lock()
# ETA推定用: {"speed": steps/sec, "eta_sec": float, "step": int, "max_steps": int}
_TRAIN_ETA_INFO: dict = {}

_LORA_TRAIN_PROC: subprocess.Popen | None = None
_LORA_TRAIN_LOG_PATH: Path | None = None
_LORA_TRAIN_LOG_LOCK = threading.Lock()
# ETA推定用: {"speed": steps/sec, "eta_sec": float, "step": int, "max_steps": int}
_LORA_ETA_INFO: dict = {}


def _load_yaml_config(config_path: str) -> dict:
    p = Path(config_path)
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml_config(config_path: str, data: dict) -> str:
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    p = Path(config_path)
    if not p.suffix:
        p = p.with_suffix(".yaml")
    if not p.is_absolute():
        p = CONFIGS_DIR / p.name
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    return f"保存しました: {p}"


# ── v5専用オプション（v2.61 GUI拡張）─────────────────────────────────────────
# 上流 TrainConfig (irodori_tts/config.py) にある v5 世代専用の train キー。
# レガシー train.py の TrainConfig には存在しないため、UI 値は cfg の
# "_v5_train" 節に分離し、世代判定が v5 のときだけ train 節へ合成する。
_V5_OPTION_KEYS = (
    "max_voice_len", "max_style_len",
    "voice_probability_with_reference",
    "voice_condition_dropout", "style_condition_dropout", "style_condition_dropout_tagged",
    "length_bucket_enabled", "length_bucket_window_batches",
    "dataloader_cuda_prefetch",
)


def _v5_option_defaults() -> dict:
    """v5 TrainConfig のデータクラス既定値（GUI 初期値・プリセット読込のフォールバック）。"""
    from dataclasses import MISSING, fields as _dc_fields

    from irodori_tts.config import TrainConfig as _V5TrainConfig

    defaults = {}
    for f in _dc_fields(_V5TrainConfig):
        if f.name not in _V5_OPTION_KEYS:
            continue
        if f.default is not MISSING:
            defaults[f.name] = f.default
        elif f.default_factory is not MISSING:
            defaults[f.name] = f.default_factory()
    return defaults


def _config_from_ui(
    manifest, output_dir,
    batch_size, grad_accum, num_workers, persistent_workers, prefetch_factor,
    allow_tf32, compile_model, precision,
    grad_checkpoint, grad_ckpt_store_every,
    optimizer, muon_momentum, learning_rate, weight_decay,
    adam_beta1, adam_beta2, adam_eps,
    lr_scheduler, warmup_steps, stable_steps, min_lr_scale,
    max_steps, max_text_len,
    text_dropout, speaker_dropout, timestep_stratified,
    max_latent_steps, fixed_target_latent_steps, fixed_target_full_mask,
    log_every, save_every,
    wandb_enabled, wandb_project, wandb_run_name,
    valid_ratio, valid_every,
    early_stopping, es_patience, es_min_delta,
    use_ema, ema_decay,
    seed,
    # ── v5専用オプション (v2.61)。None は「指定しない」（プリセットYAMLの値を維持）意味。
    #    値が入ったものだけ "_v5_train" 節に書き、v5 学習のときだけ train 節へ合成する。──
    max_voice_len=None, max_style_len=None,
    voice_probability_with_reference=None,
    voice_condition_dropout=None, style_condition_dropout=None,
    style_condition_dropout_tagged=None,
    length_bucket_enabled=None, length_bucket_window_batches=None,
    dataloader_cuda_prefetch=None,
) -> dict:
    cfg = {
        "model": {
            "text_heads": 8,
            "speaker_heads": 8,
        },
        "train": {
            "batch_size": int(batch_size),
            "gradient_accumulation_steps": int(grad_accum),
            "num_workers": int(num_workers),
            "dataloader_persistent_workers": bool(persistent_workers),
            "dataloader_prefetch_factor": int(prefetch_factor),
            "allow_tf32": bool(allow_tf32),
            "compile_model": bool(compile_model),
            "precision": str(precision),
            "gradient_checkpointing": bool(grad_checkpoint),
            "gradient_checkpointing_store_every": int(grad_ckpt_store_every),
            "optimizer": str(optimizer),
            "muon_momentum": float(muon_momentum),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "adam_beta1": float(adam_beta1),
            "adam_beta2": float(adam_beta2),
            "adam_eps": float(adam_eps),
            "lr_scheduler": str(lr_scheduler),
            "warmup_steps": int(warmup_steps),
            "stable_steps": int(stable_steps),
            "min_lr_scale": float(min_lr_scale),
            "max_steps": int(max_steps),
            "max_text_len": int(max_text_len),
            "text_condition_dropout": float(text_dropout),
            "speaker_condition_dropout": float(speaker_dropout),
            "timestep_stratified": bool(timestep_stratified),
            "max_latent_steps": int(max_latent_steps),
            "fixed_target_latent_steps": int(fixed_target_latent_steps),
            "fixed_target_full_mask": bool(fixed_target_full_mask),
            "log_every": int(log_every),
            "save_every": int(save_every),
            "wandb_enabled": bool(wandb_enabled),
            "wandb_project": str(wandb_project) if wandb_project else None,
            "wandb_run_name": str(wandb_run_name) if wandb_run_name else None,
            "valid_ratio": float(valid_ratio),
            "valid_every": int(valid_every),
            "seed": int(seed),
        }
    }

    # v5専用オプション (v2.61): 指定されたものだけ "_v5_train" 節へ分離する。
    # レガシー側の train.py は unknown キーを含む train 節を嫌うため、このまま
    # merge せず _start_train の v5 分岐でのみ train 節へ合成する。
    v5_section = {}
    if max_voice_len is not None:
        v5_section["max_voice_len"] = int(max_voice_len)
    if max_style_len is not None:
        v5_section["max_style_len"] = int(max_style_len)
    if voice_probability_with_reference is not None:
        v5_section["voice_probability_with_reference"] = float(voice_probability_with_reference)
    if voice_condition_dropout is not None:
        v5_section["voice_condition_dropout"] = float(voice_condition_dropout)
    if style_condition_dropout is not None:
        v5_section["style_condition_dropout"] = float(style_condition_dropout)
    if style_condition_dropout_tagged is not None:
        v5_section["style_condition_dropout_tagged"] = float(style_condition_dropout_tagged)
    if length_bucket_enabled is not None:
        v5_section["length_bucket_enabled"] = bool(length_bucket_enabled)
    if length_bucket_window_batches is not None:
        v5_section["length_bucket_window_batches"] = int(length_bucket_window_batches)
    if dataloader_cuda_prefetch is not None:
        v5_section["dataloader_cuda_prefetch"] = bool(dataloader_cuda_prefetch)
    if v5_section:
        cfg["_v5_train"] = v5_section
    return cfg


def _read_v5_base_model_config(checkpoint_path: str) -> dict | None:
    """学習タブの base checkpoint（resume/初期化先）が v5 世代ならその model config を返す。

    LoRA タブと同じ軽量読込（safetensors ヘッダの metadata / .pt payload）を再利用する。
    推論用 safetensors の config_json は model config と推論設定を平坦に混ぜた表記のため、
    model_config として使う部分は split_export_config で分離する。
    読めない・v5 でない場合は None（従来=レガシー扱い）。
    """
    try:
        from lora_train import _read_base_version_metadata

        cfg_dict, _state_keys = _read_base_version_metadata(str(checkpoint_path))
    except Exception:
        return None
    if not isinstance(cfg_dict, dict):
        return None
    info = model_version.classify_model_version(cfg_dict)
    if info is None or info.key != "v5":
        return None
    try:
        from irodori_tts.checkpoint import split_export_config

        model_part, _inference_part = split_export_config(cfg_dict)
    except Exception:
        return None
    return model_part


def _lora_generation_mismatch(base_model, model_version_choice) -> str:
    """LoRAタブ: 明示選択したモデル世代とベースモデルの実測世代の不一致文を返す。

    auto 選択・一致時は空文字。v5 以外は checkpoint を開いても具体的な世代まで
    区別できないため、v5 に関する不一致（v5選択+v5以外 / 旧世代選択+v5）のみ検出する。
    """
    try:
        choice = model_version.normalize_version_choice(model_version_choice)
    except ValueError:
        return ""
    if choice is None:
        return ""
    base = str(base_model or "").strip()
    if not base or not Path(base).is_file():
        return ""
    is_v5 = _read_v5_base_model_config(base) is not None
    if choice == "v5" and not is_v5:
        return ("モデル世代の不一致: 選択は v5 ですが、ベースモデルは v5 と判定できません。"
                "v5 のモデルをベースに指定するか、モデル世代を auto にしてください。")
    if choice != "v5" and is_v5:
        return ("モデル世代の不一致: ベースモデルは v5 です（選択は旧世代）。"
                "モデル世代を v5 か auto にしてください。")
    return ""


def _read_v5_resume_train_state(checkpoint_path: str) -> dict | None:
    """resume する v5 学習 checkpoint（.pt）に保存された train_config のうち、
    復元時に一致必須の項目を返す。読めなければ None。

    上流 restore_resume_state は checkpoint に保存された sampling・length_repeat と
    現在の設定の一致を要求するため、GUI が生成する config にも同じ値を書いておく。
    train_mode も checkpoint の学習継続（use_duration_predictor の検証と直結する）に必要。
    dataloader の状態（rank_states）は保存時の worker 構成でないと StatefulDataLoader の
    load_state_dict が AssertionError になるため、num_workers 等の dataloader 設定も写す。
    戻り値: {"sampling": dict, "train": dict}（少なくとも片方を含む）。
    """
    try:
        from irodori_tts.checkpoint import load_torch_payload

        payload = load_torch_payload(str(checkpoint_path), mmap=True)
    except Exception:
        return None
    train_config = payload.get("train_config") if isinstance(payload, dict) else None
    if not isinstance(train_config, dict):
        return None
    state = {}
    if isinstance(train_config.get("sampling"), dict):
        state["sampling"] = train_config["sampling"]
    train_state = {}
    if "length_repeat" in train_config:
        train_state["length_repeat"] = train_config["length_repeat"]
    if "train_mode" in train_config:
        train_state["train_mode"] = train_config["train_mode"]
    for key in ("num_workers", "dataloader_persistent_workers",
                "dataloader_prefetch_factor", "dataloader_cuda_prefetch"):
        if key in train_config:
            train_state[key] = train_config[key]
    if train_state:
        state["train"] = train_state
    return state or None


def _detect_train_generation(config_path, base_checkpoint: str = "") -> str | None:
    """学習対象世代を判定する。まず設定YAMLの model セクション、次に base checkpoint を見る。

    train.py 入口のディスパッチと同じ classify_model_version を使い、'v5' のみを
    意識したコマンド生成（v5上流CLIに無いオプションを渡さない）と tmp config 合成に使用する。
    base checkpoint 側の判定は LoRA タブと同じくメタデータのみ（重みは読まない）。
    読めない・判定できない場合は None（従来=レガシー扱い）。
    """
    file_gen = None
    try:
        p = Path(str(config_path))
        if p.is_file():
            cfg = _load_yaml_config(str(p))
            model_section = cfg.get("model") if isinstance(cfg, dict) else None
            if isinstance(model_section, dict):
                info = model_version.classify_model_version(model_section)
                if info is not None:
                    file_gen = info.key
    except Exception:
        pass
    if file_gen == "v5":
        return "v5"
    # base checkpoint が v5 のときは、設定ファイルが古い世代の設定でも v5 学習として扱う
    # （モデル構成は checkpoint が決める。_start_train の tmp config 合成と同じ方針）。
    if str(base_checkpoint or "").strip() and _read_v5_base_model_config(str(base_checkpoint).strip()) is not None:
        return "v5"
    return file_gen


def _train_generation_mismatch(model_version_choice, config_path, base_checkpoint: str = "") -> str:
    """GUI の「モデル世代」明示選択と、YAML・ベースckptの実測世代の不一致文を返す。

    "auto"（自動判定）では常に空文字。不一致時は学習を開始しないためのエラー文言。
    """
    choice = str(model_version_choice or "auto").strip().lower()
    if not choice or choice == "auto":
        return ""
    detected = _detect_train_generation(config_path, base_checkpoint)
    if choice == "v5" and detected != "v5":
        return (
            "モデル世代の不一致: 選択は v5 ですが、設定ファイル・ベースモデルから v5 と判定できません。"
            "v5 のプリセット（train_v5_*.yaml）を選ぶか、ベースモデルに v5 の"
            "model.safetensors を指定するか、世代を auto / レガシーにしてください。"
        )
    if choice != "v5" and detected == "v5":
        return (
            "モデル世代の不一致: 選択はレガシー（v1〜v4）ですが、設定ファイル・ベースモデルは v5 です。"
            "世代を v5 か auto にしてください。"
        )
    return ""


def _build_train_command(
    manifest, output_dir, config_path,
    use_early_stopping, es_patience, es_min_delta,
    use_ema, ema_decay,
    resume_enabled, resume_checkpoint,
    save_mode,
    num_gpus,
    attention_backend="sdpa",
    base_checkpoint="",
    # ── フォーク拡張 (v2.61): v5 のローカルメトリクスログ・診断ログの切替 ──
    metrics_log_enabled=True,
    resource_logging=True,
) -> list[str]:
    if int(num_gpus) > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run",
               f"--nproc_per_node={num_gpus}", str(BASE_DIR / "train.py")]
    else:
        cmd = [sys.executable, str(BASE_DIR / "train.py")]

    # v5 は train.py 経由で上流 v5 学習パイプライン（irodori_tts.training.cli）へ委譲される。
    # 上流CLIは --metrics-log-dir / --early-stopping* / --ema-decay / --save-full /
    # --attention-backend を持たないため、v5 ではこれらを渡さない（学習設定はYAML経由）。
    is_v5 = _detect_train_generation(config_path, base_checkpoint) == "v5"

    cmd += [
        "--config", str(config_path),
        "--manifest", str(manifest),
        "--output-dir", str(output_dir),
    ]
    if not is_v5:
        cmd += ["--metrics-log-dir", str(LOGS_DIR)]
    else:
        # v5 のローカルメトリクスログ（フォーク拡張: --metrics-log / --metrics-log-dir。
        # レガシーと同じ logs/metrics_log.jsonl 形式で GUI グラフに反映）と、
        # 診断ログ（VRAM・実行時間）の切替 (--resource-logging/--no-resource-logging)。
        if metrics_log_enabled:
            cmd += ["--metrics-log", "--metrics-log-dir", str(LOGS_DIR)]
        if not resource_logging:
            cmd += ["--no-resource-logging"]
    if use_early_stopping and not is_v5:
        cmd += ["--early-stopping",
                "--early-stopping-patience", str(es_patience),
                "--early-stopping-min-delta", str(es_min_delta)]
    if use_ema and not is_v5:
        cmd += ["--ema-decay", str(ema_decay)]

    if resume_enabled and str(resume_checkpoint).strip():
        resume_checkpoint_path = str(resume_checkpoint).strip()
        if Path(resume_checkpoint_path).suffix.lower() == ".safetensors":
            # .safetensors は推論用重みのみ(optimizer/scheduler/step無し)。
            # train.py の仕様上 --resume ではなく --init-checkpoint が必要。
            cmd += ["--init-checkpoint", resume_checkpoint_path]
        else:
            cmd += ["--resume", resume_checkpoint_path]
    elif resume_enabled and is_v5:
        # v5 でパス空欄・resume有効のとき、レガシー（train.py既定: 新世代順に自動参照）と
        # 同じ「自動参照」を成立させる。ローカルに v5 と判定できる既定モデルがある場合のみ
        # --init-checkpoint に補い、無ければ従来通りスクラッチ学習になる。
        _auto_base = _default_base_checkpoint()
        if _read_v5_base_model_config(_auto_base) is not None:
            cmd += ["--init-checkpoint", _auto_base]

    if str(save_mode) in ("Fullのみ", "EMA + Full両方") and not is_v5:
        cmd += ["--save-full"]

    if str(attention_backend) and str(attention_backend) != "sdpa" and not is_v5:
        cmd += ["--attention-backend", str(attention_backend)]

    return cmd


def _start_train(
    manifest, output_dir, config_path,
    use_early_stopping, es_patience, es_min_delta,
    use_ema, ema_decay, resume_enabled, resume_checkpoint, save_mode, num_gpus,
    attention_backend="sdpa",
    # ── フォーク拡張 (v2.61): モデル世代の明示選択・v5 メトリクス/診断ログ ──
    model_version_choice="auto",
    metrics_log_enabled=True,
    resource_logging=True,
    *ui_cfg_args,
) -> tuple[str, str]:
    global _TRAIN_LOG_PATH, _TRAIN_PROC, _TRAIN_ETA_INFO

    with _TRAIN_LOG_LOCK:
        if _TRAIN_PROC is not None and _TRAIN_PROC.poll() is None:
            return "学習が既に実行中です。停止してから再実行してください。", ""

    # 「モデル世代」プルダウンで明示選択された世代と、設定YAML・ベースckptの実測世代が
    # 食い違う場合は開始しない（auto 選択時は従来通り自動判定のみ）。
    _gen_error = _train_generation_mismatch(
        model_version_choice, config_path,
        str(resume_checkpoint).strip() if resume_enabled else "",
    )
    if _gen_error:
        return _gen_error, ""

    cfg_data = _config_from_ui(*ui_cfg_args)
    tmp_config = CONFIGS_DIR / "_train_tmp.yaml"
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    base_cfg = _load_yaml_config(str(config_path)) if Path(config_path).is_file() else {}
    # base checkpoint（resume/初期化先）が v5 なら、config ファイルの選択に関係なく
    # v5 学習として扱う。checkpoint の model config がそのままモデル記述になる（LoRA タブと同じ方針）。
    v5_model_from_ckpt = None
    if resume_enabled and str(resume_checkpoint).strip():
        v5_model_from_ckpt = _read_v5_base_model_config(str(resume_checkpoint).strip())
    # 設定ファイルの model セクションが v5 なら、そのまま merge すると UI 既定の
    # model: {text_heads,...}（v4世代の欄）で上書きされ v5 モデル記述が消えて
    # train.py の世代判定が「未判定」になる。v5 は model/sampling セクションを
    # 設定ファイルのまま保ち、train セクションだけ v5 TrainConfig のキーに限定して
    # UI 値で上書きする（v5 に無い max_latent_steps 等のキーは除外）。
    # v5専用オプション (v2.61): _config_from_ui が分離した "_v5_train" 節は
    # v5 学習のときだけ train 節へ合成する。プリセットYAMLにこの節が含まれて
    # いても tmp config へは写さない（UI の値が正規源）。
    v5_ui_train = cfg_data.pop("_v5_train", None) or {}
    base_cfg.pop("_v5_train", None)
    if _detect_train_generation(config_path) == "v5":
        from dataclasses import fields as _dc_fields
        from irodori_tts.config import TrainConfig as _V5TrainConfig
        _v5_train_keys = {f.name for f in _dc_fields(_V5TrainConfig)}
        ui_train = {k: v for k, v in {**cfg_data.get("train", {}), **v5_ui_train}.items()
                    if k in _v5_train_keys}
        base_cfg["train"] = {**base_cfg.get("train", {}), **ui_train}
        is_v5_run = True
        # .pt の resume はモデル構成が checkpoint で決まる（上流は checkpoint の model を
        # strict=True で load するため、model セクションも checkpoint 記述に揃える）。
        if v5_model_from_ckpt is not None \
                and Path(str(resume_checkpoint).strip()).suffix.lower() == ".pt":
            base_cfg["model"] = v5_model_from_ckpt
    elif v5_model_from_ckpt is not None:
        model_section = dict(v5_model_from_ckpt)
        # 上流の検証はフル学習 train_mode='rf'（本タブの既定）で use_duration_predictor=false を
        # 要求する。推論 checkpoint（.safetensors）の model config は DP を持つため false に
        # 落とす（init-checkpoint でのDP重みは initialization_audit に discarded として記録され破棄）。
        # .pt の resume は checkpoint 側の train_config（train_mode 含む）を後段でミラーするため、
        # duration_only 継続なども model 記述のまま成立させる。
        if not (resume_enabled and Path(str(resume_checkpoint).strip()).suffix.lower() == ".pt"):
            model_section["use_duration_predictor"] = False
        base_cfg["model"] = model_section
        # 選ばれた config ファイルがレガシー世代のときはその train セクションに
        # v5 に無いキーが含まれるため使わず、v5 キーに限定した UI 値のみを使う。
        from dataclasses import fields as _dc_fields
        from irodori_tts.config import TrainConfig as _V5TrainConfig
        _v5_train_keys = {f.name for f in _dc_fields(_V5TrainConfig)}
        base_cfg["train"] = {k: v for k, v in {**cfg_data.get("train", {}), **v5_ui_train}.items()
                             if k in _v5_train_keys}
        is_v5_run = True
    else:
        is_v5_run = False
        # レガシー: fixed_target_latent_steps は 0 指定がエラーになる（未設定=None）。
        _ftls = cfg_data.get("train", {}).get("fixed_target_latent_steps")
        if _ftls is not None and int(_ftls) <= 0:
            cfg_data["train"]["fixed_target_latent_steps"] = None
        base_cfg.update(cfg_data)
    # 上流 v5 の wandb_enabled は本物の W&B 起動（wandb_mode 既定=online → ログイン必須、
    # 未ログインだと init_wandb が UsageError でクラッシュする）。この欄のレガシー GUI での
    # 意味は「ローカルメトリクスログ」で、v5 パイプラインにはその出力自体が無い。
    # 取り違えによる誤起動を防ぐため、W&B プロジェクト名が未設定なら v5 では無効化する
    # （GUI のライブメトリクスはログの step= 行解析で動作する）。プロジェクト名が
    # 指定されていれば本物の W&B として有効（wandb login が必要）。
    if is_v5_run:
        _train_sec = base_cfg.setdefault("train", {})
        if not str(_train_sec.get("wandb_project") or "").strip():
            _train_sec["wandb_enabled"] = False
    # v5 の resume（学習 checkpoint .pt）は、checkpoint に保存された sampling と
    # length_repeat の一致を上流が要求する（restore_resume_state）。さらに dataloader の
    # 状態復元は保存時の worker 構成（num_workers 等）と一致しないと StatefulDataLoader が
    # AssertionError になる。checkpoint 側の値を tmp config に写して再開を成立させる。
    if is_v5_run and resume_enabled and Path(str(resume_checkpoint).strip()).suffix.lower() == ".pt":
        _resume_state = _read_v5_resume_train_state(str(resume_checkpoint).strip())
        if _resume_state is not None:
            if "sampling" in _resume_state:
                base_cfg["sampling"] = _resume_state["sampling"]
            base_cfg.setdefault("train", {}).update(_resume_state.get("train", {}))
    with open(tmp_config, "w", encoding="utf-8") as f:
        yaml.dump(base_cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    cmd_list = _build_train_command(
        manifest, output_dir, tmp_config,
        use_early_stopping, es_patience, es_min_delta,
        use_ema, ema_decay, resume_enabled, resume_checkpoint, save_mode, num_gpus,
        attention_backend,
        base_checkpoint=(str(resume_checkpoint).strip() if resume_enabled else ""),
        metrics_log_enabled=metrics_log_enabled,
        resource_logging=resource_logging,
    )
    cmd = " ".join(cmd_list)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"train_{stamp}.log"

    # ローカルメトリクスログを有効化している場合は開始時にJSONLを初期化
    # （レガシー: wandb_enabled、v5: メトリクスログチェックボックス = metrics_log_enabled）
    _metrics_jsonl = LOGS_DIR / "metrics_log.jsonl"
    _metrics_on = bool(cfg_data.get("train", {}).get("wandb_enabled", False)) \
        or (is_v5_run and bool(metrics_log_enabled))
    if _metrics_on and _metrics_jsonl.exists():
        _metrics_jsonl.write_text("", encoding="utf-8")

    _TRAIN_ETA_INFO.clear()

    with _TRAIN_LOG_LOCK:
        _TRAIN_LOG_PATH = log_path
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）
        proc = subprocess.Popen(
            cmd_list, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _TRAIN_PROC = proc

    import re as _re_train_eta
    _TRAIN_STEP_RE = _re_train_eta.compile(r"step=(\d+)")
    _TRAIN_SPEED_RE = _re_train_eta.compile(r"speed=([0-9.]+)steps/s")
    _TRAIN_ETA_RE = _re_train_eta.compile(r"eta=(.+)")

    def _train_eta_str_to_sec(eta_str: str) -> float:
        import re as _r
        s = eta_str.strip()
        total = 0.0
        m = _r.search(r"(\d+)時間", s)
        if m:
            total += int(m.group(1)) * 3600
        m = _r.search(r"(\d+)分", s)
        if m:
            total += int(m.group(1)) * 60
        m = _r.search(r"(\d+)秒", s)
        if m:
            total += int(m.group(1))
        return total

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                # train.py のログ行から speed= / eta= を直接パース
                if "step=" in line and "loss=" in line:
                    m_step = _TRAIN_STEP_RE.search(line)
                    m_speed = _TRAIN_SPEED_RE.search(line)
                    m_eta = _TRAIN_ETA_RE.search(line)
                    if m_step:
                        current_step = int(m_step.group(1))
                        speed = float(m_speed.group(1)) if m_speed else 0.0
                        eta_sec = _train_eta_str_to_sec(m_eta.group(1)) if m_eta else 0.0
                        _TRAIN_ETA_INFO.update({
                            "step": current_step,
                            "speed": speed,
                            "eta_sec": eta_sec,
                        })
        proc.wait()
        _write_tensorboard_events(log_path)

    threading.Thread(target=_stream, daemon=True).start()
    return f"学習開始 (PID {proc.pid})\nログ: {log_path}", cmd


def _stop_train() -> str:
    global _TRAIN_PROC
    import signal as _signal
    with _TRAIN_LOG_LOCK:
        if _TRAIN_PROC is None or _TRAIN_PROC.poll() is not None:
            return "実行中の学習プロセスはありません。"
        pid = _TRAIN_PROC.pid
        proc = _TRAIN_PROC
    try:
        import os as _os
        _os.kill(pid, _signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    def _deferred_kill():
        import time as _t
        _t.sleep(5)
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
    import threading as _thr
    _thr.Thread(target=_deferred_kill, daemon=True).start()
    return f"学習プロセス (PID {pid}) に停止シグナルを送信しました（最大5秒でシャットダウン）。"


def _read_train_log() -> str:
    with _TRAIN_LOG_LOCK:
        path = _TRAIN_LOG_PATH
        proc = _TRAIN_PROC
    if path is None or not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if proc is not None and proc.poll() is not None:
        rc = proc.returncode
        text += f"\n\n--- 学習終了 (returncode={rc}) ---"
    lines = text.splitlines()
    if len(lines) > 200:
        text = f"... （先頭省略、末尾200行表示）\n" + "\n".join(lines[-200:])
    # ETA情報を末尾に付加（学習中のみ）
    eta = _TRAIN_ETA_INFO
    if eta and proc is not None and proc.poll() is None:
        step = eta.get("step", 0)
        speed = eta.get("speed", 0.0)
        eta_sec = int(eta.get("eta_sec", 0.0))
        h, rem = divmod(eta_sec, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            eta_str = f"{h}時間{m}分"
        elif m > 0:
            eta_str = f"{m}分{s}秒"
        else:
            eta_str = f"{s}秒"
        text += (
            f"\n\n--- ETA: 残り約 {eta_str}"
            f"  (step={step}, {speed:.3f} steps/sec) ---"
        )
    return text


def _parse_train_log_metrics():
    if not _PANDAS_AVAILABLE:
        return None, None
    with _TRAIN_LOG_LOCK:
        path = _TRAIN_LOG_PATH

    _empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
    _empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})

    if path is None or not path.exists():
        return _empty_train, _empty_valid

    import re as _re_metrics
    _RE_STEP = _re_metrics.compile(r"\bstep=(\d+)")
    _RE_LOSS = _re_metrics.compile(r"\bloss=([0-9.eE+\-]+)")
    _RE_RF   = _re_metrics.compile(r"\brf=([0-9.eE+\-]+)")
    _RE_DUR  = _re_metrics.compile(r"\bdur=([0-9.eE+\-]+)")
    _RE_LR   = _re_metrics.compile(r"\blr=([0-9.eE+\-]+)")

    # ① metrics_log.jsonl があればそちらを優先して読む（LOGS_DIR固定）
    jsonl_path = LOGS_DIR / "metrics_log.jsonl"
    if not jsonl_path.exists():
        jsonl_path = None

    train_rows = []
    valid_rows = []

    if jsonl_path is not None and jsonl_path.exists():
        # JSONL から読み込む
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rtype = rec.get("type", "train")
                step  = int(rec["step"])
                loss  = float(rec["loss"])
                rf    = float(rec.get("rf_loss", 0.0))
                if rtype == "train":
                    lr  = float(rec.get("lr", 0.0))
                    dur = float(rec.get("duration_loss", float("nan")))
                    train_rows.append({"step": step, "loss": loss, "rf_loss": rf, "lr": lr, "dur_loss": dur})
                elif rtype == "valid":
                    dur = float(rec.get("duration_loss", float("nan")))
                    valid_rows.append({"step": step, "loss": loss, "rf_loss": rf, "dur_loss": dur})
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    else:
        # JSONL なし → テキストログからパース（wandb_enabled=False の通常運用）
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "step=" not in line or "loss=" not in line:
                continue
            stripped = line.lstrip()
            try:
                m_step = _RE_STEP.search(line)
                m_loss = _RE_LOSS.search(line)
                if not m_step or not m_loss:
                    continue
                step = int(m_step.group(1))
                loss = float(m_loss.group(1))
                m_rf  = _RE_RF.search(line)
                m_dur = _RE_DUR.search(line)
                rf  = float(m_rf.group(1))  if m_rf  else float("nan")
                dur = float(m_dur.group(1)) if m_dur else float("nan")
                if stripped.startswith("valid"):
                    valid_rows.append({"step": step, "loss": loss, "rf_loss": rf, "dur_loss": dur})
                elif stripped.startswith("EarlyStopping"):
                    continue
                else:
                    m_lr = _RE_LR.search(line)
                    lr   = float(m_lr.group(1)) if m_lr else 0.0
                    train_rows.append({"step": step, "loss": loss, "rf_loss": rf, "lr": lr, "dur_loss": dur})
            except (ValueError, AttributeError):
                continue

    df_train = pd.DataFrame(train_rows) if train_rows else _empty_train
    df_valid = pd.DataFrame(valid_rows) if valid_rows else _empty_valid
    return df_train, df_valid


def _write_tensorboard_events(log_path: Path) -> None:
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_dir = LOGS_DIR / "tensorboard" / log_path.stem
        tb_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_dir))
        df_train, df_valid = _parse_train_log_metrics()
        for _, row in df_train.iterrows():
            writer.add_scalar("train/loss",    row["loss"],    int(row["step"]))
            writer.add_scalar("train/rf_loss", row["rf_loss"], int(row["step"]))
            writer.add_scalar("train/lr",      row["lr"],      int(row["step"]))
        for _, row in df_valid.iterrows():
            writer.add_scalar("valid/loss",    row["loss"],    int(row["step"]))
            writer.add_scalar("valid/rf_loss", row["rf_loss"], int(row["step"]))
        writer.close()
        print(f"[gradio] TensorBoardイベント保存: {tb_dir}", flush=True)
    except ImportError:
        pass
    finally:
        df_train, df_valid = _parse_train_log_metrics()
        if df_train is not None and not df_train.empty:
            csv_path = LOGS_DIR / f"{log_path.stem}_metrics.csv"
            df_train.to_csv(csv_path, index=False)
            print(f"[gradio] メトリクスCSV保存: {csv_path}", flush=True)
        if df_valid is not None and not df_valid.empty:
            csv_path_v = LOGS_DIR / f"{log_path.stem}_valid_metrics.csv"
            df_valid.to_csv(csv_path_v, index=False)
            print(f"[gradio] バリデーションCSV保存: {csv_path_v}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# モデルマージ タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _merge_scan() -> list[str]:
    return scan_checkpoints_for_merge()


def _run_merge_ui(
    path_a, path_b,
    method,
    alpha,
    lambda_a, lambda_b,
    base_path_ta,
    use_partial,
    text_method, text_alpha, text_lam_a, text_lam_b,
    speaker_method, speaker_alpha, speaker_lam_a, speaker_lam_b,
    diffusion_method, diffusion_alpha, diffusion_lam_a, diffusion_lam_b,
    io_method, io_alpha, io_lam_a, io_lam_b,
    use_lora,
    lora_base, lora_donor, lora_scale,
    lora_grp_text, lora_grp_speaker, lora_grp_diffusion, lora_grp_io,
    output_format,
    output_dir,
) -> str:
    def _norm(a, b):
        t = float(a) + float(b)
        return (float(a) / t, float(b) / t) if t > 0 else (0.5, 0.5)

    group_methods = None
    if use_partial:
        def _group_cfg(meth, al, la, lb):
            if meth == "task_arithmetic":
                na, nb = _norm(la, lb)
                return {"method": meth, "lambda_a": na, "lambda_b": nb}
            return {"method": meth, "alpha": float(al)}
        group_methods = {
            "text":          _group_cfg(text_method,     text_alpha,     text_lam_a,     text_lam_b),
            "speaker":       _group_cfg(speaker_method,  speaker_alpha,  speaker_lam_a,  speaker_lam_b),
            "diffusion_core":_group_cfg(diffusion_method,diffusion_alpha,diffusion_lam_a,diffusion_lam_b),
            "io":            _group_cfg(io_method,       io_alpha,       io_lam_a,       io_lam_b),
        }

    lora_targets = []
    if lora_grp_text:      lora_targets.append("text")
    if lora_grp_speaker:   lora_targets.append("speaker")
    if lora_grp_diffusion: lora_targets.append("diffusion_core")
    if lora_grp_io:        lora_targets.append("io")

    la_norm, lb_norm = _norm(lambda_a, lambda_b)

    success, message = run_merge(
        path_a=str(path_a),
        path_b=str(path_b),
        method=str(method),
        alpha=float(alpha),
        lambda_a=la_norm,
        lambda_b=lb_norm,
        base_path=str(base_path_ta) if base_path_ta else None,
        use_partial=bool(use_partial),
        group_methods=group_methods,
        use_lora_inject=bool(use_lora),
        lora_base_path=str(lora_base) if lora_base else None,
        lora_donor_path=str(lora_donor) if lora_donor else None,
        lora_scale=float(lora_scale),
        lora_target_groups=lora_targets if lora_targets else None,
        output_format="safetensors" if output_format == ".safetensors" else "pt",
        output_dir=str(output_dir) if output_dir else None,
    )
    return message

# ─────────────────────────────────────────────────────────────────────────────
# Convert タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _run_convert(input_pt: str) -> str:
    if not str(input_pt).strip():
        return "エラー: 変換対象の .pt ファイルを選択してください。"
    p = Path(input_pt)
    if not p.is_file():
        return f"エラー: ファイルが見つかりません: {p}"
    cmd = f"{sys.executable} {BASE_DIR / 'convert_checkpoint_to_safetensors.py'} {p}"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        out = result.stdout + result.stderr
        if result.returncode == 0:
            safetensors_path = p.with_suffix(".safetensors")
            return f"変換完了: {safetensors_path}\n\n{out}"
        else:
            return f"変換失敗 (returncode={result.returncode}):\n{out}"
    except subprocess.TimeoutExpired:
        return "エラー: タイムアウト (300秒超過)"
    except Exception as e:
        return f"エラー: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Tools タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

_DS_LOG_PATH: Path | None = None
_DS_PROC: subprocess.Popen | None = None
_DS_LOG_LOCK = threading.Lock()


# データセット作成タブの引数名（build_ui 側の _ds_all_inputs の順序と一致させること）
_DS_ARG_NAMES = (
    "mode", "input_path", "slice_output",
    "min_sec", "max_sec", "threshold", "min_silence_ms", "speech_pad_ms",
    "target_sr_enabled", "target_sr", "recursive_slice",
    "caption_input", "manifest_output_dir", "manifest_filename",
    "output_format", "whisper_model", "language",
    "model_version", "speaker_id", "caption_spec", "caption_text",
    "recursive_caption", "device", "model_cache_dir", "overwrite_existing",
)

_DS_MODE_SLICE   = "スライスのみ"
_DS_MODE_CAPTION = "キャプションのみ"
_DS_MODE_PIPELINE = "パイプライン（スライス→キャプション）"

# 対象モデルバージョン → manifest列仕様（dataset_tools.MODEL_VERSION_KEYS と対応）
_DS_VERSION_CHOICES = [
    ("v1: テキストのみ（dim128・旧世代）", "v1"),
    ("v2: テキストのみ（dim32・旧世代）", "v2"),
    ("v3: +話者ID列（参照音声学習）", "v3"),
    ("v3-VoiceDesign: +caption列", "v3_voicedesign"),
    ("v4/v4.1: 話者ID+caption列（同時学習・推奨）", "v4"),
    ("v5/v5.1: 話者ID+voice/style caption列（音声分析caption・v5コア）", "v5"),
]

# caption列の内容仕様（プルダウンで選択）
_DS_CAPTION_SPEC_CHOICES = [
    ("音声分析で自動生成（LLM・CSVのみ・v4推奨）", "acoustic"),
    ("固定テキスト（全ファイルへ同一captionを付与）", "fixed"),
    ("文字起こしテキストをそのまま使用", "transcript"),
]


def _ds_wanted_columns(model_version_value: str) -> tuple[bool, bool, bool]:
    """選択されたモデルバージョンから (speaker列, caption列, voice/style caption列) の要否を解決。"""
    cols = dataset_tools.MANIFEST_COLUMNS_FOR_VERSION.get(str(model_version_value).strip(), ())
    return ("speaker" in cols, "caption" in cols, "voice_captions" in cols)


def _ds_version_ui_updates(model_version_value: str, caption_spec: str) -> tuple:
    """Dataset作成タブ: バージョン・caption仕様に合わせた gr.update 群（UI連動の中身）。

    返り値の順序は _ds_version_outputs（ds_version_info を除く）と対応する:
      (speaker_row, caption_row, caption_text,
       ec_accordion, ec_enabled, tc_accordion, tc_enabled)
    v5は絵文字caption不使用のため、絵文字設定を隠してタグcaption設定へ切り替える。
    """
    want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(str(model_version_value or "").strip())
    spec = str(caption_spec or "").strip()
    force_ec = want_caption and spec == "acoustic"
    if want_caption_pair:
        # v5: 絵文字工程は無効化して設定枠を隠す。タグcaptionは必ず使うため自動で有効化
        ec_acc_update = gr.update(visible=False)
        ec_val_update = gr.update(value=False)
        tc_acc_update = gr.update(visible=True, open=True)
        tc_val_update = gr.update(value=True)
    else:
        ec_acc_update = gr.update(visible=True)
        ec_val_update = gr.update(value=True) if force_ec else gr.update()
        tc_acc_update = gr.update(visible=False)
        tc_val_update = gr.update(value=False)
    return (
        gr.update(visible=want_speaker),
        gr.update(visible=want_caption),
        gr.update(visible=want_caption and spec == "fixed"),
        ec_acc_update, ec_val_update,
        tc_acc_update, tc_val_update,
    )


def _ds_manifest_path(kw: dict) -> Path:
    fmt_ext = "csv" if str(kw["output_format"]).strip() == "CSV" else "jsonl"
    return Path(str(kw["manifest_output_dir"]).strip()) / f"{str(kw['manifest_filename']).strip()}.{fmt_ext}"


def _ds_version_info_text(model_version_value: str) -> str:
    """選択中モデルバージョンのmanifest列仕様説明文（UI表示用）。"""
    want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(model_version_value)
    cols = "file_name,text"
    if want_speaker:
        cols += ",speaker"
    if want_caption:
        cols += ",caption"
    if want_caption_pair:
        cols += ",voice_captions,style_captions"
    notes = {
        "v1": "v1はtext列のみ使用（speaker/caption列なし・dim128）",
        "v2": "v2はtext列のみ使用（speaker/caption列なし・dim32）",
        "v3": "v3は参照音声で話者を条件付け（speaker列）",
        "v3_voicedesign": "v3-VoiceDesignはcaption列で声質・スタイルを条件付け",
        "v4": "v4/v4.1は話者IDとcaptionを同時に使用（参照音声+caption+話者トークン）",
        "v5": "v5/v5.1は話者IDとvoice_captions/style_captions列を使用"
              "（声質・話し方を音声分析captionで条件付け。各2〜4候補・日英。"
              "text列には根拠のあるインラインタグのみ挿入）",
    }
    note = notes.get(str(model_version_value).strip(), "")
    return f"出力列: {cols}" + (f"　※ {note}" if note else "")


def _validate_dataset_request(kw: dict) -> tuple[list[str], list[str]]:
    """ガードレール: 操作ミス・予期せぬ衝突を起動前に検出して (エラー, 警告) を返す。"""
    errors: list[str] = []
    warnings: list[str] = []

    mode = str(kw["mode"]).strip()
    do_slice   = mode in (_DS_MODE_SLICE, _DS_MODE_PIPELINE)
    do_caption = mode in (_DS_MODE_CAPTION, _DS_MODE_PIPELINE)

    if do_slice:
        try:
            min_sec = float(kw["min_sec"])
            max_sec = float(kw["max_sec"])
            if min_sec <= 0:
                errors.append("最小セグメント長は0より大きい値にしてください")
            if max_sec < min_sec:
                errors.append(f"最大セグメント長({max_sec})は最小セグメント長({min_sec})より小さい値を指定できません")
        except (TypeError, ValueError):
            errors.append("最小/最大セグメント長は数値で指定してください")
        try:
            if int(kw["min_silence_ms"]) < 0 or int(kw["speech_pad_ms"]) < 0:
                errors.append("無音最短継続時間・発話前後パディングは0以上の整数にしてください")
        except (TypeError, ValueError):
            errors.append("無音最短継続時間・発話前後パディングは整数で指定してください")
        if kw["target_sr_enabled"]:
            try:
                if int(kw["target_sr"] or 0) <= 0:
                    errors.append("リサンプルが有効ですがリサンプル先SRが不正です")
            except (TypeError, ValueError):
                errors.append("リサンプル先SRは整数で指定してください")
        try:
            in_res = Path(str(kw["input_path"]).strip()).resolve()
            out_res = Path(str(kw["slice_output"]).strip()).resolve()
            if in_res == out_res or in_res in out_res.parents:
                warnings.append("スライス出力フォルダが入力パスの配下です。前回生成物が再入力になる可能性があります")
        except OSError:
            pass

    if do_caption:
        mv = str(kw.get("model_version") or "").strip()
        if mv and mv not in dataset_tools.MODEL_VERSION_KEYS:
            errors.append(f"未知のモデルバージョンです: {mv}")
        want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(mv)
        spec = str(kw.get("caption_spec") or "").strip()
        if want_caption_pair:
            # v5: voice/style caption列は音声分析工程（CSV経由）でのみ埋められる
            if str(kw["output_format"]).strip() != "CSV":
                errors.append("v5のvoice/style caption列はCSV形式のみ対応です。出力形式をCSVにしてください")
        elif want_caption:
            if spec not in dataset_tools.CAPTION_SOURCES:
                errors.append("caption列仕様を選択してください")
            elif spec == "fixed" and not str(kw.get("caption_text") or "").strip():
                errors.append("caption仕様が「固定テキスト」ですがcaptionテキストが空です")
            elif spec == "acoustic" and str(kw["output_format"]).strip() != "CSV":
                errors.append("音声分析caption（acoustic）はCSV形式のみ対応です。出力形式をCSVにしてください")
        if want_speaker and not str(kw.get("speaker_id") or "").strip():
            warnings.append("話者IDが空です。speaker列は空で出力されます（学習時は話者ID無しとして扱われます）")

        fname = str(kw["manifest_filename"]).strip()
        if not fname or any(sep in fname for sep in ("/", "\\")):
            errors.append("manifestファイル名はパス区切り記号なしで指定してください")
        if str(kw["manifest_output_dir"]).strip() == "":
            errors.append("manifest保存先フォルダが空です")
        elif _ds_manifest_path(kw).exists() and not kw.get("overwrite_existing"):
            errors.append(
                f"manifestが既に存在します: {_ds_manifest_path(kw)}\n"
                "ファイル名を変えるか「既存manifestを上書き許可」を有効にしてください"
            )
        if str(kw["whisper_model"]) in ("large-v3", "large-v2", "large") and str(kw["device"]).strip() != "cpu":
            warnings.append("large系WhisperモデルはVRAMを多く使用します。メモリ不足エラーの場合は小さいモデルまたはCPUを選択してください")

    return errors, warnings


def _build_dataset_command(*args) -> list[str]:
    kw = dict(zip(_DS_ARG_NAMES, args))
    return _build_dataset_command_kw(kw)


def _build_dataset_command_kw(kw: dict) -> list[str]:
    mode = str(kw["mode"]).strip()
    fmt_ext = "csv" if str(kw["output_format"]).strip() == "CSV" else "jsonl"
    manifest_path = _ds_manifest_path(kw)

    if mode == _DS_MODE_SLICE:
        cmd = [sys.executable, str(DATASET_TOOLS), "slice",
               "--input", str(kw["input_path"]),
               "--output", str(kw["slice_output"]),
               "--min-sec", str(kw["min_sec"]),
               "--max-sec", str(kw["max_sec"]),
               "--threshold", str(kw["threshold"]),
               "--min-silence-ms", str(int(kw["min_silence_ms"])),
               "--speech-pad-ms",  str(int(kw["speech_pad_ms"])),
               ]
        if kw["target_sr_enabled"] and int(kw["target_sr"]) > 0:
            cmd += ["--target-sr", str(int(kw["target_sr"]))]
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if kw["recursive_slice"]:
            cmd += ["--recursive"]

    elif mode == _DS_MODE_CAPTION:
        language = str(kw["language"])
        lang = "" if language in ("自動検出", "auto", "") else language
        cmd = [sys.executable, str(DATASET_TOOLS), "caption",
               "--input", str(kw["caption_input"]),
               "--output-manifest", str(manifest_path),
               "--format", fmt_ext,
               "--model", str(kw["whisper_model"]),
               ]
        if lang:
            cmd += ["--language", lang]
        cmd += _ds_column_args(kw)
        if kw["recursive_caption"]:
            cmd += ["--recursive"]
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if str(kw["model_cache_dir"]).strip():
            cmd += ["--model-cache-dir", str(kw["model_cache_dir"]).strip()]

    else:
        language = str(kw["language"])
        lang = "" if language in ("自動検出", "auto", "") else language
        cmd = [sys.executable, str(DATASET_TOOLS), "pipeline",
               "--input", str(kw["input_path"]),
               "--slice-output", str(kw["slice_output"]),
               "--output-manifest", str(manifest_path),
               "--format", fmt_ext,
               "--min-sec", str(kw["min_sec"]),
               "--max-sec", str(kw["max_sec"]),
               "--threshold", str(kw["threshold"]),
               "--min-silence-ms", str(int(kw["min_silence_ms"])),
               "--speech-pad-ms",  str(int(kw["speech_pad_ms"])),
               "--model", str(kw["whisper_model"]),
               ]
        if kw["target_sr_enabled"] and int(kw["target_sr"]) > 0:
            cmd += ["--target-sr", str(int(kw["target_sr"]))]
        if lang:
            cmd += ["--language", lang]
        cmd += _ds_column_args(kw)
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if str(kw["model_cache_dir"]).strip():
            cmd += ["--model-cache-dir", str(kw["model_cache_dir"]).strip()]

    return cmd


def _ds_column_args(kw: dict) -> list[str]:
    """モデルバージョン別の列仕様引数（--model-version / --speaker-id / --caption-source）を組み立てる。"""
    args: list[str] = []
    mv = str(kw.get("model_version") or "").strip()
    if not mv:
        return args
    args += ["--model-version", mv]
    want_speaker, want_caption, _want_caption_pair = _ds_wanted_columns(mv)
    if want_speaker:
        speaker_value = str(kw.get("speaker_id") or "").strip()
        if speaker_value:
            args += ["--speaker-id", speaker_value]
    if want_caption:
        spec = str(kw.get("caption_spec") or "transcript").strip()
        args += ["--caption-source", spec]
        if spec == "fixed":
            cap_text = str(kw.get("caption_text") or "").strip()
            if cap_text:
                args += ["--voice-design-caption", cap_text]
    return args


def _start_dataset_job(*args) -> tuple[str, str]:
    global _DS_LOG_PATH, _DS_PROC

    with _DS_LOG_LOCK:
        if _DS_PROC is not None and _DS_PROC.poll() is None:
            return "別のジョブが実行中です。停止してから再実行してください。", ""

    kw = dict(zip(_DS_ARG_NAMES, args))
    errors, warnings = _validate_dataset_request(kw)
    if errors:
        return "⛔ ガードレールチェックで停止しました:\n- " + "\n- ".join(errors), ""

    cmd_list = _build_dataset_command_kw(kw)
    cmd_str  = " ".join(cmd_list)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"dataset_{stamp}.log"

    with _DS_LOG_LOCK:
        _DS_LOG_PATH = log_path
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）
        proc = subprocess.Popen(
            cmd_list, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _DS_PROC = proc

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()

    threading.Thread(target=_stream, daemon=True).start()
    status = f"実行開始 (PID {proc.pid})\nログ: {log_path}"
    if warnings:
        status += "\n⚠️ " + "\n⚠️ ".join(warnings)
    return status, cmd_str


def _stop_dataset_job() -> str:
    global _DS_PROC
    with _DS_LOG_LOCK:
        if _DS_PROC is None or _DS_PROC.poll() is not None:
            return "実行中のジョブはありません。"
        _DS_PROC.terminate()
        return f"ジョブ (PID {_DS_PROC.pid}) に停止シグナルを送信しました。"


def _read_dataset_log() -> str:
    with _DS_LOG_LOCK:
        path = _DS_LOG_PATH
        proc = _DS_PROC
    if path is None or not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if proc is not None and proc.poll() is not None:
        rc = proc.returncode
        text += f"\n\n--- 完了 (returncode={rc}) ---"
    lines = text.splitlines()
    if len(lines) > 300:
        text = "... （先頭省略、末尾300行表示）\n" + "\n".join(lines[-300:])
    return text


def _memory_status_text() -> str:
    """利用可能なメモリ/VRAMの表示。Whisperモデル読込時の実ガードレール
    （compute_type自動降格・警告）は dataset_tools 側で実施される。"""
    vram_gb, ram_gb = dataset_tools.get_free_memory_gb(None)
    parts = []
    if ram_gb is not None:
        parts.append(f"空きメモリ {ram_gb:.1f}GB")
    if vram_gb is not None:
        parts.append(f"空きVRAM {vram_gb:.1f}GB")
    if not parts:
        return "メモリ状態を計測できませんでした"
    return " / ".join(parts) + "　（Whisperモデル読込時はガードレールが利用可能メモリに応じて自動で量子化方式を選びます）"


# ─────────────────────────────────────────────────────────────────────────────
# 絵文字キャプション ロジック
# ─────────────────────────────────────────────────────────────────────────────

_EMOJI_API_KEYS = {
    "LM Studio（ローカル）": "lm_studio",
    "Groq": "groq",
    "OpenAI（ChatGPT）": "openai",
    "Together AI": "together",
}
_EMOJI_DEFAULT_MODELS = {
    "lm_studio": "",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
}


def _append_emoji_to_ds_log(log_path: Path, message: str) -> None:
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")
            f.flush()
    except Exception:
        pass


def _run_emoji_caption_inline(
    csv_path: str,
    wav_dir: str,
    api_label: str,
    api_key: str = "",
    model_version_value: str = "",
    voice_caption: bool = False,
    tag_caption: bool = False,
) -> None:
    global _DS_PROC, _DS_LOG_PATH

    api_key_str = _EMOJI_API_KEYS.get(api_label, "lm_studio")

    cmd = [
        sys.executable, str(DATASET_TOOLS), "emoji_caption",
        "--csv",     str(csv_path).strip(),
        "--wav-dir", str(wav_dir).strip(),
        "--api",     api_key_str,
    ]
    if api_key_str != "lm_studio" and str(api_key).strip():
        cmd += ["--api-key", str(api_key).strip()]
    if str(model_version_value).strip():
        cmd += ["--model-version", str(model_version_value).strip()]
        if tag_caption:
            cmd += ["--tag-caption"]
        elif voice_caption:
            cmd += ["--voice-caption"]
    elif voice_caption:
        cmd += ["--voice-design"]

    # システムプロンプトファイル（⚙️設定タブで指定したパス。既定=gui_setting/内の初期テキスト）
    emoji_pf = str(_PROMPT_FILES.get("emoji") or "").strip()
    voice_pf = str(_PROMPT_FILES.get("voice") or "").strip()
    tag_pf   = str(_PROMPT_FILES.get("tag") or "").strip()
    if emoji_pf:
        cmd += ["--emoji-prompt-file", emoji_pf]
    if voice_pf:
        cmd += ["--voice-prompt-file", voice_pf]
    if tag_pf:
        cmd += ["--tag-prompt-file", tag_pf]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）

    with _DS_LOG_LOCK:
        log_path = _DS_LOG_PATH
        _append_emoji_to_ds_log(log_path, f"\n{'='*60}")
        _append_emoji_to_ds_log(log_path, "🎭 絵文字キャプション開始")
        _append_emoji_to_ds_log(log_path, f"{'='*60}")
        proc = subprocess.Popen(
            cmd, shell=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _DS_PROC = proc

    def _stream():
        with open(log_path, "a", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()
        rc = proc.returncode
        _append_emoji_to_ds_log(log_path, f"\n--- 絵文字キャプション完了 (returncode={rc}) ---")

    threading.Thread(target=_stream, daemon=True).start()


# ─────────────────────────────────────────────────────────────────────────────
# LoRA 学習タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _build_lora_train_command(
    base_model, manifest, output_dir, run_name,
    lora_rank, lora_alpha, lora_dropout, target_modules,
    save_mode, attention_backend,
    use_early_stopping, es_patience, es_min_delta,
    use_ema, ema_decay,
    resume_enabled, resume_lora_path,
    batch_size, grad_accum, lr, optimizer, lr_scheduler, warmup_steps,
    max_steps, save_every, log_every,
    valid_ratio, valid_every,
    wandb_enabled, wandb_project, wandb_run_name,
    seed,
    model_version_choice="auto",
    modules_to_save="auto",
    grad_checkpoint=False, grad_ckpt_store_every=0,
    # ── フォーク拡張 (v2.61): 診断ログ（VRAM・実行時間）の出力切替 ──
    resource_logging=True,
) -> list[str]:
    _gen_error = _lora_generation_mismatch(base_model, model_version_choice)
    if _gen_error:
        raise ValueError(_gen_error)

    cmd = [sys.executable, str(BASE_DIR / "lora_train.py")]
    cmd += ["--base-model", str(base_model)]
    cmd += ["--manifest", str(manifest)]

    _run_name = str(run_name).strip() if str(run_name).strip() else ""
    if _run_name:
        cmd += ["--run-name", _run_name]

    if str(output_dir).strip():
        cmd += ["--output-dir", str(output_dir).strip()]

    cmd += [
        "--lora-rank", str(int(lora_rank)),
        "--lora-alpha", str(float(lora_alpha)),
        "--lora-dropout", str(float(lora_dropout)),
        "--target-modules", str(target_modules).strip() or "auto",
        "--modules-to-save", str(modules_to_save).strip() or "auto",
        "--model-version", str(model_version_choice).strip() or "auto",
        "--batch-size", str(int(batch_size)),
        "--gradient-accumulation-steps", str(int(grad_accum)),
        "--lr", str(float(lr)),
        "--optimizer", str(optimizer),
        "--lr-scheduler", str(lr_scheduler),
        "--warmup-steps", str(int(warmup_steps)),
        "--max-steps", str(int(max_steps)),
        "--save-every", str(int(save_every)),
        "--log-every", str(int(log_every)),
        "--seed", str(int(seed)),
        "--caption-condition-dropout", "0.1",
    ]

    if str(attention_backend) != "sdpa":
        cmd += ["--attention-backend", str(attention_backend)]

    if grad_checkpoint:
        cmd += ["--grad-checkpoint"]
        if int(grad_ckpt_store_every) > 0:
            cmd += ["--grad-checkpoint-store-every", str(int(grad_ckpt_store_every))]

    if str(save_mode) == "EMA + Full両方":
        cmd += ["--save-full"]

    if use_ema:
        cmd += ["--ema-decay", str(float(ema_decay))]

    if float(valid_ratio) > 0.0:
        cmd += ["--valid-ratio", str(float(valid_ratio))]
        if int(valid_every) > 0:
            cmd += ["--valid-every", str(int(valid_every))]

    if use_early_stopping and float(valid_ratio) > 0.0:
        cmd += [
            "--early-stopping",
            "--early-stopping-patience", str(int(es_patience)),
            "--early-stopping-min-delta", str(float(es_min_delta)),
        ]

    # ローカルメトリクスログ（常に LOGS_DIR へ出力）
    cmd += ["--metrics-log-dir", str(LOGS_DIR)]

    # 診断ログ（VRAM・実行時間）の切替 (v2.61)
    cmd += ["--resource-logging" if resource_logging else "--no-resource-logging"]

    if resume_enabled and str(resume_lora_path).strip():
        cmd += ["--resume-lora", str(resume_lora_path).strip()]

    return cmd


def _start_lora_train(*args) -> tuple[str, str]:
    global _LORA_TRAIN_PROC, _LORA_TRAIN_LOG_PATH, _LORA_ETA_INFO

    with _LORA_TRAIN_LOG_LOCK:
        if _LORA_TRAIN_PROC is not None and _LORA_TRAIN_PROC.poll() is None:
            return "LoRA学習が既に実行中です。停止してから再実行してください。", ""

    try:
        cmd_list = _build_lora_train_command(*args)
    except ValueError as e:
        # モデル世代の不一致など、開始前に弾くべき設定 (v2.61)
        return f"開始出来ません: {e}", ""
    cmd_str = " ".join(cmd_list)

    # _build_lora_train_command のシグネチャ順 (0-indexed):
    # 0:base_model 1:manifest 2:output_dir 3:run_name 4:lora_rank 5:lora_alpha
    # 6:lora_dropout 7:target_modules 8:save_mode 9:attention_backend
    # 10:use_early_stopping 11:es_patience 12:es_min_delta 13:use_ema 14:ema_decay
    # 15:resume_enabled 16:resume_lora_path 17:batch_size 18:grad_accum 19:lr
    # 20:optimizer 21:lr_scheduler 22:warmup_steps 23:max_steps ...
    try:
        _max_steps = int(args[23])
    except (IndexError, ValueError, TypeError):
        _max_steps = 0

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"lora_train_{stamp}.log"

    # ローカルメトリクスログを有効化している場合は開始時にJSONLを初期化
    try:
        _lora_metrics_enabled = bool(args[28])
    except (IndexError, TypeError):
        _lora_metrics_enabled = False
    _lora_metrics_jsonl = LOGS_DIR / "lora_metrics_log.jsonl"
    if _lora_metrics_enabled and _lora_metrics_jsonl.exists():
        _lora_metrics_jsonl.write_text("", encoding="utf-8")

    _LORA_ETA_INFO.clear()

    with _LORA_TRAIN_LOG_LOCK:
        _LORA_TRAIN_LOG_PATH = log_path
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd_list, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _LORA_TRAIN_PROC = proc

    import re as _re_eta
    _STEP_RE = _re_eta.compile(r"step=(\d+)")
    import re as _re_speed
    _SPEED_RE = _re_speed.compile(r"speed=([0-9.]+)steps/s")
    _ETA_STR_RE = _re_speed.compile(r"eta=(.+)")

    def _eta_str_to_sec(eta_str: str) -> float:
        """lora_train.py が出力する eta= 文字列を秒数に変換する。
        フォーマット: 〇時間〇分 / 〇分〇秒 / 〇秒
        """
        import re as _r
        s = eta_str.strip()
        total = 0.0
        m = _r.search(r"(\d+)時間", s)
        if m:
            total += int(m.group(1)) * 3600
        m = _r.search(r"(\d+)分", s)
        if m:
            total += int(m.group(1)) * 60
        m = _r.search(r"(\d+)秒", s)
        if m:
            total += int(m.group(1))
        return total

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                # ステップ行からstep/speed/etaを直接パースして更新
                # lora_train.py が計算した値をそのまま使うことで二重計算のズレを排除
                if "step=" in line and "loss=" in line:
                    m_step = _STEP_RE.search(line)
                    m_speed = _SPEED_RE.search(line)
                    m_eta = _ETA_STR_RE.search(line)
                    if m_step and _max_steps > 0:
                        current_step = int(m_step.group(1))
                        speed = float(m_speed.group(1)) if m_speed else 0.0
                        eta_sec = _eta_str_to_sec(m_eta.group(1)) if m_eta else 0.0
                        _LORA_ETA_INFO.update({
                            "step": current_step,
                            "max_steps": _max_steps,
                            "speed": speed,
                            "eta_sec": eta_sec,
                        })
        proc.wait()

    threading.Thread(target=_stream, daemon=True).start()

    warning = ""
    if bool(args[10]) and float(args[26]) <= 0.0:
        warning = "\n⚠️ Early Stopping は valid_ratio=0 のため無効化されました。"
    return f"LoRA学習開始 (PID {proc.pid})\nログ: {log_path}{warning}", cmd_str


def _stop_lora_train() -> str:
    global _LORA_TRAIN_PROC
    import signal as _signal
    with _LORA_TRAIN_LOG_LOCK:
        if _LORA_TRAIN_PROC is None or _LORA_TRAIN_PROC.poll() is not None:
            return "実行中のLoRA学習プロセスはありません。"
        pid = _LORA_TRAIN_PROC.pid
        proc = _LORA_TRAIN_PROC
    # SIGINTでグレースフルシャットダウンを試みる（DataLoaderが正常終了できる）
    try:
        import os as _os
        _os.kill(pid, _signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    # 最大5秒待機し、まだ生きていれば強制終了
    def _deferred_kill():
        import time as _t
        _t.sleep(5)
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
    import threading as _thr
    _thr.Thread(target=_deferred_kill, daemon=True).start()
    return f"LoRA学習プロセス (PID {pid}) に停止シグナルを送信しました（最大5秒でシャットダウン）。"


def _parse_lora_log_metrics():
    """LoRA学習のメトリクスをJSONLまたはテキストログからパースして返す。
    戻り値: (df_train, df_valid) — pandas未インストール時は (None, None)。
    """
    if not _PANDAS_AVAILABLE:
        return None, None
    with _LORA_TRAIN_LOG_LOCK:
        path = _LORA_TRAIN_LOG_PATH

    _empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
    _empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})

    # JSONL優先（LOGS_DIR/lora_metrics_log.jsonl）
    jsonl_path = LOGS_DIR / "lora_metrics_log.jsonl"
    if not jsonl_path.exists():
        jsonl_path = None

    train_rows: list[dict] = []
    valid_rows: list[dict] = []

    if jsonl_path is not None:
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rtype = rec.get("type", "train")
                step  = int(rec["step"])
                loss  = float(rec["loss"])
                rf    = float(rec.get("rf_loss", 0.0))
                if rtype == "train":
                    lr = float(rec.get("lr", 0.0))
                    train_rows.append({"step": step, "loss": loss, "rf_loss": rf, "lr": lr})
                elif rtype == "valid":
                    valid_rows.append({"step": step, "loss": loss, "rf_loss": rf})
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    elif path is not None and path.exists():
        # テキストログからパース（JSONLなし時のフォールバック）
        import re as _re_lora
        _RE_STEP = _re_lora.compile(r"\bstep=(\d+)")
        _RE_LOSS = _re_lora.compile(r"\bloss=([0-9.eE+\-]+)")
        _RE_RF   = _re_lora.compile(r"\brf=([0-9.eE+\-]+)")
        _RE_LR   = _re_lora.compile(r"\blr=([0-9.eE+\-]+)")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "step=" not in line or "loss=" not in line:
                continue
            stripped = line.lstrip()
            try:
                m_step = _RE_STEP.search(line)
                m_loss = _RE_LOSS.search(line)
                if not m_step or not m_loss:
                    continue
                step = int(m_step.group(1))
                loss = float(m_loss.group(1))
                m_rf = _RE_RF.search(line)
                rf   = float(m_rf.group(1)) if m_rf else float("nan")
                if stripped.startswith("valid"):
                    valid_rows.append({"step": step, "loss": loss, "rf_loss": rf})
                elif not stripped.startswith("EarlyStopping"):
                    m_lr = _RE_LR.search(line)
                    lr   = float(m_lr.group(1)) if m_lr else 0.0
                    train_rows.append({"step": step, "loss": loss, "rf_loss": rf, "lr": lr})
            except (ValueError, AttributeError):
                continue

    df_train = pd.DataFrame(train_rows) if train_rows else _empty_train
    df_valid = pd.DataFrame(valid_rows) if valid_rows else _empty_valid
    return df_train, df_valid


def _read_lora_train_log() -> str:
    with _LORA_TRAIN_LOG_LOCK:
        path = _LORA_TRAIN_LOG_PATH
        proc = _LORA_TRAIN_PROC
    if path is None or not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if proc is not None and proc.poll() is not None:
        text += f"\n\n--- LoRA学習終了 (returncode={proc.returncode}) ---"
    lines = text.splitlines()
    if len(lines) > 200:
        text = "... （先頭省略、末尾200行表示）\n" + "\n".join(lines[-200:])
    # ETA情報を末尾に付加（学習中のみ）
    eta = _LORA_ETA_INFO
    if eta and proc is not None and proc.poll() is None:
        step = eta.get("step", 0)
        max_steps = eta.get("max_steps", 0)
        speed = eta.get("speed", 0.0)
        eta_sec = int(eta.get("eta_sec", 0.0))
        h, rem = divmod(eta_sec, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            eta_str = f"{h}時間{m}分"
        elif m > 0:
            eta_str = f"{m}分{s}秒"
        else:
            eta_str = f"{s}秒"
        progress_pct = (step / max_steps * 100) if max_steps > 0 else 0.0
        text += (
            f"\n\n--- ETA: 残り約 {eta_str}"
            f"  ({step}/{max_steps} steps, {progress_pct:.1f}%,"
            f" {speed:.3f} steps/sec) ---"
        )
    return text


def _run_lora_convert(input_full_dir: str, force: bool = False) -> str:
    if not str(input_full_dir).strip():
        return "エラー: 変換対象の _full フォルダを選択してください。"
    p = Path(input_full_dir)
    if not p.is_dir():
        return f"エラー: フォルダが存在しません: {p}"
    cmd = [sys.executable, str(BASE_DIR / "convert_lora_checkpoint.py"), str(p)]
    if force:
        cmd += ["--force"]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (result.stdout + result.stderr).strip()
    if result.returncode == 0:
        return f"変換完了\n\n{out}"
    else:
        return f"変換失敗 (returncode={result.returncode}):\n{out}"


# ─────────────────────────────────────────────────────────────────────────────
# モデル量子化 タブ ロジック
# ─────────────────────────────────────────────────────────────────────────────

def _quant_scan() -> list[str]:
    """checkpoints/ 配下の推論用 .safetensors を列挙（モデル量子化タブ用）。"""
    return [p for p in _merge_scan() if p.lower().endswith(".safetensors")]


def _run_quantize_ui(
    input_ckpt,
    quantization,
    profile,
    int4_group_size,
    device,
    output_dir,
    force,
) -> str:
    if not str(input_ckpt).strip():
        return "エラー: 量子化対象の .safetensors ファイルを選択してください。"
    p = Path(str(input_ckpt).strip())
    if not p.is_file():
        return f"エラー: ファイルが見つかりません: {p}"

    try:
        out_path = None
        out_dir = str(output_dir).strip()
        if out_dir:
            out_path = str(Path(out_dir) / default_output_path(p, str(quantization)).name)
        report = quantize_checkpoint(
            str(p),
            output_path=out_path,
            quantization=str(quantization),
            profile=str(profile),
            int4_group_size=int(int4_group_size),
            device=str(device),
            force=bool(force),
        )
    except Exception as e:
        return f"量子化失敗: {e}"

    # フォーク拡張（v5対応 5/6）: 世代はレポートに含まれる（v5=上流コア / v1〜v4=legacy_v4 経路）
    generation = str(report.get("generation") or "")
    try:
        version_label = model_version.version_info(generation).label
    except ValueError:
        version_label = generation or "unknown"
    route_note = "v5コア（上流経路）" if generation == "v5" else "legacy_v4（v1〜v4旧経路）"

    lines = [
        "✅ 量子化が完了しました。出力は推論タブでそのまま選択できます。",
        f"モデル世代: {version_label} / 量子化経路: {route_note}",
        f"入力: {report['input_path']}",
        f"保存: {report['output_path']}",
        f"量子化方式: {report['quantization']}",
        f"量子化範囲: {report['profile']}",
        f"量子化されたLinearモジュール数: {report['quantized_modules']:,}",
        f"保存テンソルサイズ: {report['tensor_bytes'] / (1024 ** 3):.2f} GiB",
    ]
    if report["tokenizer_dir"]:
        lines.append(f"トークナイザ: 出力先にコピーしました ({report['tokenizer_dir']})")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# UI 構築
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# ダークモード切り替え用 CSS / JS（モジュールトップレベル）
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# GUI一時設定（gui_setting/gui_settings_temp.json）
#   - 次回起動時にユーザー入力値を復元する
#   - 外観テーマ・システムプロンプトファイルパスの指定もここに保存する
#   - 一時ファイルのためgit管理外（.gitignore参照）。削除で初期状態に戻る
# ─────────────────────────────────────────────────────────────────────────────
_SETTINGS_LOCK = threading.Lock()
_GUI_SETTINGS: dict = {}

# 絵文字キャプション実行時に使うシステムプロンプトファイルパス
# （⚙️設定タブで更新され、temp設定ファイルに保存される）
_PROMPT_FILES: dict[str, str] = {}


def _load_gui_settings() -> dict:
    """temp設定ファイルを読み込む。不存在・破損時は空設定で起動する。"""
    global _GUI_SETTINGS
    try:
        with open(GUI_SETTINGS_TEMP, encoding="utf-8") as f:
            data = json.load(f)
        _GUI_SETTINGS = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        _GUI_SETTINGS = {}
    _PROMPT_FILES.clear()
    _PROMPT_FILES["emoji"] = str(_GUI_SETTINGS.get("emoji_prompt_file") or DEFAULT_EMOJI_PROMPT_FILE)
    _PROMPT_FILES["voice"] = str(_GUI_SETTINGS.get("voice_prompt_file") or DEFAULT_VOICE_PROMPT_FILE)
    _PROMPT_FILES["tag"]   = str(_GUI_SETTINGS.get("tag_prompt_file") or DEFAULT_TAG_PROMPT_FILE)
    return _GUI_SETTINGS


def _save_gui_settings() -> None:
    """temp設定ファイルへ原子的に書き出す（途中クラッシュでも壊れない）。"""
    with _SETTINGS_LOCK:
        try:
            GUI_SETTING_DIR.mkdir(parents=True, exist_ok=True)
            tmp = GUI_SETTINGS_TEMP.with_name(GUI_SETTINGS_TEMP.name + ".tmp")
            tmp.write_text(
                json.dumps(_GUI_SETTINGS, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            tmp.replace(GUI_SETTINGS_TEMP)
        except OSError as e:
            print(f"[WARN] GUI一時設定の保存に失敗: {e}", file=sys.stderr)


def _remember_setting(key: str, value) -> None:
    _GUI_SETTINGS[key] = value
    _save_gui_settings()


# ─────────────────────────────────────────────────────────────────────────────
# 入力値の復元（ビルド済みUIコンポーネントへの書き戻しと変更イベント保存）
#   キーは「クラス名|ラベル|同一キーの出現順」。UIコードが変わらば再起動後も一致する。
#   型・選択肢・範囲チェックを通った値のみ復元する（UI変更後のズレによる誤適用防止）。
# ─────────────────────────────────────────────────────────────────────────────
_PERSIST_TYPES = tuple(
    t for t in (
        getattr(gr, n, None)
        for n in ("Textbox", "Number", "Slider", "Checkbox",
                  "CheckboxGroup", "Radio", "Dropdown")
    ) if t is not None
)


def _persist_key(comp, counters: dict) -> str:
    base = f"{type(comp).__name__}|{comp.label or ''}"
    seq = counters.get(base, 0)
    counters[base] = seq + 1
    return f"{base}|{seq}"


def _choice_values(comp) -> list:
    vals = []
    for ch in (getattr(comp, "choices", None) or []):
        vals.append(ch[1] if isinstance(ch, (tuple, list)) else ch)
    return vals


def _value_acceptable(comp, val) -> bool:
    if isinstance(comp, gr.Checkbox):
        return isinstance(val, bool)
    if isinstance(comp, (gr.Number, gr.Slider)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        if isinstance(comp, gr.Slider):
            return comp.minimum <= float(val) <= comp.maximum
        return True
    if isinstance(comp, gr.CheckboxGroup):
        return isinstance(val, list) and all(
            isinstance(v, str) and v in _choice_values(comp) for v in val
        )
    if isinstance(comp, (gr.Radio, gr.Dropdown)):
        if getattr(comp, "multiselect", False):
            return isinstance(val, list) and all(
                isinstance(v, str) and (
                    getattr(comp, "allow_custom_value", False) or v in _choice_values(comp)
                ) for v in val
            )
        if not isinstance(val, str):
            return False
        return bool(getattr(comp, "allow_custom_value", False)) or val in _choice_values(comp)
    if isinstance(comp, gr.Textbox):
        return isinstance(val, str)
    return False


def _iter_persistable(demo: gr.Blocks):
    """値を保存・復元対象にすべき入力コンポーネントを生成順に走査する。
    interactive=False（ログ等の出力専用）は対象外。"""
    counters: dict = {}
    for comp in demo.blocks.values():
        if not isinstance(comp, _PERSIST_TYPES) or comp.interactive is False:
            continue
        yield comp, _persist_key(comp, counters)


def _restore_component_values(demo: gr.Blocks) -> int:
    """launch前に、保存された値をコンポーネントの初期値として書き戻す。"""
    data = _GUI_SETTINGS.get("components")
    if not isinstance(data, dict):
        return 0
    restored = 0
    for comp, key in _iter_persistable(demo):
        if key not in data or data[key] is None:
            continue
        try:
            if not _value_acceptable(comp, data[key]):
                continue
            comp.value = data[key]
            restored += 1
        except Exception:
            continue
    return restored


def _attach_value_persistence(demo: gr.Blocks) -> int:
    """ユーザーが入力値を変えたとき temp設定ファイルへ保存するイベントを張る。
    ※ .change() は Blocks コンテキスト内でしか呼べないため with demo: で包む。"""
    attached = 0
    with demo:
        for comp, key in _iter_persistable(demo):
            def _handler(val, _key=key):
                _GUI_SETTINGS.setdefault("components", {})[_key] = val
                _save_gui_settings()
            try:
                comp.change(_handler, inputs=[comp], outputs=None)
                attached += 1
            except Exception as e:
                print(f"[WARN] 値保存イベントの登録に失敗({type(comp).__name__}): {e}",
                      file=sys.stderr)
    return attached


# ─────────────────────────────────────────────────────────────────────────────
# 環境情報・ライブラリチェック（⚙️設定タブに表示）
# ─────────────────────────────────────────────────────────────────────────────
def _pkg_version(dist_name: str):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(dist_name)
    except PackageNotFoundError:
        return None


def _module_importable(mod_name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


# (import名, pip配布名, このプロジェクトでの役割)
_OPTIONAL_LIBS = [
    ("flash_attn",           "flash-attn",     "FlashAttention-2（任意: 学習・推論の高速化）"),
    ("flash_attn_interface", "flash-attn",     "FlashAttention-3（任意: マスク付きattention使用。Hopper+）"),
    ("torchao",              "torchao",        "量子化チェックポイント対応（int8/int4/float8）"),
    ("faster_whisper",       "faster-whisper", "Whisper文字起こし（Prepare Manifestタブ）"),
    ("librosa",              "librosa",        "音響特徴量抽出（絵文字キャプション）"),
    ("soundfile",            "soundfile",      "音声ファイルI/O"),
    ("pandas",               "pandas",         "CSVテーブル表示・編集"),
    ("openai",               "openai",         "LLM API（絵文字キャプション生成）"),
    ("peft",                 "peft",           "LoRA学習・LoRAマージ"),
    ("datasets",             "datasets",       "データセット読み込み"),
    ("wandb",                "wandb",          "学習ログ記録（任意）"),
    ("dacvae",               "dacvae",         "Codec（v1系モデル）"),
    ("silentcipher",         "silentcipher",   "水印（watermark）"),
]


def _environment_report_md() -> str:
    """python / torch / CUDA等のバージョンとライブラリチェック結果をMarkdownで生成。"""
    import platform
    lines: list[str] = ["### 基本バージョン"]
    lines.append(
        f"- **Irodori-TTS (fork)**: v{model_version.FORK_VERSION}（ベース: {model_version.FORK_BASE_UPSTREAM}） "
        "— 台帳: `docs/version_management.md`"
    )
    lines.append(f"- **Python**: {sys.version.split()[0]}  ({platform.platform()})")
    lines.append(
        f"- **torch**: {_pkg_version('torch') or '❌ 未導入'} | "
        f"**torchaudio**: {_pkg_version('torchaudio') or '❌ 未導入'}"
    )
    for dist in ("gradio", "transformers", "huggingface-hub", "safetensors", "numpy"):
        lines.append(f"- **{dist}**: {_pkg_version(dist) or '❌ 未導入'}")

    lines.append("")
    lines.append("### CUDA / GPU")
    try:
        import torch
        avail = torch.cuda.is_available()
        lines.append(
            f"- CUDA利用可能: **{'はい' if avail else 'いいえ'}** | "
            f"torchビルド時CUDA: {torch.version.cuda or '−（CPUビルド）'} | "
            f"cuDNN: {torch.backends.cudnn.version() or '−'}"
        )
        if avail:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram = props.total_memory / 1024 ** 3
                lines.append(
                    f"- GPU {i}: {props.name}"
                    f"（VRAM {vram:.1f} GB / compute capability {props.major}.{props.minor}）"
                )
    except ImportError:
        lines.append("- torchが未インストールのためCUDAチェックはスキップしました。")

    lines.append("")
    lines.append("### ライブラリチェック（任意導入ライブラリ）")
    lines.append("| ライブラリ | 状態 | 役割 |")
    lines.append("|---|---|---|")
    for mod, dist, purpose in _OPTIONAL_LIBS:
        if _module_importable(mod):
            ver = _pkg_version(dist)
            mark = f"✅ 導入済み {ver}" if ver else "✅ 導入済み"
        else:
            mark = "❌ 未導入"
        lines.append(f"| `{mod}` | {mark} | {purpose} |")

    lines.append("")
    try:
        from irodori_tts.legacy_v4 import attention as _attn
        if getattr(_attn, "_fa3_varlen_func", None) is not None:
            lines.append("- attention: FlashAttention-3モジュール検出済み → GPU対応環境では自動使用")
        else:
            lines.append(
                "- attention: flash_attn 未導入 → SDPA（cuDNN優先）バックエンドで動作します。"
                "学習・推論の高速化には flash-attn / flash_attn_3 の導入を検討してください。"
            )
    except Exception as e:
        lines.append(f"- attention: バックエンド確認に失敗: {e}")

    vad_cache = BASE_DIR / "torch_hub" / "snakers4_silero-vad_master"
    lines.append(
        "- Silero VAD（スライス機能）: "
        + ("✅ キャッシュ済み" if vad_cache.exists() else "未キャッシュ（初回実行時に自動ダウンロード）")
    )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 外観テーマ（ダーク / ライト / システム準拠）
#   Gradio本体のダークモード（bodyの.darkクラス）をJSで切り替える。
#   既定はシステム準拠。選択値はtemp設定に保存し、次回起動時も同じJSで適用する。
# ─────────────────────────────────────────────────────────────────────────────
_THEME_MODE_CHOICES = {"システム準拠": "system", "ダーク": "dark", "ライト": "light"}

_THEME_JS = """
function() {
    window.__irodoriThemeMap = {'システム準拠': 'system', 'ダーク': 'dark', 'ライト': 'light'};
    window.__irodoriApplyTheme = function(mode) {
        var mq = window.matchMedia('(prefers-color-scheme: dark)');
        var dark;
        if (mode === 'dark') dark = true;
        else if (mode === 'light') dark = false;
        else dark = mq.matches;
        document.body.classList.toggle('dark', dark);
    };
    window.__irodoriApplyTheme('__THEME_MODE__');
}
"""


def _theme_mode_key() -> str:
    return _THEME_MODE_CHOICES.get(str(_GUI_SETTINGS.get("theme_mode")), "system")


def _theme_js() -> str:
    return _THEME_JS.replace("__THEME_MODE__", _theme_mode_key())

# ------------------------------------------------------------------------------ v5タグヘルパー
# 上流 gradio_app.py のタグヘルパー移植（v5のインラインタグ用）。
# 挿入先はフォーク既存のテキスト入力欄（elem_id="irodori-text-input"）。

# v5で有効なスコープタグ（上流 gradio_app.py SCOPED_TAGS と同一）
SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")

TEXT_ELEM_ID = "irodori-text-input"

TAG_HELPER_CSS = """
.tag-helper { gap: 4px !important; flex-wrap: wrap; }
.tag-helper button { flex: 0 0 auto !important; min-width: 0 !important; }
.tag-suggestions {
  position: absolute; z-index: 1000; display: none; min-width: 220px; max-width: 480px;
  background: var(--background-fill-primary); color: var(--body-text-color);
  border: 1px solid var(--border-color-primary); border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2); font-size: 14px; overflow: hidden;
}
.tag-suggestion {
  padding: 4px 10px; cursor: pointer; white-space: nowrap;
  display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
}
.tag-tier { font-size: 11px; padding: 0 6px; border-radius: 8px; border: 1px solid; }
.tag-tier-1 { color: #15803d; }
.tag-tier-2 { color: #1d4ed8; }
.tag-tier-3 { color: #6b7280; }
.dark .tag-tier-1 { color: #4ade80; }
.dark .tag-tier-2 { color: #60a5fa; }
.dark .tag-tier-3 { color: #9ca3af; }
.tag-suggestion.active, .tag-suggestion:hover { background: var(--color-accent-soft); }
"""

# Wraps the selection of the text box in a tag pair, or inserts an empty pair at the caret
# (at the end if the box has no caret). The new text is returned to the text component.
_INSERT_TAG_JS = """
(value) => {
  const [open, close] = %s;
  const box = document.querySelector("#%s textarea");
  const text = box ? box.value : (value ?? "");
  const start = box ? box.selectionStart : text.length;
  const end = box ? box.selectionEnd : text.length;
  const selected = text.slice(start, end);
  const caret = start + open.length + selected.length + (selected ? close.length : 0);
  if (box) {
    setTimeout(() => { box.focus(); box.setSelectionRange(caret, caret); }, 50);
  }
  return text.slice(0, start) + open + selected + close + text.slice(end);
}
"""


def insert_tag_js(open_tag: str, close_tag: str) -> str:
    return _INSERT_TAG_JS % (json.dumps([open_tag, close_tag]), TEXT_ELEM_ID)


# The frequent free-form tag descriptions with their frequency tier (1 is the most common).
TAG_LIST_PATH = BASE_DIR / "docs" / "tags.csv"
TAG_TIER_LABELS = {1: "very common", 2: "common", 3: "less common"}

# Offered right after "[" before anything is typed.
TAG_STARTERS = (
    "pause",
    "soft inhalation",
    "breathy sigh",
    "sharp gasp",
    "soft breathy giggle",
    "calm",
    "cheerful",
    "gentle",
    "serious",
    "playful",
    "flustered",
    "breathy",
)


def load_tag_suggestions(path: Path = TAG_LIST_PATH) -> dict[int, list[str]]:
    """The descriptions suggested inside ``[...]``, by frequency tier; none if the list is
    not there (the page then suggests the scoped tags only).（上流 gradio_app.py と同一）"""
    tiers: dict[int, list[str]] = {tier: [] for tier in TAG_TIER_LABELS}
    if not path.is_file():
        return tiers
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tiers[int(row["tier"])].append(row["tag"])
    return tiers


# Suggestions while typing a tag in the text box. "[" (and a comma inside brackets) suggests
# free-form descriptions, "<" the scoped tags. Up/Down select, Enter or Tab accept, Escape
# closes. The listeners sit on the document because Gradio creates the text box later.
_TAG_AUTOCOMPLETE_JS = r"""
(() => {
  // FREE: descriptions by frequency tier; TIER: the tier of each description.
  const FREE = %(free)s, LABELS = %(labels)s, STARTERS = %(starters)s, SCOPED = %(scoped)s;
  const TIER = new Map();
  for (const [tier, tags] of Object.entries(FREE)) for (const t of tags) TIER.set(t, Number(tier));
  const ALL = [...TIER.keys()];
  const SELECTOR = "#%(elem_id)s textarea", LIMIT = 12;
  let menu = null, shown = [], active = 0, context = null, box = null, accepting = false;

  // What is being typed at the caret: {kind, start, query} or null.
  function findContext(text, caret) {
    const before = text.slice(0, caret);
    const open = before.lastIndexOf("[");
    if (open > before.lastIndexOf("]")) {
      const inner = before.slice(open + 1);
      if (!inner.includes("\n")) {
        const piece = inner.slice(inner.lastIndexOf(",") + 1);
        const query = piece.replace(/^\s+/, "");
        return { kind: "free", start: caret - query.length, query: query.toLowerCase() };
      }
    }
    const tag = before.match(/<(\/?)([a-z]*)$/);
    if (tag) {
      return { kind: tag[1] ? "close" : "open", start: caret - tag[0].length, query: tag[2] };
    }
    return null;
  }

  function candidates(ctx) {
    if (ctx.kind !== "free") return SCOPED.filter((name) => name.startsWith(ctx.query));
    if (!ctx.query) return STARTERS;
    // More common descriptions first, then shorter ones.
    const order = (a, b) =>
      TIER.get(a) - TIER.get(b) || a.length - b.length || (a < b ? -1 : 1);
    const starts = ALL.filter((t) => t.startsWith(ctx.query)).sort(order);
    if (starts.length >= LIMIT) return starts.slice(0, LIMIT);
    const inside = ALL.filter((t) => !t.startsWith(ctx.query) && t.includes(" " + ctx.query));
    return starts.concat(inside.sort(order)).slice(0, LIMIT);
  }

  function label(ctx, item) {
    if (ctx.kind === "free") return item;
    return ctx.kind === "close" ? "</" + item + ">" : "<" + item + ">…</" + item + ">";
  }

  function hide() {
    if (menu) menu.style.display = "none";
    shown = []; context = null;
  }

  function render() {
    if (!menu) {
      menu = document.createElement("div");
      menu.className = "tag-suggestions";
      document.body.appendChild(menu);
    }
    menu.replaceChildren(...shown.map((item, index) => {
      const row = document.createElement("div");
      row.textContent = label(context, item);
      row.className = "tag-suggestion" + (index === active ? " active" : "");
      const tier = context.kind === "free" ? TIER.get(item) : undefined;
      if (tier) {
        const mark = document.createElement("span");
        mark.className = "tag-tier tag-tier-" + tier;
        mark.textContent = LABELS[tier];
        row.appendChild(mark);
      }
      // mousedown, not click: the text box must keep the focus.
      row.addEventListener("mousedown", (event) => { event.preventDefault(); accept(index); });
      return row;
    }));
    const rect = box.getBoundingClientRect();
    menu.style.left = rect.left + window.scrollX + "px";
    menu.style.top = rect.bottom + window.scrollY + 2 + "px";
    menu.style.display = "block";
  }

  function update(target) {
    box = target;
    const caret = box.selectionStart;
    const ctx = caret === box.selectionEnd ? findContext(box.value, caret) : null;
    const found = ctx ? candidates(ctx) : [];
    // Nothing to offer once the typed word is the only match.
    if (!found.length || (found.length === 1 && ctx.kind === "free" && found[0] === ctx.query)) {
      hide();
      return;
    }
    context = ctx; shown = found; active = 0;
    render();
  }

  function accept(index) {
    const item = shown[index], ctx = context, text = box.value, caret = box.selectionStart;
    let inserted, position;
    if (ctx.kind === "free") {
      const closed = /^[^\[\n]*\]/.test(text.slice(caret));
      inserted = item + (closed ? "" : "]");
      position = ctx.start + item.length;
    } else if (ctx.kind === "close") {
      inserted = "</" + item + ">";
      position = ctx.start + inserted.length;
    } else {
      inserted = "<" + item + "></" + item + ">";
      position = ctx.start + item.length + 2;
    }
    box.value = text.slice(0, ctx.start) + inserted + text.slice(caret);
    box.setSelectionRange(position, position);
    hide();
    // Gradio reads the value of the box on its input event; the menu stays closed for it.
    accepting = true;
    box.dispatchEvent(new Event("input", { bubbles: true }));
    accepting = false;
  }

  document.addEventListener("input", (event) => {
    if (accepting) return;
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
  document.addEventListener("keydown", (event) => {
    if (!shown.length || event.isComposing || event.target !== box) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const step = event.key === "ArrowDown" ? 1 : shown.length - 1;
      active = (active + step) %% shown.length;
      render();
    } else if (event.key === "Enter" || event.key === "Tab") {
      accept(active);
    } else if (event.key === "Escape") {
      hide();
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }, true);
  document.addEventListener("focusout", (event) => { if (event.target === box) hide(); });
  document.addEventListener("click", (event) => {
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
})();
"""


def _tag_autocomplete_js() -> str:
    """launch の js= に連結するタグ補完JS（上流 tag_autocomplete_head のフォーク版。
    ここではscriptタグなしのグローバルJSとして渡す）。"""
    script = _TAG_AUTOCOMPLETE_JS % {
        "free": json.dumps(load_tag_suggestions(), ensure_ascii=False),
        "labels": json.dumps(TAG_TIER_LABELS),
        "starters": json.dumps(list(TAG_STARTERS)),
        "scoped": json.dumps(list(SCOPED_TAGS)),
        "elem_id": TEXT_ELEM_ID,
    }
    # "</" would end the script element early if a tag ever contained it.
    return script.replace("</script", "<\\/script")


def build_ui() -> gr.Blocks:
    _ensure_default_model()

    initial_checkpoints      = _scan_checkpoints()
    default_checkpoint       = initial_checkpoints[-1] if initial_checkpoints else ""
    default_model_device     = _default_model_device()
    default_codec_device     = _default_model_device()
    device_choices           = list_available_runtime_devices()
    model_precision_choices  = _precision_choices_for_device(default_model_device)
    codec_precision_choices  = _precision_choices_for_device(default_codec_device)
    initial_configs          = _scan_configs()
    default_config           = next((c for c in initial_configs if DEFAULT_CONFIG in c), initial_configs[-1] if initial_configs else "")
    initial_manifests        = _scan_manifests()
    initial_train_ckpts      = _scan_train_checkpoints()

    default_cfg = _load_yaml_config(default_config).get("train", {}) if default_config else {}

    def _v(key, fallback=None):
        return default_cfg.get(key, fallback)

    # v5専用オプションの既定値（v5 TrainConfig のデータクラス既定。フォールバック用）
    v5_defaults = _v5_option_defaults()

    # 外観テーマJS・一時設定の仕組みはモジュールトップレベル (_THEME_JS ほか) で定義

    with gr.Blocks(title="Irodori-TTS GUI") as demo:
        gr.Markdown("# 🎙️ Irodori-TTS GUI")
        # フォーク版の版数表記（台帳: docs/version_management.md。モデル世代の自動判別と併記）
        gr.Markdown(
            f"**Irodori-TTS フォーク版 v{model_version.FORK_VERSION}** ｜ "
            f"ベース: 上流 {model_version.FORK_BASE_UPSTREAM} ｜ "
            "チェックポイントの世代（v1〜v5）は自動判別して対応ランタイムで実行します"
        )

        with gr.Tabs():

            # ═══════════════════════════════════════════════════════════════
            # タブ1: 推論
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🔊 推論"):
                gr.Markdown("## モデル設定")

                with gr.Accordion("⬇️ HuggingFace からモデルをダウンロード", open=not bool(initial_checkpoints)):
                    with gr.Row():
                        hf_repo_id = gr.Textbox(
                            label="HuggingFace repo id", value=DEFAULT_HF_REPO,
                            placeholder="org/model-name", scale=4,
                        )
                        hf_dl_btn = gr.Button("ダウンロード", scale=1)
                    hf_dl_status = gr.Textbox(label="ダウンロード状況", interactive=False, lines=2)

                with gr.Row():
                    infer_checkpoint = gr.Dropdown(
                        label="チェックポイント (.pt / .safetensors)",
                        choices=initial_checkpoints,
                        value=default_checkpoint or None,
                        scale=4, allow_custom_value=False,
                    )
                    infer_refresh_btn = gr.Button("🔄 更新", scale=1)

                with gr.Row():
                    infer_lora_adapter = gr.Dropdown(
                        label="LoRAアダプタ（なし=ベースモデルのみ）",
                        choices=["（なし）"] + _scan_lora_adapters(),
                        value="（なし）",
                        scale=4, allow_custom_value=False,
                    )
                    infer_lora_refresh_btn = gr.Button("🔄", scale=1)
                infer_lora_compat_status = gr.Textbox(
                    label="LoRA互換性チェック",
                    value="",
                    interactive=False,
                    lines=1,
                    visible=False,
                )
                infer_lora_scale = gr.Slider(
                    label="LoRAスケール（0.0=LoRA無効 / 1.0=通常 / >1.0=強調）",
                    minimum=0.0, maximum=2.0, value=1.0, step=0.05, visible=False,
                )
                infer_lora_disabled_modules = gr.Textbox(
                    label="LoRA無効モジュール（カンマ区切り、空=全て有効）",
                    value="",
                    placeholder="例: blocks.0.attention, blocks.1.attention",
                    visible=False,
                    info="指定したモジュールのLoRAをスケール0で無効化します。",
                )

                with gr.Row():
                    model_device = gr.Dropdown(label="モデルデバイス", choices=device_choices, value=default_model_device, scale=1)
                    model_precision = gr.Dropdown(label="モデル精度", choices=model_precision_choices, value=model_precision_choices[0], scale=1)
                    codec_device = gr.Dropdown(label="コーデックデバイス", choices=device_choices, value=default_codec_device, scale=1)
                    codec_precision = gr.Dropdown(label="コーデック精度", choices=codec_precision_choices, value=codec_precision_choices[0], scale=1)
                    enable_watermark = gr.Checkbox(label="ウォーターマーク", value=False, scale=1)

                # codec_repo 選択（モデルロード後に自動更新）
                infer_codec_repo = gr.Dropdown(
                    label="コーデックリポジトリ（モデル読み込み時に自動設定）",
                    choices=PREPARE_CODEC_REPO_CHOICES,
                    value="Aratako/Semantic-DACVAE-Japanese-32dim",
                    info="v2(dim32) / v1(dim128) — モデル読み込み後に自動切替されます。",
                    interactive=True,
                )

                with gr.Row():
                    load_model_btn  = gr.Button("📥 モデル読み込み", variant="secondary")
                    unload_model_btn= gr.Button("🗑️ メモリ解放",    variant="secondary")
                model_status = gr.Textbox(label="モデルステータス", interactive=False, lines=4)

                gr.Markdown("## 音声生成")

                with gr.Accordion("🎤 参照音声（省略するとno-referenceモードで生成）", open=False) as infer_ref_accordion:
                    # スピーカーライブラリ選択時のref_latentパスを保持する隠しフィールド
                    spk_ref_latent_path = gr.Textbox(visible=False, value="")
                    # Speaker Inversion embedding選択時のref_embedパスを保持する隠しフィールド
                    spk_ref_embed_path = gr.Textbox(visible=False, value="")

                    with gr.Tabs():
                        # ── タブ1: 直接アップロード ──────────────────────
                        with gr.Tab("🎙️ 直接アップロード"):
                            # 複数参照音声: 表示順で連結・ドラッグで並び替え可（上流の移植）
                            infer_audio = gr.File(
                                label="参照音声アップロード（複数可・表示順で連結）",
                                type="filepath",
                                file_count="multiple",
                                file_types=["audio"],
                                allow_reordering=True,
                            )
                            # アップロード時はスピーカーライブラリの選択をクリア
                            infer_audio.change(
                                lambda v: ("", ""),
                                inputs=[infer_audio],
                                outputs=[spk_ref_latent_path, spk_ref_embed_path],
                            )

                        # ── タブ2: スピーカーライブラリ ──────────────────
                        with gr.Tab("🎭 スピーカーライブラリ"):
                            with gr.Row():
                                spk_select = gr.Dropdown(
                                    label="キャラクター",
                                    choices=_scan_speakers(),
                                    value="（使用しない）",
                                    scale=4,
                                )
                                spk_lib_refresh = gr.Button("🔄", scale=1)
                            spk_info = gr.Textbox(
                                label="登録情報", interactive=False, lines=2
                            )

                            def _on_spk_select(name):
                                if not name or name == "（使用しない）":
                                    return "", "", ""
                                pt = SPEAKERS_DIR / name / "ref.pt"
                                profile_p = SPEAKERS_DIR / name / "profile.json"
                                pt_str = str(pt) if pt.exists() else ""
                                info = ""
                                if profile_p.exists():
                                    try:
                                        p = json.loads(profile_p.read_text(encoding="utf-8"))
                                        info = (
                                            f"duration: {p.get('duration_sec', '?')}秒  "
                                            f"latent: {p.get('latent_shape', '?')}"
                                        )
                                    except Exception:
                                        pass
                                return pt_str, info, ""

                            spk_select.change(
                                _on_spk_select,
                                inputs=[spk_select],
                                outputs=[spk_ref_latent_path, spk_info, spk_ref_embed_path],
                            )
                            spk_lib_refresh.click(
                                lambda: gr.Dropdown(choices=_scan_speakers()),
                                outputs=[spk_select],
                            )

                        # ── タブ3: スピーカー登録 ─────────────────────────
                        with gr.Tab("➕ スピーカー登録"):
                            gr.Markdown(
                                "参照WAVをDACVAEエンコードして `speakers/{名前}/` に\n"
                                "`ref.wav` / `ref.pt` / `profile.json` の3ファイルを生成します。\n\n"
                                "> **事前条件**: 上部の「📥 モデル読み込み」を完了してから実行してください。"
                            )
                            spk_reg_name = gr.Textbox(
                                label="キャラクター名",
                                placeholder="alice",
                            )
                            spk_reg_wav = gr.Audio(
                                label="参照WAV（5〜30秒推奨、雑音なし）",
                                type="filepath",
                            )
                            spk_reg_btn = gr.Button(
                                "💾 登録", variant="primary"
                            )
                            spk_reg_status = gr.Textbox(
                                label="結果", interactive=False, lines=4
                            )

                            spk_reg_btn.click(
                                _run_create_speaker,
                                inputs=[
                                    spk_reg_name, spk_reg_wav,
                                    infer_checkpoint,
                                    model_device, model_precision,
                                    codec_device, codec_precision,
                                ],
                                outputs=[spk_reg_status],
                            )
                            # 登録完了後にライブラリDropdownを自動更新
                            spk_reg_btn.click(
                                lambda: gr.Dropdown(choices=_scan_speakers()),
                                outputs=[spk_select],
                            )

                        # ── タブ4: Speaker Inversion embedding ─────────────
                        with gr.Tab("🧬 Speaker Inversion"):
                            gr.Markdown(
                                "`--speaker-inversion` 学習で生成された `*.speaker.safetensors` を\n"
                                "話者条件として直接使用します（参照音声のエンコード不要）。\n\n"
                                "> v4系・v5の学習済みモデルで利用できます（ファイル形式は世代共通）。選択時は他の参照音声指定と排他です。"
                            )
                            with gr.Row():
                                si_embed_select = gr.Dropdown(
                                    label="embeddingファイル",
                                    choices=["（使用しない）"] + _scan_speaker_inversion_embeds(),
                                    value="（使用しない）",
                                    scale=4, allow_custom_value=True,
                                )
                                si_embed_refresh = gr.Button("🔄", scale=1)

                            def _on_si_embed_select(path):
                                if not path or path == "（使用しない）":
                                    return "", gr.update()
                                p = Path(str(path).strip())
                                if not p.is_file():
                                    return "", gr.update()
                                # embedding選択時は他の参照指定をクリア
                                return str(p), None

                            si_embed_select.change(
                                _on_si_embed_select,
                                inputs=[si_embed_select],
                                outputs=[spk_ref_embed_path, infer_audio],
                            )
                            si_embed_refresh.click(
                                lambda: gr.Dropdown(
                                    choices=["（使用しない）"] + _scan_speaker_inversion_embeds(),
                                    value="（使用しない）",
                                ),
                                outputs=[si_embed_select],
                            )

                # ── 感情スタイルプリセット ──────────────────────────────
                with gr.Accordion("🎭 感情スタイル", open=False):
                    gr.Markdown(
                        "プリセットボタンを押すと、下の各パラメータが自動設定されます。"
                        "その後スライダーを手動調整することも可能です。"
                    )
                    with gr.Row():
                        preset_normal  = gr.Button("😐 ノーマル",   variant="secondary", scale=1)
                        preset_strong  = gr.Button("😤 力強く",     variant="secondary", scale=1)
                        preset_calm    = gr.Button("😌 おとなしく", variant="secondary", scale=1)
                        preset_bright  = gr.Button("😊 明るく",     variant="secondary", scale=1)
                        preset_whisper = gr.Button("🤫 ひそやかに", variant="secondary", scale=1)

                    gr.Markdown("##### スタイル調整パラメータ")
                    with gr.Row():
                        style_cfg_text = gr.Slider(
                            label="テキスト表現力（低：棒読み ↔ 高：抑揚強調）",
                            minimum=0.0, maximum=10.0, value=3.0, step=0.1, scale=2,
                        )
                        style_cfg_speaker = gr.Slider(
                            label="感情の強さ（低：ニュートラル ↔ 高：スタイル強調）",
                            minimum=0.0, maximum=10.0, value=5.0, step=0.1, scale=2,
                        )
                    with gr.Row():
                        style_kv_scale = gr.Slider(
                            label="話者密着度（1.0=標準、高いほど参照音声の特徴を強く反映）",
                            minimum=1.0, maximum=4.0, value=1.0, step=0.1, scale=2,
                        )
                        style_trunc = gr.Slider(
                            label="表現の振れ幅（低：安定・平坦 ↔ 高：ダイナミック・不安定）",
                            minimum=0.7, maximum=1.0, value=1.0, step=0.01, scale=2,
                        )

                # ── サンプリング設定 ────────────────────────────────────
                with gr.Accordion("🎛️ サンプリング設定", open=True):
                    with gr.Row():
                        num_steps = gr.Slider(
                            label="ステップ数（0=自動: MeanFlow=4 / RF=40。多いほど品質向上・低速）",
                            minimum=0, maximum=120, value=0, step=1,
                        )
                        seed_raw = gr.Textbox(label="シード（空白=ランダム）", value="")

                    # ── タイムスケジュール（上流の t_schedule_mode / sway_coeff 移植）──
                    with gr.Row():
                        t_schedule_mode = gr.Dropdown(
                            label="タイムスケジュール",
                            choices=["linear", "sway"],
                            value="linear",
                            info="sway=低t側（初期）にステップを密配置。発話の安定性が向上しやすい。RFモデルに適用（MeanFlowでは無視）",
                        )
                        sway_coeff = gr.Slider(
                            label="Sway係数（負ほど低t側へ集中）",
                            minimum=-1.0, maximum=1.5, value=-1.0, step=0.1,
                            interactive=False,
                        )

                    def _on_t_schedule_mode_change(mode: str):
                        return gr.Slider(interactive=str(mode).strip().lower() == "sway")

                    t_schedule_mode.change(
                        _on_t_schedule_mode_change,
                        inputs=[t_schedule_mode],
                        outputs=[sway_coeff],
                    )

                # ── CFG設定 ─────────────────────────────────────────────
                with gr.Accordion("⚙️ CFG設定", open=False):
                    gr.Markdown(
                        "**CFG（Classifier-Free Guidance）** はモデルが条件（テキスト・話者）をどれだけ"
                        "強く守るかを制御します。値が大きいほど条件に忠実になりますが、高すぎると"
                        "不自然になる場合があります。"
                    )
                    with gr.Row():
                        cfg_guidance_mode = gr.Dropdown(
                            label="ガイダンスモード",
                            choices=["independent", "joint", "alternating"],
                            value="independent",
                            info="independent=高品質・低速（推奨） / joint=バランス / alternating=高速",
                        )
                        cfg_scale_text = gr.Slider(
                            label="テキストCFG強度",
                            minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                            info="テキスト内容への忠実度。感情スタイルと連動します。",
                        )
                        cfg_scale_speaker = gr.Slider(
                            label="話者CFG強度",
                            minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                            info="参照音声の声質への忠実度。感情スタイルと連動します。",
                        )
                # ── 詳細設定 ────────────────────────────────────────────
                with gr.Accordion("🔬 詳細設定（上級者向け）", open=False):
                    gr.Markdown(
                        "通常は変更不要です。動作確認・実験用途向けの項目です。"
                    )
                    cfg_scale_raw = gr.Textbox(
                        label="CFGスケール一括上書き（テキスト・話者を同値に設定。空=無効）",
                        value="",
                    )
                    with gr.Row():
                        cfg_min_t = gr.Number(
                            label="CFG適用開始タイムステップ",
                            value=0.5,
                            info="拡散過程のどの時点からCFGを適用するか（0.0〜1.0）",
                        )
                        cfg_max_t = gr.Number(
                            label="CFG適用終了タイムステップ",
                            value=1.0,
                            info="拡散過程のどの時点までCFGを適用するか（0.0〜1.0）",
                        )
                        context_kv_cache = gr.Checkbox(
                            label="コンテキストKVキャッシュ（推論高速化）",
                            value=True,
                            info="テキスト・話者のKV射影を事前計算してステップ間で再利用します",
                        )
                    with gr.Row():
                        rescale_k_raw = gr.Textbox(
                            label="スコア再スケールk（空=無効）",
                            value="",
                            info="Xu et al. 2025 の時間的スコアリスケール係数k",
                        )
                        rescale_sigma_raw = gr.Textbox(
                            label="スコア再スケールsigma（空=無効）",
                            value="",
                            info="rescale_k と合わせて設定します",
                        )
                    with gr.Row():
                        speaker_kv_min_t_raw = gr.Textbox(
                            label="話者KVスケール適用閾値（デフォルト0.9）",
                            value="0.9",
                            info="この値以上のタイムステップでのみ話者KV強調を適用します",
                        )
                        speaker_kv_max_layers_raw = gr.Textbox(
                            label="話者KVスケール適用レイヤー数上限（空=全レイヤー）",
                            value="",
                            info="拡散ブロックの先頭N層にのみ話者KV強調を適用します",
                        )

                    # 感情スタイルパネルと詳細設定の内部変数をつなぐ隠しフィールド
                    # truncation_factor と speaker_kv_scale はスタイルパネルから制御するため
                    # 詳細設定には表示しない（テキストボックスは後処理用に内部保持）
                    truncation_factor_raw = gr.Textbox(visible=False, value="")
                    speaker_kv_scale_raw  = gr.Textbox(visible=False, value="")

                # ── 改行分割生成オプション ───────────────────────────────
                with gr.Accordion("📝 改行分割生成オプション", open=False):
                    gr.Markdown(
                        "プロンプトの改行ごとに生成を区切り、連続生成・連結するオプションです。\n"
                        "- **デフォルト**: テキスト全体を1回で生成します（従来の動作）\n"
                        "- **改行ごとに連続生成で終了**: 改行ごとに個別ファイルをギャラリーに出力します\n"
                        "- **改行ごとに連続生成後に連結**: 改行ごとに生成後、無音区間を挟んで1ファイルに連結します\n\n"
                        "> 改行分割モード選択時は「生成候補数」が自動的に1に固定されます。"
                    )
                    multiline_mode = gr.Dropdown(
                        label="改行分割生成モード",
                        choices=[
                            "デフォルト",
                            "改行ごとに連続生成で終了",
                            "改行ごとに連続生成後に連結",
                        ],
                        value="デフォルト",
                        info="デフォルト=通常生成 / 連続生成=行ごとに個別出力 / 連結=無音区間を挟んで1ファイルに結合",
                    )
                    silence_sec = gr.Slider(
                        label="無音区間（秒）",
                        minimum=0.1, maximum=3.0, value=0.1, step=0.1,
                        interactive=False,
                        info="連結モード時に行間に挿入する無音の長さ（連結モード以外では無効）",
                    )

                    def _on_multiline_mode_change(mode: str):
                        is_concat = mode == "改行ごとに連続生成後に連結"
                        return gr.Slider(interactive=is_concat)

                    multiline_mode.change(
                        _on_multiline_mode_change,
                        inputs=[multiline_mode],
                        outputs=[silence_sec],
                    )

                # ── 候補数設定 ──────────────────────────────────────────
                num_candidates = gr.Slider(
                    label="生成候補数 (Num Candidates)",
                    minimum=1, maximum=8, value=1, step=1,
                    info="1回の生成で作成する候補音声の数。シード指定時は seed, seed+1, seed+2... が使われます。改行分割モード時は1固定。",
                )

                # ── テキスト入力（生成ボタン直上） ─────────────────────
                infer_text = gr.Textbox(
                    label="テキスト（合成したい文章）", lines=4, elem_id="irodori-text-input"
                )
                # 絵文字スタイル制御（v4.1）: 入力欄のカーソル位置に絵文字注釈を
                # 挿入するパレット。上流 gradio_app.py のピンポイント移植。
                build_emoji_palette(infer_text, open=False)
                with gr.Accordion("🎨 Caption (Voice Design)", open=False, visible=False) as caption_vd_accordion:
                    caption_input_vd = gr.Textbox(
                        label="Caption (Voice Design)",
                        value="",
                        lines=2,
                        placeholder="e.g. calm, bright, energetic, whispering",
                        info="キャプション条件を持つモデル（v4系/VoiceDesign）読み込み時のみ表示されます。v4系ではスタイル制御の任意指定（未入力=条件なし）。",
                    )
                    with gr.Row():
                        cfg_scale_caption = gr.Slider(
                            label="Caption CFG Scale",
                            minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                        )
                        max_caption_len_raw = gr.Textbox(
                            label="Max Caption Len (optional)",
                            value="",
                        )

                # ── v5専用項目（v5チェックポイント選択時のみ表示。フォーク拡張）──
                # 上流v5の voice/style 分割caption・continuation・60秒上限と、
                # インラインタグ補助。ckpt設定の版数で表示を切り替える。
                with gr.Accordion(
                    "🗣️ v5キャプション / continuation / インラインタグ",
                    open=True, visible=False,
                ) as v5_accordion:
                    gr.Markdown(
                        "**v5-Small** チェックポイント読み込み時に表示されます。テキスト欄では "
                        "`<whisper>…</whisper>` 形式のスコップタグと `[…]` 形式の説明タグが "
                        "入力補完・ボタンで挿入できます。continuation は続け元テキストと続け元音声の "
                        "両方を指定してください（voice_caption は参照音声・スピーカー埋め込みと排他）。"
                    )
                    v5_voice_caption = gr.Textbox(
                        label="話者キャプション (voice_caption)",
                        lines=2, value="",
                        placeholder="e.g. young female voice, bright and gentle",
                        info="参照音声・スピーカー指定と同時に使うことはできません。",
                    )
                    v5_style_caption = gr.Textbox(
                        label="スタイルキャプション (style_caption、任意)",
                        lines=2, value="",
                        placeholder="e.g. cheerful, speaking quickly, strong emphasis",
                    )
                    with gr.Row():
                        v5_original_text = gr.Textbox(
                            label="continuation元テキスト（続け元音声で読まれた文章）",
                            lines=2, value="", scale=3,
                            info="ここに入力した文章の続きとして「テキスト」を読み上げます。",
                        )
                        v5_continuation_wav = gr.Audio(
                            label="continuation元音声",
                            type="filepath",
                            scale=2,
                        )
                    with gr.Row():
                        v5_max_seconds_raw = gr.Textbox(
                            label="最大生成長（秒、空=モデル上限）",
                            value="", scale=2,
                            info="v5-Smallの上限は60秒です。",
                        )
                        v5_split_rare_tokens = gr.Checkbox(
                            label="稀な長トークンの分割読み上げ (split_rare_tokens)",
                            value=False, scale=1,
                            info="v4.1で調整された規則で、v5では未評価です。",
                        )
                    with gr.Row():
                        v5_cfg_scale_voice = gr.Slider(
                            label="voice caption CFG強度",
                            minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                        )
                        v5_cfg_scale_style = gr.Slider(
                            label="style caption CFG強度",
                            minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                        )
                        v5_cfg_scale_tag = gr.Slider(
                            label="インラインタグ CFG強度",
                            minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                        )
                    # インラインタグ挿入ボタン（選択範囲をタグで囲む。JSは上流移植）
                    gr.Markdown("##### インラインタグ挿入")
                    with gr.Row(elem_classes=["tag-helper"]):
                        _v5_tag_buttons: list[tuple[str, gr.Button]] = [
                            (name, gr.Button(f"<{name}>", size="sm")) for name in SCOPED_TAGS
                        ]
                        _v5_tag_bracket_btn = gr.Button("[", size="sm")

                def _wire_tag_button(btn: gr.Button, open_tag: str, close_tag: str) -> None:
                    btn.click(
                        None,
                        inputs=[infer_text], outputs=[infer_text],
                        js=insert_tag_js(open_tag, close_tag),
                    )

                for _tag_name, _tag_btn in _v5_tag_buttons:
                    _wire_tag_button(_tag_btn, f"<{_tag_name}>", f"</{_tag_name}>")
                _wire_tag_button(_v5_tag_bracket_btn, "[", "]")

                generate_btn = gr.Button("🎵 生成", variant="primary", size="lg")

                # ── 候補リスト（最大8候補）──────────────────────────
                _MAX_CANDIDATES = 8
                gr.Markdown("### 生成結果")
                gr.Markdown(
                    "各候補の再生ボタンで試聴できます。"
                    "ファイルは `gradio_outputs/` フォルダに保存されています。"
                )

                # 候補ごとに (ラベルTextbox + Audioプレイヤー) を最大8セット用意し
                # 生成数に応じて visible を切り替える
                _cand_labels = []
                _cand_audios = []
                for _ci in range(_MAX_CANDIDATES):
                    with gr.Row(visible=False) as _row:
                        pass
                    _lbl = gr.Textbox(
                        value="",
                        label=f"候補 {_ci + 1}",
                        interactive=False,
                        visible=False,
                        max_lines=1,
                        show_label=True,
                        scale=1,
                    )
                    _aud = gr.Audio(
                        value=None,
                        label=f"候補 {_ci + 1} の音声",
                        type="filepath",
                        interactive=False,
                        visible=False,
                        scale=3,
                    )
                    _cand_labels.append(_lbl)
                    _cand_audios.append(_aud)

                out_log    = gr.Textbox(label="実行ログ", lines=6)
                out_timing = gr.Textbox(label="タイミング情報", lines=6)

                # _run_generation の戻り値 (gallery_items, detail, timing) を
                # 候補ラベル×8 + 候補Audio×8 + log + timing に展開するラッパー
                def _run_generation_ui(*args):
                    gallery_items, detail_text, timing_text = _run_generation(*args)
                    label_updates = []
                    audio_updates = []
                    for i in range(_MAX_CANDIDATES):
                        if i < len(gallery_items):
                            path, caption = gallery_items[i]
                            label_updates.append(gr.update(value=caption, visible=True))
                            audio_updates.append(gr.update(value=path, visible=True))
                        else:
                            label_updates.append(gr.update(value="", visible=False))
                            audio_updates.append(gr.update(value=None, visible=False))
                    return label_updates + audio_updates + [detail_text, timing_text]

                # ── プリセット定義 ──────────────────────────────────────
                # (cfg_text, cfg_speaker, kv_scale, trunc)
                _PRESETS = {
                    "normal":  (3.0, 5.0, 1.0, 1.0),
                    "strong":  (5.0, 7.0, 1.8, 1.0),
                    "calm":    (2.0, 3.0, 1.0, 0.80),
                    "bright":  (4.5, 6.0, 1.5, 0.95),
                    "whisper": (2.0, 2.0, 1.0, 0.75),
                }

                def _apply_preset(name):
                    ct, cs, kv, tr = _PRESETS[name]
                    # kv_scale: 1.0のときは空文字（無効）、それ以外は文字列で返す
                    kv_str = "" if kv == 1.0 else str(kv)
                    # trunc: 1.0のときは空文字（無効）、それ以外は文字列で返す
                    tr_str = "" if tr == 1.0 else str(tr)
                    return ct, cs, ct, cs, kv, tr, kv_str, tr_str

                # プリセットが更新するコンポーネントのリスト
                _preset_outputs = [
                    style_cfg_text, style_cfg_speaker,
                    cfg_scale_text, cfg_scale_speaker,
                    style_kv_scale, style_trunc,
                    speaker_kv_scale_raw, truncation_factor_raw,
                ]

                preset_normal.click(
                    lambda: _apply_preset("normal"), outputs=_preset_outputs,
                )
                preset_strong.click(
                    lambda: _apply_preset("strong"), outputs=_preset_outputs,
                )
                preset_calm.click(
                    lambda: _apply_preset("calm"), outputs=_preset_outputs,
                )
                preset_bright.click(
                    lambda: _apply_preset("bright"), outputs=_preset_outputs,
                )
                preset_whisper.click(
                    lambda: _apply_preset("whisper"), outputs=_preset_outputs,
                )

                # スタイルスライダー変更 → CFGスライダーと内部テキストへ反映
                def _sync_style_to_cfg(ct, cs, kv, tr):
                    kv_str = "" if kv <= 1.0 else str(round(kv, 2))
                    tr_str = "" if tr >= 1.0 else str(round(tr, 2))
                    return ct, cs, kv_str, tr_str

                style_cfg_text.change(
                    lambda v, cs, kv, tr: _sync_style_to_cfg(v, cs, kv, tr),
                    inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
                    outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
                )
                style_cfg_speaker.change(
                    lambda ct, v, kv, tr: _sync_style_to_cfg(ct, v, kv, tr),
                    inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
                    outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
                )
                style_kv_scale.change(
                    lambda ct, cs, v, tr: _sync_style_to_cfg(ct, cs, v, tr),
                    inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
                    outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
                )
                style_trunc.change(
                    lambda ct, cs, kv, v: _sync_style_to_cfg(ct, cs, kv, v),
                    inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
                    outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
                )

                # CFGスライダー変更 → スタイルスライダーへ反映（逆同期）
                cfg_scale_text.change(
                    lambda v: v, inputs=[cfg_scale_text], outputs=[style_cfg_text],
                )
                cfg_scale_speaker.change(
                    lambda v: v, inputs=[cfg_scale_speaker], outputs=[style_cfg_speaker],
                )

                hf_dl_btn.click(_download_from_hf, inputs=[hf_repo_id], outputs=[infer_checkpoint, hf_dl_status])
                infer_refresh_btn.click(
                    lambda: gr.Dropdown(choices=_scan_checkpoints(), value=(_scan_checkpoints() or [None])[-1]),
                    outputs=[infer_checkpoint],
                )
                infer_lora_refresh_btn.click(
                    lambda: gr.Dropdown(choices=["（なし）"] + _scan_lora_adapters()),
                    outputs=[infer_lora_adapter],
                )

                def _on_lora_adapter_change(v):
                    is_active = str(v).strip() not in ("", "（なし）")
                    compat_msg = _validate_lora_compat_ui(v) if is_active else ""
                    return (
                        gr.Slider(visible=is_active),
                        gr.Textbox(visible=is_active),
                        gr.Textbox(value=compat_msg, visible=is_active),
                    )

                infer_lora_adapter.change(
                    _on_lora_adapter_change,
                    inputs=[infer_lora_adapter],
                    outputs=[infer_lora_scale, infer_lora_disabled_modules, infer_lora_compat_status],
                )

                model_device.change(_on_model_device_change, inputs=[model_device], outputs=[model_precision])
                codec_device.change(_on_codec_device_change, inputs=[codec_device], outputs=[codec_precision])

                def _load_model_ui(checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark, lora_adapter, cur_lora_adapter, split_rare_tokens):
                    """モデルロード後にステータス・codec_repo・LoRA互換チェック・v5専用欄の表示を更新。"""
                    status_text, auto_codec, caption_enabled, pure_voice_design, is_v5 = _load_model(
                        checkpoint, model_device, model_precision,
                        codec_device, codec_precision, enable_watermark, lora_adapter,
                        split_rare_tokens,
                    )
                    # LoRAアダプタが選択中なら再チェック
                    compat_msg = _validate_lora_compat_ui(cur_lora_adapter) if (
                        str(cur_lora_adapter).strip() not in ("", "（なし）")
                    ) else ""
                    return (
                        status_text,
                        gr.Dropdown(value=auto_codec),
                        gr.Textbox(value=compat_msg),
                        gr.update(visible=caption_enabled, open=caption_enabled),
                        gr.update(visible=not pure_voice_design, open=False),
                        gr.update(visible=is_v5, open=is_v5),
                    )

                load_model_btn.click(
                    _load_model_ui,
                    inputs=[infer_checkpoint, model_device, model_precision,
                            codec_device, codec_precision, enable_watermark,
                            infer_lora_adapter, infer_lora_adapter,
                            v5_split_rare_tokens],
                    outputs=[model_status, infer_codec_repo, infer_lora_compat_status, caption_vd_accordion, infer_ref_accordion, v5_accordion],
                )

                def _on_infer_checkpoint_version_change(checkpoint):
                    """モデルをロードせず、ckpt設定から版数を判定してv5専用欄の表示を切り替える。"""
                    if not checkpoint or not str(checkpoint).strip():
                        return gr.update(visible=False, open=False)
                    is_v5 = (
                        _peek_model_version_from_checkpoint(
                            _resolve_checkpoint_path_infer(str(checkpoint).strip())
                        ) == "v5"
                    )
                    return gr.update(visible=is_v5, open=is_v5)

                infer_checkpoint.change(
                    _on_infer_checkpoint_version_change,
                    inputs=[infer_checkpoint],
                    outputs=[v5_accordion],
                )
                unload_model_btn.click(_clear_runtime_cache_ui, outputs=[model_status, caption_vd_accordion, infer_ref_accordion])
                _ui_outputs = _cand_labels + _cand_audios + [out_log, out_timing]
                generate_btn.click(_run_generation_ui,
                    inputs=[
                        infer_checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark,
                        infer_lora_adapter, infer_lora_scale, infer_lora_disabled_modules,
                        infer_text, caption_input_vd, infer_audio, spk_ref_latent_path, spk_ref_embed_path,
                        num_steps, seed_raw, t_schedule_mode, sway_coeff, cfg_guidance_mode,
                        cfg_scale_text, cfg_scale_speaker, cfg_scale_caption, cfg_scale_raw, cfg_min_t, cfg_max_t,
                        context_kv_cache, max_caption_len_raw, truncation_factor_raw, rescale_k_raw, rescale_sigma_raw,
                        speaker_kv_scale_raw, speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
                        num_candidates,
                        multiline_mode,
                        silence_sec,
                        v5_voice_caption, v5_style_caption,
                        v5_original_text, v5_continuation_wav,
                        v5_max_seconds_raw, v5_split_rare_tokens,
                        v5_cfg_scale_voice, v5_cfg_scale_style, v5_cfg_scale_tag,
                    ],
                    outputs=_ui_outputs,
                )

            # ═══════════════════════════════════════════════════════════════
            # タブ2: Dataset作成
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🎙️ Dataset作成"):
                gr.Markdown(
                    "## データセット作成\n"
                    "長尺音声の**無音区間スライス**と**Whisperキャプション**を行い、"
                    "学習用 manifest（CSV / JSONL）を生成します。\n\n"
                    "**対象モデルバージョン（v1〜v5）を選択すると、出力manifestの列構成が各バージョン仕様に自動追従します。**"
                    "v4/v4.1では話者ID列とcaption列を同時に出力でき、話者+captionの同時学習にそのまま使えます。\n"
                    "v5/v5.1ではvoice_captions / style_captions列（各2〜4候補・日英）をLLMが音声特徴から生成し、"
                    "text列へは根拠のあるインラインタグ（`[sigh]`、`<whisper>…</whisper>`）を挿入します。\n\n"
                    "> 必要ライブラリ: `pip install librosa soundfile faster-whisper`"
                )

                ds_mode = gr.Radio(
                    label="実行モード",
                    choices=["スライスのみ", "キャプションのみ", "パイプライン（スライス→キャプション）"],
                    value="パイプライン（スライス→キャプション）",
                )

                with gr.Accordion("✂️ スライス設定", open=True) as slice_accordion:
                    gr.Markdown("*Silero VAD（ニューラルネット音声活動検出）で発話区間を検出してスライスします。連続発話・キャラクター音声に対応。*")
                    with gr.Row():
                        ds_input = gr.Textbox(
                            label="入力パス（ファイルまたはフォルダ）",
                            value=str(BASE_DIR / "input"),
                            placeholder="/path/to/audio_or_folder",
                            scale=3,
                        )
                        ds_recursive_slice = gr.Checkbox(label="サブフォルダも検索", value=False, scale=1)
                    ds_slice_output = gr.Textbox(
                        label="スライス済み音声の保存先フォルダ",
                        value=str(DEFAULT_DATASET_DIR),
                        placeholder=str(DEFAULT_DATASET_DIR),
                    )
                    with gr.Row():
                        ds_min_sec      = gr.Number(label="最小セグメント長（秒）", value=2.0,
                                                    info="これより短いセグメントは破棄")
                        ds_max_sec      = gr.Number(label="最大セグメント長（秒）", value=30.0,
                                                    info="超えた場合は最近傍の無音点で分割")
                        ds_top_db       = gr.Slider(label="VAD 発話判定閾値（threshold）",
                                                    minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                                                    info="大きいほど厳しく検出（0.5推奨）")
                    with gr.Row():
                        ds_frame_length = gr.Number(label="無音最短継続時間（ms）", value=300, precision=0,
                                                    info="この時間以上の無音でないと区切らない")
                        ds_hop_length   = gr.Number(label="発話前後パディング（ms）", value=30, precision=0,
                                                    info="発話区間の前後に追加する余白")
                    with gr.Row():
                        ds_target_sr_enabled = gr.Checkbox(label="リサンプルを有効化", value=False)
                        ds_target_sr         = gr.Number(label="リサンプル先サンプリングレート（Hz）", value=44100, precision=0)

                with gr.Accordion("🗣️ キャプション設定", open=True) as caption_accordion:
                    gr.Markdown("*faster-whisper で音声を文字起こしします。精度重視設定（large-v3 + beam=5）がデフォルトです。*")
                    ds_caption_input = gr.Textbox(
                        label="キャプション対象フォルダ（キャプションのみモード時に使用）",
                        value=str(DEFAULT_DATASET_DIR),
                        placeholder=str(DEFAULT_DATASET_DIR),
                        info="パイプラインモード時はスライス出力先が自動的に使われます。",
                    )
                    with gr.Row():
                        ds_whisper_model = gr.Dropdown(
                            label="Whisperモデル",
                            choices=["large-v3", "large-v2", "large", "medium", "small", "base", "tiny"],
                            value="medium",
                            info="精度: large-v3 > large-v2 > medium > small（VRAMも同順で多く必要）",
                        )
                        ds_language = gr.Dropdown(
                            label="言語",
                            choices=["ja", "en", "zh", "ko", "自動検出"],
                            value="ja",
                        )
                        ds_device = gr.Dropdown(
                            label="使用デバイス",
                            choices=["自動", "cuda", "cpu"],
                            value="自動",
                        )
                    with gr.Row():
                        ds_memory_status = gr.Textbox(
                            label="メモリ状態（ガードレール監視）",
                            value=_memory_status_text(),
                            interactive=False,
                            scale=3,
                        )
                        ds_memory_refresh = gr.Button("🔄 再計測", scale=1)
                    with gr.Row():
                        ds_model_version = gr.Dropdown(
                            label="対象モデルバージョン（manifest列仕様）",
                            choices=_DS_VERSION_CHOICES,
                            value="v4",
                            info="出力manifestの列構成がバージョン仕様に合わせて自動設定されます（Prepare Manifestタブのモードと対応）",
                            scale=3,
                        )
                        ds_recursive_caption = gr.Checkbox(label="サブフォルダも検索", value=False, scale=1)
                    ds_version_info = gr.Textbox(
                        label="選択中の列仕様",
                        value=_ds_version_info_text("v4"),
                        interactive=False,
                    )
                    with gr.Row() as ds_speaker_row:
                        ds_speaker_id = gr.Textbox(
                            label="話者ID（speaker列へ付与・v3/v4用）",
                            value="",
                            placeholder="例: SPEAKER_A",
                            scale=2,
                        )
                    with gr.Row() as ds_caption_row:
                        ds_caption_spec = gr.Dropdown(
                            label="caption列の仕様（v3-VoiceDesign / v4で使用）",
                            choices=_DS_CAPTION_SPEC_CHOICES,
                            # 既定は音声分析生成（v4推奨）。transcript/fixed を選ぶとcaption列に
                            # 読み上げテキスト・固定テキストが入り、音声分析キャプションは実行されない。
                            value="acoustic",
                            info="acoustic=後段の絵文字キャプション工程（音声分析）で生成 / fixed=下の固定テキストを使用 / transcript=文字起こしテキストをそのまま使用",
                            scale=2,
                        )
                    ds_caption_text = gr.Textbox(
                        label="固定captionテキスト（全ファイルへ同一のcaptionを付与）",
                        value="",
                        placeholder="例: 明るくやや高めの女性声。ゆっくりした語り口で、語間に間がある。",
                        visible=False,
                    )
                    ds_model_cache_dir = gr.Textbox(
                        label="Whisperモデルキャッシュフォルダ",
                        value=str(CHECKPOINTS_DIR / "whisper"),
                        info="モデルが存在しない場合は自動ダウンロードされます。空欄にするとHFデフォルト (~/.cache/huggingface/hub) に保存されます。",
                    )

                with gr.Accordion("🎭 絵文字キャプション設定（オプション）", open=False) as ec_accordion:
                    gr.Markdown(
                        "Whisperキャプション完了後に音響特徴量とLLMを使って自動処理します。\n\n"
                        "- **text列 （全モード）**: 絵文字キャプション（`EMOJI_ANNOTATIONS` ルール）\n"
                        "- **caption列 （音声分析caption生成が有効な場合のみ）**: 音声分析キャプション（`VOICE_ANALYSIS_CAPTION_RULES`・音響パラメーターのみ・読み上げ内容含まず）\n"
                        "  caption列の仕様で「音声分析で自動生成」を選ぶと自動的に有効化されます。他の仕様ではcaption列の既存値は維持されます。\n\n"
                        "> 必要ライブラリ: `pip install librosa openai`  \n"
                        "> Manifest出力設定が **CSV形式** の場合のみ動作します。"
                    )
                    with gr.Row():
                        ec_enabled = gr.Checkbox(
                            label="🎭 絵文字キャプションを有効にする",
                            value=False,
                            scale=1,
                            info="チェックを入れるとWhisperキャプション完了後に続けて実行します。",
                        )
                        ec_api = gr.Dropdown(
                            label="APIプロバイダー",
                            choices=[
                                "LM Studio（ローカル）",
                                "Groq",
                                "OpenAI（ChatGPT）",
                                "Together AI",
                            ],
                            value="LM Studio（ローカル）",
                            scale=2,
                            interactive=False,
                            info="LM StudioはAPIキー不要。起動してモデルをロードしておいてください。",
                        )

                    ec_api_key = gr.Textbox(
                        label="APIキー（Groq / OpenAI / Together AI）",
                        value="",
                        placeholder="sk-... または gsk_...",
                        type="password",
                        visible=False,
                        info="LM Studio以外を選択した場合に必要です。",
                    )

                    def _ec_on_enabled(checked):
                        return gr.update(interactive=checked)

                    def _ec_on_api_change(api_label):
                        need_key = api_label not in ("LM Studio（ローカル）",)
                        return gr.update(visible=need_key)

                    ec_enabled.change(_ec_on_enabled, inputs=[ec_enabled], outputs=[ec_api])
                    ec_api.change(_ec_on_api_change, inputs=[ec_api], outputs=[ec_api_key])

                # v5用: 絵文字captionは使わないため、タグcaption（voice/style列）専用の設定枠を出す。
                # 表示・非表示は対象モデルバージョンの連動（_on_ds_version_spec_change）で切り替える。
                with gr.Accordion("🎼 タグキャプション設定（v5音声スタイルcaption）", open=False, visible=False) as tc_accordion:
                    gr.Markdown(
                        "対象モデルバージョン=v5 のときのみ使用します。Whisperキャプション完了後、"
                        "文字起こしテキストと音響特徴量からLLMで\n"
                        "- **voice_captions / style_captions列**: 声質・話し方のcaptionを各2〜4候補（日本語・英語を含む）で生成\n"
                        "- **text列**: 音声特徴に裏付けがある場合だけインラインタグ（`[sigh]`、`<whisper>…</whisper>`）を挿入\n\n"
                        "システムプロンプトは `gui_setting/system_prompt_tag.txt`（⚙️設定タブで差し替え可）。\n\n"
                        "> 必要ライブラリ: `pip install librosa openai`  \n"
                        "> Manifest出力設定が **CSV形式** の場合のみ動作します。"
                    )
                    with gr.Row():
                        tc_enabled = gr.Checkbox(
                            label="🎼 v5音声スタイルcaptionを生成する",
                            value=False,
                            scale=1,
                            info="v5選択時に自動で有効になります。外すとcaption列は既存値のままです。",
                        )
                        tc_api = gr.Dropdown(
                            label="APIプロバイダー",
                            choices=[
                                "LM Studio（ローカル）",
                                "Groq",
                                "OpenAI（ChatGPT）",
                                "Together AI",
                            ],
                            value="LM Studio（ローカル）",
                            scale=2,
                            interactive=False,
                            info="LM StudioはAPIキー不要。起動してモデルをロードしておいてください。",
                        )

                    tc_api_key = gr.Textbox(
                        label="APIキー（Groq / OpenAI / Together AI）",
                        value="",
                        placeholder="sk-... または gsk_...",
                        type="password",
                        visible=False,
                        info="LM Studio以外を選択した場合に必要です。",
                    )

                    def _tc_on_enabled(checked):
                        return gr.update(interactive=checked)

                    def _tc_on_api_change(api_label):
                        need_key = api_label not in ("LM Studio（ローカル）",)
                        return gr.update(visible=need_key)

                    tc_enabled.change(_tc_on_enabled, inputs=[tc_enabled], outputs=[tc_api])
                    tc_api.change(_tc_on_api_change, inputs=[tc_api], outputs=[tc_api_key])

                with gr.Accordion("📄 Manifest出力設定", open=True):
                    with gr.Row():
                        ds_manifest_output_dir = gr.Textbox(
                            label="manifest保存先フォルダ",
                            value=str(DEFAULT_DATASET_DIR),
                            placeholder=str(DEFAULT_DATASET_DIR),
                            scale=3,
                        )
                        ds_manifest_filename = gr.Textbox(
                            label="ファイル名（拡張子なし）",
                            value="metadata",
                            scale=2,
                        )
                        ds_output_format = gr.Dropdown(
                            label="出力フォーマット",
                            choices=["CSV", "JSONL"],
                            value="CSV",
                            scale=1,
                        )
                    ds_overwrite = gr.Checkbox(
                        label="既存manifestを上書き許可",
                        value=False,
                        info="ガードレール: オフのあいだ出力ファイルが既に存在する場合は実行を拒否します（意図しない上書き事故の防止）",
                    )
                    gr.Markdown(
                        "📌 **出力列（対象モデルバージョンに追従）**\n"
                        "- **v1/v2**: `file_name,text`\n"
                        "- **v3**: `file_name,text,speaker`\n"
                        "- **v3-VoiceDesign**: `file_name,text,caption`\n"
                        "- **v4/v4.1**: `file_name,text,speaker,caption`（話者+captionの同時学習用）\n"
                        "- **v5/v5.1**: `file_name,text,speaker,voice_captions,style_captions`（caption列は複数候補のJSON配列。Prepare Manifestタブのモード=`model_v5`で学習用マニフェストに）\n"
                        "- **JSONL**: `{\"text\":\"...\",\"audio_path\":\"...\"}` + バージョンに応じた `speaker`/`caption` キー — `prepare_manifest.py` への入力前段として使用可能"
                    )

                gr.Markdown("### 📋 実行コマンドプレビュー")
                ds_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

                with gr.Row():
                    ds_start_btn = gr.Button("▶️ 実行", variant="primary", size="lg")
                    ds_stop_btn  = gr.Button("⏹️ 停止", variant="stop")
                ds_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

                gr.Markdown("### 📋 実行ログ")
                with gr.Row():
                    ds_log_interval = gr.Slider(
                        label="自動更新間隔（秒）", minimum=2, maximum=30, value=3, step=1, scale=3,
                    )
                    ds_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)
                ds_log_text = gr.Textbox(
                    label="ログ出力", interactive=False, lines=20, max_lines=20,
                    elem_id="ds_log_text",
                )
                gr.HTML("""
<script>
(function() {
    function attachDsLogScroll() {
        var el = document.getElementById('ds_log_text');
        if (!el) { setTimeout(attachDsLogScroll, 500); return; }
        var ta = el.querySelector('textarea');
        if (!ta) { setTimeout(attachDsLogScroll, 500); return; }
        var lastVal = ta.value;
        setInterval(function() {
            if (ta.value !== lastVal) { lastVal = ta.value; ta.scrollTop = ta.scrollHeight; }
        }, 300);
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', attachDsLogScroll);
    } else { attachDsLogScroll(); }
})();
</script>
""")

                def _on_mode_change(mode):
                    show_slice   = mode in ("スライスのみ", "パイプライン（スライス→キャプション）")
                    show_caption = mode in ("キャプションのみ", "パイプライン（スライス→キャプション）")
                    return (
                        gr.update(visible=show_slice, open=show_slice),
                        gr.update(visible=show_caption, open=show_caption),
                    )

                ds_mode.change(
                    _on_mode_change, inputs=[ds_mode],
                    outputs=[slice_accordion, caption_accordion],
                )

                _ds_all_inputs = [
                    ds_mode, ds_input, ds_slice_output,
                    ds_min_sec, ds_max_sec, ds_top_db, ds_frame_length, ds_hop_length,
                    ds_target_sr_enabled, ds_target_sr, ds_recursive_slice,
                    ds_caption_input, ds_manifest_output_dir, ds_manifest_filename,
                    ds_output_format, ds_whisper_model, ds_language,
                    ds_model_version, ds_speaker_id, ds_caption_spec, ds_caption_text,
                    ds_recursive_caption, ds_device, ds_model_cache_dir, ds_overwrite,
                ]

                # モデルバージョン・caption仕様の切り替えに合わせ、入力欄の表示と
                # 音声分析caption（acoustic）時の絵文字キャプション有効化を連動させる。
                # v5は絵文字caption不使用: 絵文字設定アコーディオンを隠し、タグcaption設定へ切り替える。
                def _on_ds_version_spec_change(model_ver, caption_spec):
                    return _ds_version_ui_updates(model_ver, caption_spec) + (
                        _ds_version_info_text(str(model_ver or "").strip()),
                    )

                _ds_version_outputs = [
                    ds_speaker_row, ds_caption_row, ds_caption_text,
                    ec_accordion, ec_enabled,
                    tc_accordion, tc_enabled,
                    ds_version_info,
                ]
                ds_model_version.change(
                    _on_ds_version_spec_change,
                    inputs=[ds_model_version, ds_caption_spec],
                    outputs=_ds_version_outputs,
                )
                ds_caption_spec.change(
                    _on_ds_version_spec_change,
                    inputs=[ds_model_version, ds_caption_spec],
                    outputs=_ds_version_outputs,
                )

                ds_memory_refresh.click(lambda: _memory_status_text(), outputs=[ds_memory_status])
                ds_whisper_model.change(lambda: _memory_status_text(), outputs=[ds_memory_status])

                def _update_ds_cmd(*args):
                    try:
                        return " ".join(_build_dataset_command(*args))
                    except Exception as e:
                        return f"(プレビュー生成エラー: {e})"

                for comp in _ds_all_inputs:
                    comp.change(_update_ds_cmd, inputs=_ds_all_inputs, outputs=[ds_cmd_preview])

                _ds_exec_inputs = (
                    _ds_all_inputs
                    + [ec_enabled, ec_api, ec_api_key]
                    + [tc_enabled, tc_api, tc_api_key]
                )

                def _start_dataset_job_with_emoji(*args):
                    base_args   = args[:-6]
                    ec_enabled_ = bool(args[-6])
                    ec_api_     = str(args[-5])
                    ec_api_key_ = str(args[-4]).strip()
                    tc_enabled_ = bool(args[-3])
                    tc_api_     = str(args[-2])
                    tc_api_key_ = str(args[-1]).strip()

                    kw = dict(zip(_DS_ARG_NAMES, base_args))
                    mv = str(kw.get("model_version") or "").strip()
                    want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(mv)
                    caption_spec_ = str(kw.get("caption_spec") or "").strip()
                    if want_caption_pair:
                        # v5: 絵文字captionは行わない。voice/style caption列はタグcaption工程で生成する
                        # （text列には根拠のあるインラインタグのみ挿入）。未チェックならcaption列は既存値維持。
                        need_voice_caption = False
                        need_tag_caption = tc_enabled_
                        llm_api, llm_api_key = tc_api_, tc_api_key_
                        llm_enabled = need_tag_caption
                    else:
                        # caption仕様が音声分析なら絵文字キャプション工程が必須（ガードレールで自動有効化）
                        need_voice_caption = want_caption and caption_spec_ == "acoustic"
                        need_tag_caption = False
                        llm_api, llm_api_key = ec_api_, ec_api_key_
                        if need_voice_caption and not ec_enabled_:
                            ec_enabled_ = True
                        llm_enabled = ec_enabled_

                    status, cmd = _start_dataset_job(*base_args)
                    if "⛔" in status:
                        return status, cmd

                    if llm_enabled:
                        # 絵文字キャプション（text列）はv1〜v4で実行。v5はタグcaption工程のみ。
                        # 音声分析キャプション（caption列）はcaption列を持ち
                        # 仕様がacousticのバージョンでのみ実行（他の仕様ではcaption列の値を維持）
                        output_fmt = str(kw["output_format"]).strip()
                        if output_fmt != "CSV":
                            status += "\n⚠️ 音声分析caption生成はCSV形式のみ対応です。出力形式をCSVに変更してください。"
                        else:
                            csv_path = str(_ds_manifest_path(kw))
                            mode_    = str(kw["mode"]).strip()
                            wav_dir_ = str(kw["caption_input"]).strip() if mode_ == "キャプションのみ" else str(kw["slice_output"]).strip()

                            def _wait_and_emoji(csv_path=csv_path, wav_dir_=wav_dir_,
                                                api_label=llm_api, api_key=llm_api_key,
                                                mv_=mv, voice_cap=need_voice_caption,
                                                tag_cap=need_tag_caption):
                                while True:
                                    with _DS_LOG_LOCK:
                                        proc = _DS_PROC
                                    if proc is None or proc.poll() is not None:
                                        break
                                    time.sleep(1)
                                with _DS_LOG_LOCK:
                                    rc = _DS_PROC.returncode if _DS_PROC else -1
                                if rc == 0:
                                    _run_emoji_caption_inline(
                                        csv_path, wav_dir_, api_label, api_key,
                                        model_version_value=mv_, voice_caption=voice_cap,
                                        tag_caption=tag_cap,
                                    )

                            threading.Thread(target=_wait_and_emoji, daemon=True).start()
                            if need_tag_caption:
                                status += f"\n🎼 v5音声スタイルcaption生成（voice/style列・text列へインラインタグ挿入）: 完了後に自動実行します（API: {llm_api}）"
                            elif need_voice_caption:
                                status += f"\n🎭 絵文字キャプション（text列）＋音声分析キャプション（caption列）: 完了後に自動実行します（API: {llm_api}）"
                            else:
                                kept = "speaker/caption列" if (want_speaker and want_caption) else \
                                       ("caption列" if want_caption else "speaker列")
                                status += f"\n🎭 絵文字キャプション（text列のみ）: 完了後に自動実行します（API: {llm_api}）\n   ※ {kept}はそのまま維持されます。"
                    elif want_caption_pair:
                        status += "\n⚠️ タグcaption生成が無効です。voice_captions/style_captions列は既存値（空）のまま出力されます。"

                    return status, cmd

                ds_start_btn.click(
                    _start_dataset_job_with_emoji, inputs=_ds_exec_inputs,
                    outputs=[ds_status, ds_cmd_preview],
                )
                ds_stop_btn.click(_stop_dataset_job, outputs=[ds_status])

                def _ds_refresh():
                    return _read_dataset_log()

                ds_log_refresh_btn.click(_ds_refresh, outputs=[ds_log_text])

                _ds_timer = gr.Timer(value=3, active=True)
                _ds_timer.tick(_ds_refresh, outputs=[ds_log_text])
                ds_log_interval.change(
                    lambda v: float(v),
                    inputs=[ds_log_interval], outputs=[_ds_timer],
                )

            # ═══════════════════════════════════════════════════════════════
            # タブ3: Prepare Manifest
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("📂 Prepare Manifest"):
                gr.Markdown(
                    "## データセット前処理\n"
                    "音声データセットをDACVAEラテントに変換し、学習用マニフェスト（JSONL）を生成します。\n\n"
                    "> **ローカルCSV/JSONLを使う場合**：Dataset作成タブで生成した `metadata.csv` または `metadata.jsonl` を直接指定できます。"
                )

                pm_data_source = gr.Radio(
                    label="データソース",
                    choices=["ローカルCSV", "ローカルJSONL", "HuggingFaceデータセット"],
                    value="ローカルCSV",
                )
                pm_prepare_mode = gr.Dropdown(
                    label="モード",
                    choices=["model_v5", "model_v4", "model_v3", "model_v2", "model_v1", "voice_design"],
                    value="model_v4",
                    info="model_v5=v5/v5.1用 dim32 + voice/style caption列, model_v4=v4/v4.1用 dim32 + caption列, "
                         "model_v3=dim32, model_v2=dim32, model_v1=dim128, voice_design=dim32 + caption列",
                )

                with gr.Group() as pm_local_group:
                    pm_dataset = gr.Textbox(
                        label="ファイルパス（CSV または JSONL）",
                        value=str(DEFAULT_DATASET_DIR / "metadata.csv"),
                        placeholder=str(DEFAULT_DATASET_DIR / "metadata.csv"),
                        info="Dataset作成タブで生成したmetadata.csv / metadata.jsonlを指定",
                    )

                with gr.Group() as pm_hf_group:
                    with gr.Row():
                        pm_hf_name = gr.Textbox(
                            label="HuggingFaceデータセット名",
                            placeholder="例: myorg/my_dataset",
                            visible=False,
                        )
                        pm_split = gr.Textbox(
                            label="スプリット名",
                            value="train",
                            visible=False,
                        )

                with gr.Accordion("📋 列名設定", open=True):
                    gr.Markdown(
                        "**ローカルCSV / JSONL（audiofolder形式）の列名**\n"
                        "- 音声列: `audio` 固定（CSV・JSONL の `file_name` 列を audiofolder が読み込み時に `audio` へ自動置換）\n"
                        "- テキスト列・話者ID列: ファイルパス入力後にヘッダーを自動取得してドロップダウンに反映します。\n\n"
                        "HuggingFace データセットの場合はそれぞれの列名を手動で入力してください。"
                    )
                    with gr.Row():
                        pm_audio_col   = gr.Dropdown(label="音声列名", value="audio",
                                                     choices=["audio"], allow_custom_value=True)
                        pm_text_col    = gr.Dropdown(label="テキスト列名", value="text",
                                                     choices=["text"], allow_custom_value=True)
                        pm_speaker_col = gr.Dropdown(label="話者ID列名（省略可）", value="",
                                                     choices=[""], allow_custom_value=True)
                        # 初期値は空にする（v4/voice_design で未設定なら caption 列は渡さない）。
                        # "caption" を初期値にすると、列名自動取得が走る前に実行すると
                        # caption 列の無い metadata.csv で prepare_manifest.py が ValueError になる。
                        pm_caption_col = gr.Dropdown(label="Caption列名（Voice Design/v4・省略可）", value="",
                                                     choices=[""], allow_custom_value=True, visible=False)
                    pm_col_status = gr.Textbox(label="列名取得状況", interactive=False, lines=1)

                with gr.Row():
                    pm_output_manifest = gr.Textbox(
                        label="出力マニフェストパス（.jsonl）",
                        value=str(BASE_DIR / "my_manifest" / "train_manifest.jsonl"),
                    )
                    pm_latent_dir = gr.Textbox(
                        label="ラテント保存フォルダ",
                        value=str(BASE_DIR / "my_manifest" / "latents"),
                    )
                    pm_device = gr.Dropdown(
                        label="使用デバイス", choices=device_choices, value=default_model_device,
                    )

                pm_codec_repo = gr.Dropdown(
                    label="DACVAE codec",
                    choices=PREPARE_CODEC_REPO_CHOICES,
                    value=DEFAULT_PREPARE_CODEC_REPO,
                    allow_custom_value=True,
                    info="v2(dim32) default / switch to v1(dim128) as needed.",
                )

                def _on_pm_source_change(mode):
                    is_hf = mode == "HuggingFaceデータセット"
                    return (
                        gr.update(visible=not is_hf),
                        gr.update(visible=is_hf),
                        gr.update(visible=is_hf),
                        gr.update(value="audio"),
                    )
                pm_data_source.change(
                    _on_pm_source_change, inputs=[pm_data_source],
                    outputs=[pm_dataset, pm_hf_name, pm_split, pm_audio_col],
                )

                def _on_pm_prepare_mode_change(mode: str):
                    mode_key = str(mode).strip().lower()
                    is_voice = mode_key == "voice_design"
                    is_v4 = mode_key == "model_v4"
                    is_v5 = mode_key == "model_v5"
                    codec_repo = (
                        "facebook/dacvae-watermarked"
                        if mode_key == "model_v1"
                        else "Aratako/Semantic-DACVAE-Japanese-32dim"
                    )
                    if is_v5:
                        status = (
                            "model_v5: speaker列は任意 / v5 caption列は標準列名 voice_captions,style_captions を自動使用 "
                            "（列が無い場合はcaption無し（条件無し）で学習します） / codec dim32 (v5/v5.1)"
                        )
                    elif is_v4:
                        status = "model_v4: speaker/caption列は任意（メタデータにある列は自動補完） / codec dim32 (v4/v4.1推奨)"
                    elif is_voice:
                        status = "voice_design: caption列を使用 / codec dim32"
                    elif mode_key == "model_v1":
                        status = "model_v1: speaker_id列を使用 / codec dim128"
                    elif mode_key == "model_v3":
                        status = "model_v3: speaker_id列を使用 / codec dim32"
                    else:
                        status = "model_v2: speaker_id列を使用 / codec dim32"
                    return (
                        gr.update(
                            visible=(not is_voice), interactive=(not is_voice),
                            value="" if is_voice else None,
                        ),
                        # v5 に単一 caption 列は無いため欄自体を表示しない（値も空にする）。
                        gr.update(
                            visible=(is_voice or is_v4),
                            value="" if is_v5 else None,
                        ),
                        gr.update(value=codec_repo),
                        status,
                    )

                pm_prepare_mode.change(
                    _on_pm_prepare_mode_change,
                    inputs=[pm_prepare_mode],
                    outputs=[pm_speaker_col, pm_caption_col, pm_codec_repo, pm_col_status],
                )

                def _auto_fill_columns(file_path: str, mode: str, prepare_mode: str = ""):
                    if mode == "HuggingFaceデータセット":
                        return gr.update(), gr.update(), gr.update(), gr.update(), "HFデータセット: 列名を手動で入力してください。"
                    headers = _read_csv_headers(file_path)
                    if not headers:
                        return gr.update(), gr.update(), gr.update(), gr.update(), "⚠️ 列名を取得できませんでした。ファイルパスを確認してください。"
                    audio_choices = ["audio"] + [h for h in headers if h not in {"audio", "file_name"}]
                    exclude = {"file_name", "audio", "speaker_id", "speaker"}
                    text_choices = [h for h in headers if h not in {"file_name", "audio"}]
                    text_guess = next((h for h in headers if h not in exclude), text_choices[0] if text_choices else "text")
                    spk_choices = [""] + [h for h in headers if h not in {"file_name", "audio", text_guess}]
                    cap_choices = [""] + [h for h in headers if h not in {"file_name", "audio", text_guess}]
                    # このアプリの Dataset作成タブは speaker 列を出力するため、
                    # speaker_id / speaker の両方に対応して既定値を選ぶ
                    spk_default = next((h for h in ("speaker_id", "speaker") if h in headers), "")
                    cap_default = "caption" if "caption" in headers else ""
                    status = f"✅ 列名を取得しました: {headers}"
                    # model_v5: caption列（標準列名）の有無を警告だけ出す。列は任意（無し=条件無し学習）で、
                    # 実行は止めない（prepare_manifest 側でも同じ警告が出る）。
                    if str(prepare_mode or "").strip().lower() == "model_v5" \
                            and not ({"voice_captions", "style_captions"} & set(headers)):
                        status += ("\n⚠️ v5 caption列（voice_captions/style_captions）がメタデータにありません。"
                                   "caption無し（条件無し）で学習する場合はこのまま実行して構いません。")
                    return (
                        gr.update(choices=audio_choices, value="audio"),
                        gr.update(choices=text_choices, value=text_guess),
                        gr.update(choices=spk_choices, value=spk_default),
                        gr.update(choices=cap_choices, value=cap_default),
                        status,
                    )

                pm_dataset.change(
                    _auto_fill_columns, inputs=[pm_dataset, pm_data_source, pm_prepare_mode],
                    outputs=[pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col, pm_col_status],
                )
                pm_data_source.change(
                    _auto_fill_columns, inputs=[pm_dataset, pm_data_source, pm_prepare_mode],
                    outputs=[pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col, pm_col_status],
                )

                pm_cmd_preview = gr.Textbox(label="📋 実行コマンドプレビュー", interactive=False, lines=3)

                def _get_pm_inputs_values(mode, local_path, hf_name, split,
                                          prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                          output_manifest, latent_dir, device, codec_repo):
                    src_mode = {"ローカルCSV": "local_csv",
                                "ローカルJSONL": "local_jsonl",
                                "HuggingFaceデータセット": "hf_dataset"}.get(mode, "local_csv")
                    dataset = hf_name if mode == "HuggingFaceデータセット" else local_path
                    return (
                        src_mode, dataset, split, prepare_mode,
                        audio_col, text_col, speaker_col, caption_col,
                        output_manifest, latent_dir, device, codec_repo,
                    )

                _pm_all_inputs = [pm_data_source, pm_dataset, pm_hf_name, pm_split,
                                  pm_prepare_mode, pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col,
                                  pm_output_manifest, pm_latent_dir, pm_device, pm_codec_repo]

                def _update_pm_cmd(mode, local_path, hf_name, split,
                                   prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                   output_manifest, latent_dir, device, codec_repo):
                    args = _get_pm_inputs_values(mode, local_path, hf_name, split,
                                                 prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                                 output_manifest, latent_dir, device, codec_repo)
                    return _manifest_cmd_preview(*args)

                for comp in _pm_all_inputs:
                    comp.change(_update_pm_cmd, inputs=_pm_all_inputs, outputs=[pm_cmd_preview])

                with gr.Row():
                    pm_run_btn  = gr.Button("▶️ 実行", variant="primary")
                    pm_stop_btn = gr.Button("⏹️ 停止", variant="stop")
                    pm_log_btn  = gr.Button("🔄 ログ更新")

                pm_status = gr.Textbox(label="実行状況", interactive=False, lines=2)
                pm_log    = gr.Textbox(label="ログ出力", interactive=False, lines=20, max_lines=20)

                def _run_manifest_ui(mode, local_path, hf_name, split,
                                     prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                     output_manifest, latent_dir, device, codec_repo):
                    args = _get_pm_inputs_values(mode, local_path, hf_name, split,
                                                 prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                                 output_manifest, latent_dir, device, codec_repo)
                    return _run_manifest(*args)

                pm_run_btn.click(_run_manifest_ui, inputs=_pm_all_inputs,
                                 outputs=[pm_status, pm_cmd_preview])
                pm_stop_btn.click(_stop_process, outputs=[pm_status])
                pm_log_btn.click(_read_manifest_log, outputs=[pm_log])

            # ═══════════════════════════════════════════════════════════════
            # タブ4: 学習
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🏋️ 学習"):
                gr.Markdown("## 学習設定")

                with gr.Accordion("💾 プリセット管理（configs/ フォルダ）", open=True):
                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            label="プリセット選択", choices=initial_configs,
                            value=default_config or None, scale=3,
                        )
                        # 学習対象のモデル世代の明示選択 (v2.61)。auto の場合は従来通り自動判定のみ。
                        train_model_version = gr.Dropdown(
                            label="モデル世代（学習対象）",
                            choices=[
                                ("v5: v5 Small系（voice/style caption・推奨）", "v5"),
                                ("v1〜v4: レガシー世代（旧学習パイプライン）", "legacy"),
                                ("auto: 設定YAML・ベースモデルから自動判定", "auto"),
                            ],
                            value="v5", scale=3,
                            info="プリセット・ベースモデルと世代が不一致の場合は学習開始時にエラーになります。",
                        )
                        preset_refresh_btn = gr.Button("🔄 更新", scale=1)
                    with gr.Row():
                        preset_name_input = gr.Textbox(
                            label="保存ファイル名（例: my_config.yaml）",
                            value="my_config.yaml", scale=3,
                        )
                        preset_save_btn = gr.Button("💾 保存", scale=1)
                    preset_status = gr.Textbox(label="プリセット操作結果", interactive=False, lines=1)

                with gr.Row():
                    train_manifest = gr.Dropdown(
                        label="マニフェストファイル (.jsonl)",
                        choices=initial_manifests,
                        value=initial_manifests[-1] if initial_manifests else None,
                        allow_custom_value=True, scale=3,
                    )
                    train_manifest_refresh = gr.Button("🔄", scale=1)
                train_output_dir = gr.Textbox(
                    label="学習出力フォルダ（チェックポイント保存先）",
                    value=str(BASE_DIR / "outputs_train" / "irodori_tts"),
                )

                with gr.Row():
                    num_gpus = gr.Slider(label="GPU数（1=単体, 複数=DDP）", minimum=1, maximum=8, value=1, step=1)
                    save_mode = gr.Dropdown(
                        label="保存ファイル形式",
                        choices=["EMAのみ", "Fullのみ", "EMA + Full両方"],
                        value="EMAのみ",
                        info="EMA=推論用軽量版、Full=追加学習用（optimizer状態含む）",
                    )
                    train_attention_backend = gr.Dropdown(
                        label="Attention Backend",
                        choices=["sdpa", "flash2", "sage", "eager"],
                        value="sdpa",
                        info="sdpa=推奨 / flash2=FlashAttention2要インストール / sage=SageAttention要インストール",
                    )

                with gr.Accordion("🔁 ベースモデル・追加学習設定", open=True):
                    _default_safetensors = _default_base_checkpoint()
                    gr.Markdown(
                        "**--resume オプション設定**\n\n"
                        "- **オフ（スクラッチ学習）**: モデルを最初からランダム初期化して学習します。\n"
                        "- **オン・パス未入力**: `checkpoints/` 配下の最新世代モデル"
                        "（v5-Small → v4.1-Small → v4-Small の順で探索）が存在すれば"
                        "自動でロードして追加学習します（デフォルト動作）。\n"
                        "- **オン・パス入力**: 指定したファイルをベースに追加学習します。"
                        "`.safetensors` を指定するとstep=0から学習開始、`.pt` チェックポイントを指定すると"
                        "step/optimizer状態を引き継いで再開します。"
                    )
                    with gr.Row():
                        resume_enabled = gr.Checkbox(
                            label="--resume を有効にする（追加学習 / チェックポイント再開）",
                            value=True,
                            scale=1,
                        )
                    resume_checkpoint = gr.Textbox(
                        label="ベースモデルパス（空欄 = デフォルト自動参照）",
                        value="",
                        placeholder=_default_safetensors,
                        info=f"空欄の場合、resume有効時は {_default_safetensors} を自動参照します。",
                    )

                with gr.Accordion("⚙️ バッチ・精度設定", open=True):
                    gr.Markdown("*バッチサイズと勾配蓄積ステップの積が実効バッチサイズになります。*")
                    with gr.Row():
                        t_batch_size  = gr.Slider(label="バッチサイズ（GPUメモリに合わせて調整）", minimum=1, maximum=32, value=_v("batch_size", 2), step=1)
                        t_grad_accum  = gr.Slider(label="勾配蓄積ステップ数（実効バッチを増やす）", minimum=1, maximum=32, value=_v("gradient_accumulation_steps", 2), step=1)
                        t_num_workers = gr.Slider(label="DataLoaderワーカー数", minimum=0, maximum=16, value=_v("num_workers", 4), step=1)
                    with gr.Row():
                        t_persistent_workers = gr.Checkbox(label="ワーカーの永続化（起動高速化）", value=_v("dataloader_persistent_workers", True))
                        t_prefetch_factor    = gr.Slider(label="プリフェッチ係数", minimum=1, maximum=8, value=_v("dataloader_prefetch_factor", 2), step=1)
                        t_allow_tf32         = gr.Checkbox(label="TF32を許可（Ampere以降GPU向け高速化）", value=_v("allow_tf32", True))
                        t_compile_model      = gr.Checkbox(label="torch.compileを使用（初回遅延あり）", value=_v("compile_model", False))
                        t_precision          = gr.Dropdown(label="学習精度", choices=["bf16", "fp32", "fp16"], value=_v("precision", "bf16"))
                    with gr.Row():
                        t_grad_checkpoint = gr.Checkbox(
                            label="勾配チェックポイントを有効化（VRAM削減・再計算で約20%低速）",
                            value=_v("gradient_checkpointing", False),
                        )
                        t_grad_ckpt_store_every = gr.Number(
                            label="勾配チェックポイント: 活性化保持の間隔N（0=全ブロック再計算）",
                            value=_v("gradient_checkpointing_store_every", 0), precision=0,
                            info="1/Nブロックごとに活性化を保持し再計算を削減するVRAM最適化（全バージョン適用可）。0=従来動作。勾配チェックポイント有効時のみ機能します。",
                        )

                with gr.Accordion("🔧 オプティマイザ設定", open=True):
                    gr.Markdown("*Muon: 行列重み向けの高性能オプティマイザ。AdamW: 汎用的で安定。*")
                    with gr.Row():
                        t_optimizer    = gr.Dropdown(label="オプティマイザ", choices=["muon", "adamw", "lion", "ademamix", "sgd"], value=_v("optimizer", "muon"))
                        t_learning_rate= gr.Number(label="学習率", value=_v("learning_rate", 3e-4))
                        t_weight_decay = gr.Number(label="重み減衰（L2正則化）", value=_v("weight_decay", 0.01))
                    with gr.Row():
                        t_muon_momentum= gr.Number(label="Muonモメンタム（Muon使用時のみ有効）", value=_v("muon_momentum", 0.95))
                        t_adam_beta1   = gr.Number(label="Adam β1（AdamW使用時）", value=_v("adam_beta1", 0.9))
                        t_adam_beta2   = gr.Number(label="Adam β2（AdamW使用時）", value=_v("adam_beta2", 0.999))
                        t_adam_eps     = gr.Number(label="Adam ε（AdamW使用時）", value=_v("adam_eps", 1e-8))

                with gr.Accordion("📈 学習率スケジューラ", open=True):
                    gr.Markdown("*wsd: warmup→stable→decay の3段階スケジュール。cosine: コサインアニーリング。*")
                    with gr.Row():
                        t_lr_scheduler  = gr.Dropdown(label="スケジューラ種別", choices=["wsd", "cosine", "none"], value=_v("lr_scheduler", "wsd"))
                        t_warmup_steps  = gr.Number(label="ウォームアップステップ数", value=_v("warmup_steps", 300), precision=0)
                        t_stable_steps  = gr.Number(label="安定期ステップ数（wsdのみ）", value=_v("stable_steps", 2100), precision=0)
                        t_min_lr_scale  = gr.Number(label="最小学習率スケール比率（0〜1）", value=_v("min_lr_scale", 0.01))

                with gr.Accordion("🔢 学習ステップ・テキスト設定", open=True):
                    with gr.Row():
                        t_max_steps             = gr.Number(label="最大学習ステップ数", value=_v("max_steps", 3000), precision=0)
                        t_max_text_len          = gr.Number(label="テキスト最大トークン長", value=_v("max_text_len", 256), precision=0)
                        t_max_latent_steps      = gr.Number(label="ラテント最大フレーム数", value=_v("max_latent_steps", 750), precision=0)
                        t_fixed_target_latent_steps = gr.Number(label="固定ターゲットラテント長", value=_v("fixed_target_latent_steps", 750), precision=0)
                        t_fixed_target_full_mask= gr.Checkbox(label="固定ターゲット全マスク", value=_v("fixed_target_full_mask", True))

                with gr.Accordion("🎲 Conditioningドロップアウト・タイムステップ", open=False):
                    gr.Markdown("*ドロップアウト率を高めると過学習防止。小データセットでは0.1〜0.2推奨。*")
                    with gr.Row():
                        t_text_dropout      = gr.Slider(label="テキスト条件ドロップアウト率（0=無効）", minimum=0.0, maximum=0.5, value=_v("text_condition_dropout", 0.15), step=0.01)
                        t_speaker_dropout   = gr.Slider(label="話者条件ドロップアウト率（0=無効）", minimum=0.0, maximum=0.5, value=_v("speaker_condition_dropout", 0.15), step=0.01)
                        t_timestep_stratified= gr.Checkbox(label="タイムステップ層化サンプリング（安定化に有効）", value=_v("timestep_stratified", True))

                with gr.Accordion("💾 グラフ更新・チェックポイント保存設定", open=False):
                    with gr.Row():
                        t_log_every  = gr.Number(label="グラフ描画間隔（ステップ数）", value=_v("log_every", 10), precision=0,
                                                 info="この間隔でloss/lrをログ出力→グラフに反映。ファイル保存とは無関係。")
                        t_save_every = gr.Number(label="チェックポイント保存間隔（ステップ数）", value=_v("save_every", 100), precision=0)

                # ローカルメトリクスログ設定は世代ごとに別のセットを表示する (v2.62)。
                # 「モデル世代（学習対象）」の選択でこの2つのアコーディオンの表示を切り替える。
                # デフォルト選択が v5 なので、レガシー側は初期状態で非表示。
                # （表示切替でも _train_exec_inputs の入力順序・値は変わらない。）
                with gr.Accordion("📊 ローカルメトリクスログ設定（レガシー v1〜v4）", open=False,
                                  visible=False) as t_legacy_metrics_acc:
                    gr.Markdown("*有効化するとlogsフォルダに`metrics_log.jsonl`を書き出し、GUI上のグラフにリアルタイム反映します（クラウド不要）。*")
                    with gr.Row():
                        t_wandb_enabled  = gr.Checkbox(label="ローカルメトリクスログを有効化", value=_v("wandb_enabled", False))
                    t_wandb_project  = gr.Textbox(value=_v("wandb_project", "") or "", visible=False)
                    t_wandb_run_name = gr.Textbox(value=_v("wandb_run_name", "") or "", visible=False)

                with gr.Accordion("📊 ローカルメトリクスログ・検証ログ設定（v5）", open=False,
                                  visible=True) as t_v5_metrics_acc:
                    gr.Markdown(
                        "*v5 Small の学習用ログ設定。メトリクスログは学習stepごとのloss/lrなどを"
                        "`logs/metrics_log.jsonl`へ書き出し、GUI上のグラフにリアルタイム反映します"
                        "（クラウド不要）。診断ログはVRAM使用量・step時間・パラメータ数を学習ログへ記録します。*"
                    )
                    with gr.Row():
                        t_metrics_log = gr.Checkbox(
                            label="ローカルメトリクスログ（logs/metrics_log.jsonl・グラフ表示に使用）",
                            value=True,
                        )
                        t_resource_logging = gr.Checkbox(
                            label="検証ログ（診断ログ: VRAM・実行時間・パラメータ数）",
                            value=True,
                            info="学習ログにVRAM使用量・step時間を記録します。グラフには影響しません。",
                        )

                with gr.Accordion("✅ バリデーション設定", open=False):
                    gr.Markdown("*valid_ratioを0より大きくするとバリデーションlossを監視できます。early_stoppingには必須。*")
                    with gr.Row():
                        t_valid_ratio= gr.Slider(label="バリデーション分割比率（0=無効）", minimum=0.0, maximum=0.5, value=_v("valid_ratio", 0.0), step=0.01)
                        t_valid_every= gr.Number(label="バリデーション実行間隔（ステップ数）", value=_v("valid_every", 100), precision=0)

                with gr.Accordion("🔀 オプション機能", open=False):
                    gr.Markdown("*Early Stoppingはvalid_ratio > 0 のときのみ有効。EMAは推論品質向上に有効。*")
                    with gr.Row():
                        t_early_stopping = gr.Checkbox(label="Early Stopping を有効化（valid lossが改善しなくなったら自動停止）", value=False)
                        t_es_patience    = gr.Number(label="Early Stopping: 悪化を許容する回数", value=3, precision=0)
                        t_es_min_delta   = gr.Number(label="Early Stopping: カウント最小悪化量", value=0.01)
                    with gr.Row():
                        t_use_ema  = gr.Checkbox(label="EMA（指数移動平均）を有効化（推論品質向上）", value=False)
                        t_ema_decay= gr.Number(label="EMA減衰率（0に近いほど追従速度が速い）", value=0.9999)
                    t_seed = gr.Number(label="乱数シード（再現性のために固定推奨）", value=_v("seed", 0), precision=0)

                with gr.Accordion("🎙️ v5専用オプション（voice/style caption・データセット）", open=False):
                    gr.Markdown(
                        "*v5 Small の学習のみに適用されます（レガシー学習では無視）。"
                        "数値を空欄にするとプリセット（YAML）の値を使用します。*"
                    )
                    with gr.Row():
                        t_max_voice_len = gr.Number(
                            label="max_voice_len（voice caption token長）",
                            value=_v("max_voice_len", v5_defaults.get("max_voice_len")), precision=0,
                        )
                        t_max_style_len = gr.Number(
                            label="max_style_len（style caption token長）",
                            value=_v("max_style_len", v5_defaults.get("max_style_len")), precision=0,
                        )
                    with gr.Row():
                        t_voice_prob_ref = gr.Number(
                            label="voice_probability_with_reference（参照音声付きサンプルの比率）",
                            value=_v("voice_probability_with_reference",
                                    v5_defaults.get("voice_probability_with_reference")),
                        )
                        t_voice_dropout = gr.Number(
                            label="voice_condition_dropout",
                            value=_v("voice_condition_dropout",
                                    v5_defaults.get("voice_condition_dropout")),
                        )
                    with gr.Row():
                        t_style_dropout = gr.Number(
                            label="style_condition_dropout（tagなしcaption）",
                            value=_v("style_condition_dropout",
                                    v5_defaults.get("style_condition_dropout")),
                        )
                        t_style_dropout_tagged = gr.Number(
                            label="style_condition_dropout_tagged（tag付きcaption）",
                            value=_v("style_condition_dropout_tagged",
                                    v5_defaults.get("style_condition_dropout_tagged")),
                            info="空欄=style_condition_dropoutと同じ値",
                        )
                    with gr.Row():
                        t_length_bucket = gr.Checkbox(
                            label="長さバケット並べ替え（length_bucket_enabled・学習効率向上）",
                            value=bool(_v("length_bucket_enabled",
                                         v5_defaults.get("length_bucket_enabled", False))),
                        )
                        t_length_bucket_window = gr.Number(
                            label="length_bucket_window_batches（バケット窓のバッチ数）",
                            value=_v("length_bucket_window_batches",
                                    v5_defaults.get("length_bucket_window_batches")), precision=0,
                        )
                        t_cuda_prefetch = gr.Checkbox(
                            label="dataloader_cuda_prefetch（潜在特徴のGPU転送前倒し）",
                            value=bool(_v("dataloader_cuda_prefetch",
                                         v5_defaults.get("dataloader_cuda_prefetch", False))),
                        )

                gr.Markdown("### 📋 実行コマンドプレビュー")
                train_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

                with gr.Row():
                    train_start_btn = gr.Button("▶️ 学習開始", variant="primary", size="lg")
                    train_stop_btn  = gr.Button("⏹️ 学習停止", variant="stop")
                train_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

                gr.Markdown("### 📈 学習ログ・グラフ")
                with gr.Row():
                    auto_refresh_interval = gr.Slider(
                        label="自動更新間隔（秒）",
                        minimum=2, maximum=60, value=5, step=1,
                        info="学習中にログ・グラフを自動更新する間隔です。",
                        scale=3,
                    )
                    train_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)

                train_log_text = gr.Textbox(label="学習ログ（末尾200行）", interactive=False, lines=15, max_lines=15, elem_id="train_log_text")

                gr.HTML("""
<script>
(function() {
    function attachScrollWatcher() {
        var el = document.getElementById('train_log_text');
        if (!el) { setTimeout(attachScrollWatcher, 500); return; }
        var ta = el.querySelector('textarea');
        if (!ta) { setTimeout(attachScrollWatcher, 500); return; }
        var lastVal = ta.value;
        setInterval(function() {
            if (ta.value !== lastVal) {
                lastVal = ta.value;
                ta.scrollTop = ta.scrollHeight;
            }
        }, 300);
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', attachScrollWatcher);
    } else {
        attachScrollWatcher();
    }
})();
</script>
""")

                if _PANDAS_AVAILABLE:
                    gr.Markdown("*ログ・グラフは自動更新されます（手動更新ボタンでも即時反映可）。*")
                    _empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                    _empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                    with gr.Row():
                        loss_plot = gr.LinePlot(
                            value=_empty_train,
                            label="Train Loss",
                            x="step", y="loss",
                            height=300,
                        )
                        rf_loss_plot = gr.LinePlot(
                            value=_empty_train,
                            label="Train RF Loss",
                            x="step", y="rf_loss",
                            height=300,
                        )
                    with gr.Row():
                        valid_loss_plot = gr.LinePlot(
                            value=_empty_valid,
                            label="Valid Loss",
                            x="step", y="loss",
                            height=300,
                        )
                        lr_plot = gr.LinePlot(
                            value=_empty_train,
                            label="学習率曲線",
                            x="step", y="lr",
                            height=300,
                        )

                    def _do_refresh():
                        log = _read_train_log()
                        df_train, df_valid = _parse_train_log_metrics()
                        if df_train is None:
                            df_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                        if df_valid is None:
                            df_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                        return log, df_train, df_train, df_valid, df_train

                    train_log_refresh_btn.click(_do_refresh, outputs=[train_log_text, loss_plot, rf_loss_plot, valid_loss_plot, lr_plot])

                    _auto_timer = gr.Timer(value=5, active=True)
                    _auto_timer.tick(_do_refresh, outputs=[train_log_text, loss_plot, rf_loss_plot, valid_loss_plot, lr_plot])
                    auto_refresh_interval.change(
                        lambda v: float(v),
                        inputs=[auto_refresh_interval],
                        outputs=[_auto_timer],
                    )

                else:
                    gr.Markdown(
                        "⚠️ **グラフ表示には `pandas` が必要です。**\n"
                        "`pip install pandas` または `uv add pandas` を実行後に再起動してください。"
                    )
                    metrics_text = gr.Textbox(label="メトリクス（step / loss / rf_loss / lr）", interactive=False, lines=6)

                    def _do_refresh_nopd():
                        log = _read_train_log()
                        df_train, df_valid = _parse_train_log_metrics()
                        if df_train is None:
                            metrics = "（pandas未インストールのためグラフ非表示）"
                        elif df_train.empty:
                            metrics = "（データなし）"
                        else:
                            lines_out = [
                                f"step={int(r['step'])}  loss={r['loss']:.4f}  rf={r.get('rf_loss', float('nan')):.4f}  lr={r['lr']:.2e}"
                                for _, r in df_train.tail(10).iterrows()
                            ]
                            metrics = "\n".join(lines_out)
                        return log, metrics

                    train_log_refresh_btn.click(_do_refresh_nopd, outputs=[train_log_text, metrics_text])

                    _auto_timer = gr.Timer(value=5, active=True)
                    _auto_timer.tick(_do_refresh_nopd, outputs=[train_log_text, metrics_text])
                    auto_refresh_interval.change(
                        lambda v: float(v),
                        inputs=[auto_refresh_interval],
                        outputs=[_auto_timer],
                    )

                _train_cfg_inputs = [
                    train_manifest, train_output_dir,
                    t_batch_size, t_grad_accum, t_num_workers, t_persistent_workers, t_prefetch_factor,
                    t_allow_tf32, t_compile_model, t_precision,
                    t_grad_checkpoint, t_grad_ckpt_store_every,
                    t_optimizer, t_muon_momentum, t_learning_rate, t_weight_decay,
                    t_adam_beta1, t_adam_beta2, t_adam_eps,
                    t_lr_scheduler, t_warmup_steps, t_stable_steps, t_min_lr_scale,
                    t_max_steps, t_max_text_len,
                    t_text_dropout, t_speaker_dropout, t_timestep_stratified,
                    t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,
                    t_log_every, t_save_every,
                    t_wandb_enabled, t_wandb_project, t_wandb_run_name,
                    t_valid_ratio, t_valid_every,
                    t_early_stopping, t_es_patience, t_es_min_delta,
                    t_use_ema, t_ema_decay, t_seed,
                    # v5専用オプション (v2.61)。_config_from_ui の末尾引数と同順。
                    t_max_voice_len, t_max_style_len,
                    t_voice_prob_ref, t_voice_dropout, t_style_dropout, t_style_dropout_tagged,
                    t_length_bucket, t_length_bucket_window, t_cuda_prefetch,
                ]
                _train_exec_inputs = [
                    train_manifest, train_output_dir, preset_dropdown,
                    t_early_stopping, t_es_patience, t_es_min_delta,
                    t_use_ema, t_ema_decay,
                    resume_enabled, resume_checkpoint, save_mode,
                    num_gpus,
                    train_attention_backend,
                    # 世代明示選択・メトリクスログ・診断ログ (v2.61)。_start_train の直後引数と同順。
                    train_model_version, t_metrics_log, t_resource_logging,
                ] + _train_cfg_inputs

                def _update_train_cmd(manifest, output_dir, config_path,
                                      use_early_stopping, es_patience, es_min_delta,
                                      use_ema, ema_decay,
                                      resume_enabled, resume_checkpoint, save_mode,
                                      num_gpus, attention_backend,
                                      model_version_choice="auto",
                                      metrics_log_enabled=True, resource_logging=True,
                                      *_rest):
                    _base_ckpt = str(resume_checkpoint).strip() if resume_enabled else ""
                    _mismatch = _train_generation_mismatch(model_version_choice, config_path, _base_ckpt)
                    if _mismatch:
                        return f"(開始出来ません: {_mismatch})"
                    return _build_train_command(manifest, output_dir, config_path,
                                               use_early_stopping, es_patience, es_min_delta,
                                               use_ema, ema_decay,
                                               resume_enabled, resume_checkpoint, save_mode,
                                               num_gpus, attention_backend,
                                               base_checkpoint=_base_ckpt,
                                               metrics_log_enabled=metrics_log_enabled,
                                               resource_logging=resource_logging)

                for comp in [train_manifest, train_output_dir, preset_dropdown,
                              t_early_stopping, t_es_patience, t_es_min_delta,
                              t_use_ema, t_ema_decay,
                              resume_enabled, resume_checkpoint, save_mode,
                              num_gpus, train_attention_backend,
                              train_model_version, t_metrics_log, t_resource_logging]:
                    comp.change(_update_train_cmd, inputs=_train_exec_inputs, outputs=[train_cmd_preview])

                # メトリクスログ系設定の表示を世代選択に連動 (v2.62)。
                # auto は世代が未確定のため両方表示。表示切替のみで、
                # _train_exec_inputs 等の入力一覧・値の受け渡しは変化しない。
                def _toggle_generation_log_ui(model_version_choice):
                    _choice = str(model_version_choice or "")
                    return (gr.update(visible=_choice in ("legacy", "auto")),
                            gr.update(visible=_choice in ("v5", "auto")))

                train_model_version.change(
                    _toggle_generation_log_ui,
                    inputs=[train_model_version],
                    outputs=[t_legacy_metrics_acc, t_v5_metrics_acc],
                )

                def _load_preset(config_path: str):
                    cfg_all = _load_yaml_config(config_path)
                    cfg = cfg_all.get("train", {}) if isinstance(cfg_all, dict) else {}
                    # v5専用オプション: "_v5_train" 節 → train 節 → データクラス既定値の順
                    v5sec = cfg_all.get("_v5_train", {}) if isinstance(cfg_all, dict) else {}
                    def g(k, fb): return cfg.get(k, fb)
                    def g5(k):
                        if isinstance(v5sec, dict) and k in v5sec:
                            return v5sec[k]
                        if k in cfg:
                            return cfg[k]
                        return v5_defaults.get(k)
                    return (
                        g("batch_size", 4), g("gradient_accumulation_steps", 2),
                        g("num_workers", 4), g("dataloader_persistent_workers", True),
                        g("dataloader_prefetch_factor", 2), g("allow_tf32", True),
                        g("compile_model", False), g("precision", "bf16"),
                        g("gradient_checkpointing", False), g("gradient_checkpointing_store_every", 0),
                        g("optimizer", "muon"), g("muon_momentum", 0.95),
                        g("learning_rate", 3e-4), g("weight_decay", 0.01),
                        g("adam_beta1", 0.9), g("adam_beta2", 0.999), g("adam_eps", 1e-8),
                        g("lr_scheduler", "wsd"), g("warmup_steps", 300),
                        g("stable_steps", 2100), g("min_lr_scale", 0.01),
                        g("max_steps", 3000), g("max_text_len", 256),
                        g("text_condition_dropout", 0.15), g("speaker_condition_dropout", 0.15),
                        g("timestep_stratified", True),
                        g("max_latent_steps", 750), g("fixed_target_latent_steps", 750),
                        g("fixed_target_full_mask", True),
                        g("log_every", 10), g("save_every", 100),
                        g("wandb_enabled", False), g("wandb_project", "") or "",
                        g("wandb_run_name", "") or "",
                        g("valid_ratio", 0.0), g("valid_every", 100),
                        False, 3, 0.01, False, 0.9999,
                        g("seed", 0),
                        # v5専用オプション (v2.61)
                        g5("max_voice_len"), g5("max_style_len"),
                        g5("voice_probability_with_reference"), g5("voice_condition_dropout"),
                        g5("style_condition_dropout"), g5("style_condition_dropout_tagged"),
                        bool(g5("length_bucket_enabled")), g5("length_bucket_window_batches"),
                        bool(g5("dataloader_cuda_prefetch")),
                    )

                _preset_outputs = [
                    t_batch_size, t_grad_accum, t_num_workers, t_persistent_workers, t_prefetch_factor,
                    t_allow_tf32, t_compile_model, t_precision,
                    t_grad_checkpoint, t_grad_ckpt_store_every,
                    t_optimizer, t_muon_momentum, t_learning_rate, t_weight_decay,
                    t_adam_beta1, t_adam_beta2, t_adam_eps,
                    t_lr_scheduler, t_warmup_steps, t_stable_steps, t_min_lr_scale,
                    t_max_steps, t_max_text_len,
                    t_text_dropout, t_speaker_dropout, t_timestep_stratified,
                    t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,
                    t_log_every, t_save_every,
                    t_wandb_enabled, t_wandb_project, t_wandb_run_name,
                    t_valid_ratio, t_valid_every,
                    t_early_stopping, t_es_patience, t_es_min_delta,
                    t_use_ema, t_ema_decay, t_seed,
                    # v5専用オプション (v2.61)。_load_preset の返り値と同順。
                    t_max_voice_len, t_max_style_len,
                    t_voice_prob_ref, t_voice_dropout, t_style_dropout, t_style_dropout_tagged,
                    t_length_bucket, t_length_bucket_window, t_cuda_prefetch,
                ]

                preset_dropdown.change(_load_preset, inputs=[preset_dropdown], outputs=_preset_outputs)
                preset_refresh_btn.click(
                    lambda: gr.Dropdown(choices=_scan_configs(), value=default_config or None),
                    outputs=[preset_dropdown],
                )

                def _save_preset(name, *cfg_args):
                    cfg_data = _config_from_ui(*cfg_args)
                    return _save_yaml_config(name, cfg_data)

                preset_save_btn.click(
                    _save_preset,
                    inputs=[preset_name_input] + _train_cfg_inputs,
                    outputs=[preset_status],
                )

                train_manifest_refresh.click(
                    lambda: gr.Dropdown(choices=_scan_manifests(), value=(_scan_manifests() or [None])[-1]),
                    outputs=[train_manifest],
                )

                train_start_btn.click(
                    _start_train, inputs=_train_exec_inputs,
                    outputs=[train_status, train_cmd_preview],
                )
                train_stop_btn.click(_stop_train, outputs=[train_status])

            # ═══════════════════════════════════════════════════════════════
            # タブ5: LoRA学習
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🚀 LoRA学習"):
                gr.Markdown(
                    "## LoRA 学習\n"
                    "ベースモデルに対して LoRA アダプタを学習します。\n\n"
                    "> **必要ライブラリ**: `pip install peft`"
                )

                # ── プリセット管理 ── ← 追加
                with gr.Accordion("💾 プリセット管理（configs/ フォルダ）", open=True):
                    with gr.Row():
                        lora_preset_dropdown = gr.Dropdown(
                            label="プリセット選択",
                            choices=_scan_lora_configs(),
                            value=None,
                            scale=3,
                        )
                        lora_preset_refresh_btn = gr.Button("🔄 更新", scale=1)
                    with gr.Row():
                        lora_preset_name_input = gr.Textbox(
                            label="保存ファイル名（例: my_lora.yaml）",
                            value="my_lora.yaml",
                            scale=3,
                        )
                        lora_preset_save_btn = gr.Button("💾 保存", scale=1)
                    lora_preset_status = gr.Textbox(label="プリセット操作結果", interactive=False, lines=1)

                # ── ベースモデル ──
                with gr.Row():
                    lora_base_model = gr.Dropdown(
                        label="ベースモデル (.pt / .safetensors)",
                        choices=initial_checkpoints,
                        value=(
                            _default_base_checkpoint()
                            if Path(_default_base_checkpoint()).is_file()
                            else (initial_checkpoints[-1] if initial_checkpoints else None)
                        ),
                        allow_custom_value=True, scale=4,
                    )
                    # モデル世代の明示選択 (v2.61)。LoRA既定値(target modules等)の選択も兼ねる。
                    lora_model_version = gr.Dropdown(
                        label="モデル世代（ベースモデル）",
                        choices=list(model_version.VERSION_CHOICES),
                        value="v5",
                        info="auto=ベースモデルから自動判別。明示選択はベースモデルと一致必須（不一致時は開始時エラー）。",
                        scale=2,
                    )
                    lora_base_refresh_btn = gr.Button("🔄 更新", scale=1)

                # ── マニフェスト ──
                with gr.Row():
                    lora_manifest = gr.Dropdown(
                        label="マニフェストファイル (.jsonl)",
                        choices=initial_manifests,
                        value=initial_manifests[-1] if initial_manifests else None,
                        allow_custom_value=True, scale=4,
                    )
                    lora_manifest_refresh_btn = gr.Button("🔄", scale=1)

                # ── 実行名・保存先 ──
                with gr.Row():
                    lora_run_name = gr.Textbox(
                        label="実行名 (run_name)（空欄=タイムスタンプ自動生成）",
                        value="", placeholder="my_lora_run", scale=2,
                    )
                    lora_output_dir = gr.Textbox(
                        label="LoRA出力フォルダ（空欄=lora/{run_name}/）",
                        value="", placeholder=str(LORA_DIR / "{run_name}"), scale=2,
                    )

                # ── 保存モード・Attention ──
                with gr.Row():
                    lora_save_mode = gr.Dropdown(
                        label="保存モード",
                        choices=["EMAのみ", "EMA + Full両方"],
                        value="EMAのみ",
                        info="EMAのみ=推論専用 / EMA+Full=Resume前提",
                    )
                    lora_attention_backend = gr.Dropdown(
                        label="Attention Backend",
                        choices=["sdpa", "flash2", "sage", "eager"],
                        value="sdpa",
                        info="sdpa=推奨 / flash2・sage=別途インストール必要",
                    )
                    # 診断ログ（VRAM・実行時間）の出力切替 (v2.61)
                    lora_resource_logging = gr.Checkbox(
                        label="診断ログ（VRAM・実行時間）",
                        value=True,
                        info="学習ログにVRAM使用量・step時間を記録します。グラフには影響しません。",
                    )

                # ── LoRA設定 ──
                with gr.Accordion("🔧 LoRA設定", open=True):
                    with gr.Row():
                        lora_rank = gr.Slider(label="LoRAランク", minimum=1, maximum=128, value=16, step=1)
                        lora_alpha = gr.Number(label="lora_alpha", value=32.0)
                        lora_dropout = gr.Slider(label="lora_dropout", minimum=0.0, maximum=0.5, value=0.05, step=0.01)
                    lora_target_modules = gr.Textbox(
                        label="ターゲットモジュール（カンマ区切り / 正規表現）",
                        value="auto",
                        info="auto=バージョン既定値 (v1〜v3: wq,wk,wv,wo / v4: 拡散attention限定regex)。"
                             "カンマ区切り list や ^ 始まりの正規表現1本の直接指定も可能です。",
                    )
                    lora_modules_to_save = gr.Textbox(
                        label="modules_to_save（指定モジュールはLoRAなしで全パラメータ学習）",
                        value="auto",
                        info="auto=バージョン既定値 (v4: duration_predictor / その他: none)。none=無効、カンマ区切り指定可。",
                    )

                # ── Resume設定 ──
                with gr.Accordion("🔄 Resume設定", open=False):
                    lora_resume_enabled = gr.Checkbox(label="Resume（既存LoRAから再開）", value=False)
                    with gr.Row():
                        lora_resume_path = gr.Dropdown(
                            label="既存LoRAフォルダ（_full推奨）",
                            choices=_scan_lora_adapters(),
                            value=None, allow_custom_value=True, scale=4,
                        )
                        lora_resume_refresh_btn = gr.Button("🔄", scale=1)
                    lora_resume_warning = gr.Markdown(visible=False)

                    def _on_lora_resume_path_change(path):
                        if path and "_ema" in str(path):
                            return gr.update(visible=True, value=(
                                "⚠️ **_ema フォルダを選択しています。**\n\n"
                                "EMA版にはoptimizer状態・step数が含まれないため、"
                                "学習は step=0 から再スタートします。\n"
                                "学習率ウォームアップが再度かかり、学習曲線が不連続になります。\n\n"
                                "中断した学習を完全に再開する場合は **_full フォルダ** を選択してください。"
                            ))
                        return gr.update(visible=False)

                    lora_resume_path.change(
                        _on_lora_resume_path_change,
                        inputs=[lora_resume_path], outputs=[lora_resume_warning],
                    )
                    lora_resume_refresh_btn.click(
                        lambda: gr.Dropdown(choices=_scan_lora_adapters()),
                        outputs=[lora_resume_path],
                    )

                # ── 学習パラメータ ──
                with gr.Accordion("⚙️ 学習パラメータ", open=True):
                    with gr.Row():
                        lora_batch_size = gr.Slider(label="バッチサイズ", minimum=1, maximum=32, value=4, step=1)
                        lora_grad_accum = gr.Slider(label="勾配蓄積ステップ", minimum=1, maximum=16, value=1, step=1)
                    with gr.Row():
                        lora_lr = gr.Number(label="学習率", value=1e-4)
                        lora_optimizer = gr.Dropdown(
                            label="オプティマイザ", choices=["adamw", "muon", "lion", "ademamix"],
                            value="adamw",
                        )
                        lora_lr_scheduler = gr.Dropdown(
                            label="スケジューラ", choices=["none", "cosine", "wsd"], value="none",
                        )
                        lora_warmup_steps = gr.Number(label="ウォームアップステップ", value=0, precision=0)
                    with gr.Row():
                        lora_max_steps = gr.Number(label="最大学習ステップ", value=1000, precision=0)
                        lora_save_every = gr.Number(label="保存間隔", value=100, precision=0)
                        lora_log_every = gr.Number(label="ログ間隔", value=10, precision=0)
                    with gr.Row():
                        lora_grad_checkpoint = gr.Checkbox(
                            label="勾配チェックポイントを有効化（VRAM削減・再計算で約20%低速）",
                            value=False,
                        )
                        lora_grad_ckpt_store_every = gr.Number(
                            label="勾配チェックポイント: 活性化保持の間隔N（0=全ブロック再計算）",
                            value=0, precision=0,
                            info="1/Nブロックごとに活性化を保持し再計算を削減するVRAM最適化（全バージョン適用可）。0=従来動作。勾配チェックポイント有効時のみ機能します。",
                        )

                # ── EMA設定 ──
                with gr.Accordion("📊 EMA設定", open=False):
                    with gr.Row():
                        lora_use_ema = gr.Checkbox(label="EMAを有効化", value=True)
                        lora_ema_decay = gr.Number(label="EMA減衰率", value=0.9999)

                # ── バリデーション設定 ──
                with gr.Accordion("✅ バリデーション設定", open=False):
                    with gr.Row():
                        lora_valid_ratio = gr.Slider(label="バリデーション分割比率", minimum=0.0, maximum=0.5, value=0.0, step=0.01)
                        lora_valid_every = gr.Number(label="バリデーション実行間隔", value=100, precision=0)

                # ── Early Stopping ──
                with gr.Accordion("🛑 Early Stopping設定", open=False):
                    with gr.Row():
                        lora_early_stopping = gr.Checkbox(label="Early Stoppingを有効化", value=False)
                        lora_es_patience = gr.Number(label="パティエンス", value=3, precision=0)
                        lora_es_min_delta = gr.Number(label="最小悪化量", value=0.01)

                # ── ローカルメトリクスログ設定 ──
                with gr.Accordion("📊 ローカルメトリクスログ設定", open=False):
                    gr.Markdown("*有効化するとlogsフォルダに`lora_metrics_log.jsonl`を書き出し、GUI上のグラフにリアルタイム反映します（クラウド不要）。*")
                    with gr.Row():
                        lora_wandb_enabled = gr.Checkbox(label="ローカルメトリクスログを有効化", value=False)
                    lora_wandb_project  = gr.Textbox(value="", visible=False)
                    lora_wandb_run_name = gr.Textbox(value="", visible=False)

                lora_seed = gr.Number(label="乱数シード", value=0, precision=0)

                gr.Markdown("### 📋 実行コマンドプレビュー")
                lora_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

                with gr.Row():
                    lora_start_btn = gr.Button("▶️ LoRA学習開始", variant="primary", size="lg")
                    lora_stop_btn = gr.Button("⏹️ 停止", variant="stop")
                lora_train_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

                gr.Markdown("### 📈 学習ログ・グラフ")
                with gr.Row():
                    lora_log_interval = gr.Slider(label="自動更新間隔（秒）", minimum=2, maximum=60, value=5, step=1, scale=3)
                    lora_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)
                lora_log_text = gr.Textbox(label="LoRA学習ログ（末尾200行）", interactive=False, lines=15, max_lines=15)

                if _PANDAS_AVAILABLE:
                    gr.Markdown("*ログ・グラフは自動更新されます（手動更新ボタンでも即時反映可）。*")
                    _lora_empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                    _lora_empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                    with gr.Row():
                        lora_loss_plot = gr.LinePlot(
                            value=_lora_empty_train,
                            label="Train Loss",
                            x="step", y="loss",
                            height=300,
                        )
                        lora_rf_loss_plot = gr.LinePlot(
                            value=_lora_empty_train,
                            label="Train RF Loss",
                            x="step", y="rf_loss",
                            height=300,
                        )
                    with gr.Row():
                        lora_valid_loss_plot = gr.LinePlot(
                            value=_lora_empty_valid,
                            label="Valid Loss",
                            x="step", y="loss",
                            height=300,
                        )
                        lora_lr_plot = gr.LinePlot(
                            value=_lora_empty_train,
                            label="学習率曲線",
                            x="step", y="lr",
                            height=300,
                        )
                else:
                    gr.Markdown(
                        "⚠️ **グラフ表示には `pandas` が必要です。**\n"
                        "`pip install pandas` を実行後に再起動してください。"
                    )

                # ── イベント配線 ──
                _lora_exec_inputs = [
                    lora_base_model, lora_manifest, lora_output_dir, lora_run_name,
                    lora_rank, lora_alpha, lora_dropout, lora_target_modules,
                    lora_save_mode, lora_attention_backend,
                    lora_early_stopping, lora_es_patience, lora_es_min_delta,
                    lora_use_ema, lora_ema_decay,
                    lora_resume_enabled, lora_resume_path,
                    lora_batch_size, lora_grad_accum, lora_lr, lora_optimizer,
                    lora_lr_scheduler, lora_warmup_steps,
                    lora_max_steps, lora_save_every, lora_log_every,
                    lora_valid_ratio, lora_valid_every,
                    lora_wandb_enabled, lora_wandb_project, lora_wandb_run_name,
                    lora_seed,
                    lora_model_version, lora_modules_to_save,
                    lora_grad_checkpoint, lora_grad_ckpt_store_every,
                    lora_resource_logging,
                ]

                # プリセット読み込み・保存対象コンポーネント
                # （base_model / manifest / output_dir / run_name はパス依存のため読み込み対象外）
                _lora_preset_outputs = [
                    lora_rank, lora_alpha, lora_dropout, lora_target_modules,
                    lora_save_mode, lora_attention_backend,
                    lora_early_stopping, lora_es_patience, lora_es_min_delta,
                    lora_use_ema, lora_ema_decay,
                    lora_batch_size, lora_grad_accum, lora_lr, lora_optimizer,
                    lora_lr_scheduler, lora_warmup_steps,
                    lora_max_steps, lora_save_every, lora_log_every,
                    lora_valid_ratio, lora_valid_every,
                    lora_wandb_enabled, lora_wandb_project, lora_wandb_run_name,
                    lora_seed,
                    lora_model_version, lora_modules_to_save,
                    lora_grad_checkpoint, lora_grad_ckpt_store_every,
                    lora_resource_logging,
                ]

                def _update_lora_cmd(*args):
                    try:
                        return " ".join(_build_lora_train_command(*args))
                    except Exception as e:
                        return f"(プレビュー生成エラー: {e})"

                for comp in [lora_base_model, lora_manifest, lora_output_dir, lora_run_name,
                              lora_rank, lora_alpha, lora_dropout, lora_target_modules,
                              lora_model_version, lora_modules_to_save,
                              lora_save_mode, lora_attention_backend,
                              lora_use_ema, lora_ema_decay, lora_max_steps,
                              lora_grad_checkpoint, lora_resource_logging]:
                    comp.change(_update_lora_cmd, inputs=_lora_exec_inputs, outputs=[lora_cmd_preview])

                # プリセット読み込み・更新・保存
                lora_preset_dropdown.change(
                    _load_lora_preset,
                    inputs=[lora_preset_dropdown],
                    outputs=_lora_preset_outputs,
                )
                lora_preset_refresh_btn.click(
                    lambda: gr.Dropdown(choices=_scan_lora_configs(), value=None),
                    outputs=[lora_preset_dropdown],
                )
                lora_preset_save_btn.click(
                    _save_lora_preset,
                    inputs=[lora_preset_name_input] + _lora_exec_inputs,
                    outputs=[lora_preset_status],
                )

                lora_base_refresh_btn.click(
                    lambda: gr.Dropdown(choices=_scan_checkpoints(), value=(_scan_checkpoints() or [None])[-1]),
                    outputs=[lora_base_model],
                )
                lora_manifest_refresh_btn.click(
                    lambda: gr.Dropdown(choices=_scan_manifests(), value=(_scan_manifests() or [None])[-1]),
                    outputs=[lora_manifest],
                )
                lora_start_btn.click(_start_lora_train, inputs=_lora_exec_inputs,
                                     outputs=[lora_train_status, lora_cmd_preview])
                lora_stop_btn.click(_stop_lora_train, outputs=[lora_train_status])

                if _PANDAS_AVAILABLE:
                    def _do_lora_refresh():
                        log = _read_lora_train_log()
                        df_train, df_valid = _parse_lora_log_metrics()
                        if df_train is None:
                            df_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                        if df_valid is None:
                            df_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                        return log, df_train, df_train, df_valid, df_train

                    lora_log_refresh_btn.click(
                        _do_lora_refresh,
                        outputs=[lora_log_text, lora_loss_plot, lora_rf_loss_plot, lora_valid_loss_plot, lora_lr_plot],
                    )
                    _lora_timer = gr.Timer(value=5, active=True)
                    _lora_timer.tick(
                        _do_lora_refresh,
                        outputs=[lora_log_text, lora_loss_plot, lora_rf_loss_plot, lora_valid_loss_plot, lora_lr_plot],
                    )
                else:
                    lora_log_refresh_btn.click(_read_lora_train_log, outputs=[lora_log_text])
                    _lora_timer = gr.Timer(value=5, active=True)
                    _lora_timer.tick(_read_lora_train_log, outputs=[lora_log_text])

                lora_log_interval.change(lambda v: float(v), inputs=[lora_log_interval], outputs=[_lora_timer])

            # ═══════════════════════════════════════════════════════════════
            # タブ6: モデルマージ
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🔀 モデルマージ"):
                gr.Markdown(
                    "## モデルマージ\n"
                    "推論用モデル（EMA .pt / .safetensors）同士をマージして新しいモデルを生成します。\n\n"
                    "> **対応形式**: `_ema.pt` / `.safetensors`（推論用のみ）"
                )

                initial_merge_ckpts = _merge_scan()
                default_base_path   = get_default_base_path()

                with gr.Row():
                    merge_ckpt_a = gr.Dropdown(
                        label="モデルA",
                        choices=initial_merge_ckpts,
                        value=initial_merge_ckpts[-1] if initial_merge_ckpts else None,
                        allow_custom_value=True, scale=4,
                    )
                    merge_refresh_a = gr.Button("🔄", scale=1)

                with gr.Row():
                    merge_ckpt_b = gr.Dropdown(
                        label="モデルB",
                        choices=initial_merge_ckpts,
                        value=initial_merge_ckpts[0] if len(initial_merge_ckpts) > 1 else None,
                        allow_custom_value=True, scale=4,
                    )
                    merge_refresh_b = gr.Button("🔄", scale=1)

                with gr.Accordion("⚙️ 基本マージ設定", open=True):
                    merge_method = gr.Dropdown(
                        label="マージ手法",
                        choices=["weighted_average", "slerp", "task_arithmetic"],
                        value="weighted_average",
                        info="weighted_average: 安定・高速 / slerp: ノルム保持 / task_arithmetic: ベースモデル必要",
                    )

                    with gr.Row():
                        merge_alpha = gr.Slider(
                            label="α（モデルAの割合）",
                            minimum=0.0, maximum=1.0, value=0.5, step=0.01,
                            info="Weighted Average / SLERP で使用",
                        )

                    with gr.Group() as ta_group:
                        gr.Markdown("**Task Arithmetic 設定**")
                        with gr.Row():
                            merge_lambda_a = gr.Slider(
                                label="λA（モデルAタスクベクトルの重み）",
                                minimum=0.0, maximum=1.0, value=0.5, step=0.01,
                            )
                            merge_lambda_b = gr.Slider(
                                label="λB（モデルBタスクベクトルの重み）",
                                minimum=0.0, maximum=1.0, value=0.5, step=0.01,
                                info="λA + λB は自動的に合計1.0に正規化されます",
                            )
                        with gr.Row():
                            merge_base_ta = gr.Dropdown(
                                label="ベースモデル（Task Arithmetic用）",
                                choices=initial_merge_ckpts,
                                value=default_base_path if default_base_path in initial_merge_ckpts else (initial_merge_ckpts[0] if initial_merge_ckpts else None),
                                allow_custom_value=True, scale=4,
                            )
                            merge_refresh_base = gr.Button("🔄", scale=1)

                    def _on_method_change(method):
                        visible = method == "task_arithmetic"
                        return gr.update(visible=visible)
                    merge_method.change(_on_method_change, inputs=[merge_method], outputs=[ta_group])

                with gr.Accordion("🧩 部分マージ（グループごとに手法を選択）", open=False):
                    gr.Markdown(
                        "有効にすると、レイヤーグループごとに異なるマージ手法を設定できます。\n"
                        "- **text**: テキストエンコーダ・TextBlock・JointAttentionのテキストKV\n"
                        "- **speaker**: 話者エンコーダ・JointAttentionの話者KV\n"
                        "- **diffusion_core**: DiffusionBlock本体（Attention/MLP/AdaLN）・cond_module\n"
                        "- **io**: in_proj / out_norm / out_proj"
                    )
                    use_partial = gr.Checkbox(label="部分マージを有効にする", value=False)

                    _method_choices = ["weighted_average", "slerp", "task_arithmetic"]

                    with gr.Group():
                        gr.Markdown("#### テキスト応答性グループ（text）")
                        with gr.Row():
                            pg_text_method  = gr.Dropdown(choices=_method_choices, value="weighted_average", label="手法")
                            pg_text_alpha   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            pg_text_lam_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            pg_text_lam_b   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        gr.Markdown("#### 話者表現グループ（speaker）")
                        with gr.Row():
                            pg_spk_method   = gr.Dropdown(choices=_method_choices, value="weighted_average", label="手法")
                            pg_spk_alpha    = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            pg_spk_lam_a    = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            pg_spk_lam_b    = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        gr.Markdown("#### 拡散コアグループ（diffusion_core）")
                        with gr.Row():
                            pg_diff_method  = gr.Dropdown(choices=_method_choices, value="weighted_average", label="手法")
                            pg_diff_alpha   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            pg_diff_lam_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            pg_diff_lam_b   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        gr.Markdown("#### 入出力グループ（io）")
                        with gr.Row():
                            pg_io_method    = gr.Dropdown(choices=_method_choices, value="weighted_average", label="手法")
                            pg_io_alpha     = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            pg_io_lam_a     = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            pg_io_lam_b     = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                with gr.Accordion("💉 LoRA的差分注入（オプション）", open=False):
                    gr.Markdown(
                        "ベースモデルに対してドナーモデルの差分を指定スケールで注入します。\n"
                        "`result = base + scale × (donor − base)`\n\n"
                        "注入対象グループを選択してください。"
                    )
                    use_lora = gr.Checkbox(label="LoRA的差分注入を有効にする", value=False)

                    with gr.Row():
                        lora_base = gr.Dropdown(
                            label="ベースモデル",
                            choices=initial_merge_ckpts,
                            value=default_base_path if default_base_path in initial_merge_ckpts else (initial_merge_ckpts[0] if initial_merge_ckpts else None),
                            allow_custom_value=True, scale=4,
                        )
                        lora_refresh_base = gr.Button("🔄", scale=1)

                    with gr.Row():
                        lora_donor = gr.Dropdown(
                            label="ドナーモデル（差分元）",
                            choices=initial_merge_ckpts,
                            value=initial_merge_ckpts[-1] if initial_merge_ckpts else None,
                            allow_custom_value=True, scale=4,
                        )
                        lora_refresh_donor = gr.Button("🔄", scale=1)

                    lora_scale = gr.Slider(
                        label="注入スケール（0=ベースのみ、1=ドナーに完全置換）",
                        minimum=0.0, maximum=1.0, value=0.3, step=0.01,
                    )

                    gr.Markdown("**注入対象グループ**")
                    with gr.Row():
                        lora_grp_text     = gr.Checkbox(label="text（テキスト応答性）",  value=True)
                        lora_grp_speaker  = gr.Checkbox(label="speaker（話者表現）",     value=True)
                        lora_grp_diffusion= gr.Checkbox(label="diffusion_core（拡散コア）", value=False)
                        lora_grp_io       = gr.Checkbox(label="io（入出力）",            value=False)

                with gr.Accordion("💾 出力設定", open=True):
                    with gr.Row():
                        merge_output_format = gr.Dropdown(
                            label="保存形式",
                            choices=[".safetensors", ".pt"],
                            value=".safetensors",
                            info=".safetensors=推論用（推奨）/ .pt=PyTorch標準形式",
                            scale=1,
                        )
                        merge_output_dir = gr.Textbox(
                            label="保存先フォルダ（空欄=checkpoints/merged/）",
                            value="",
                            placeholder=str(CHECKPOINTS_DIR / "merged"),
                            scale=3,
                        )

                merge_run_btn = gr.Button("🔀 マージ実行", variant="primary", size="lg")
                merge_status  = gr.Textbox(label="実行結果", interactive=False, lines=10)

                def _rescan_merge():
                    ckpts = _merge_scan()
                    val = ckpts[-1] if ckpts else None
                    return gr.Dropdown(choices=ckpts, value=val)

                merge_refresh_a.click(_rescan_merge, outputs=[merge_ckpt_a])
                merge_refresh_b.click(_rescan_merge, outputs=[merge_ckpt_b])
                merge_refresh_base.click(_rescan_merge, outputs=[merge_base_ta])
                lora_refresh_base.click(_rescan_merge, outputs=[lora_base])
                lora_refresh_donor.click(_rescan_merge, outputs=[lora_donor])

                _merge_inputs = [
                    merge_ckpt_a, merge_ckpt_b,
                    merge_method, merge_alpha,
                    merge_lambda_a, merge_lambda_b, merge_base_ta,
                    use_partial,
                    pg_text_method,  pg_text_alpha,  pg_text_lam_a,  pg_text_lam_b,
                    pg_spk_method,   pg_spk_alpha,   pg_spk_lam_a,   pg_spk_lam_b,
                    pg_diff_method,  pg_diff_alpha,  pg_diff_lam_a,  pg_diff_lam_b,
                    pg_io_method,    pg_io_alpha,    pg_io_lam_a,    pg_io_lam_b,
                    use_lora,
                    lora_base, lora_donor, lora_scale,
                    lora_grp_text, lora_grp_speaker, lora_grp_diffusion, lora_grp_io,
                    merge_output_format, merge_output_dir,
                ]
                merge_run_btn.click(_run_merge_ui, inputs=_merge_inputs, outputs=[merge_status])


            # ═══════════════════════════════════════════════════════════════
            # タブ7: LoRAマージ
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🧬 LoRAマージ"):
                gr.Markdown("## LoRAマージ")

                initial_lm_adapters = scan_lora_adapters_for_merge()
                initial_lm_ckpts    = _merge_scan()
                default_lm_base     = get_default_base_path()

                with gr.Tabs():

                    # ─────────────────────────────────────────────────────
                    # サブタブ1: 通常LoRAマージ（アダプタ同士）
                    # ─────────────────────────────────────────────────────
                    with gr.Tab("🔀 通常LoRAマージ"):
                        gr.Markdown(
                            "## 通常LoRAマージ\n"
                            "LoRAアダプタ同士をマージして新しいLoRAアダプタを生成します。\n"
                            "ベースモデルへの焼き込みは行いません。\n\n"
                            "> **出力**: `lora/lora_merged_*/` フォルダ（推論タブで直接使用可）"
                        )

                        with gr.Row():
                            ll_adapter_a = gr.Dropdown(
                                label="アダプタA",
                                choices=["（なし）"] + initial_lm_adapters,
                                value=initial_lm_adapters[0] if initial_lm_adapters else "（なし）",
                                allow_custom_value=True, scale=4,
                            )
                            ll_ver_a   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                            ll_ref_a   = gr.Button("🔄", scale=1)

                        with gr.Row():
                            ll_adapter_b = gr.Dropdown(
                                label="アダプタB",
                                choices=["（なし）"] + initial_lm_adapters,
                                value=initial_lm_adapters[1] if len(initial_lm_adapters) > 1 else "（なし）",
                                allow_custom_value=True, scale=4,
                            )
                            ll_ver_b   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                            ll_ref_b   = gr.Button("🔄", scale=1)

                        with gr.Accordion("⚙️ マージ設定", open=True):
                            ll_method = gr.Dropdown(
                                label="マージ手法",
                                choices=["weighted_average", "slerp", "task_arithmetic"],
                                value="weighted_average",
                                info="weighted_average: 安定 / slerp: ノルム保持 / task_arithmetic: ベースアダプタ必要",
                            )
                            with gr.Row():
                                ll_alpha    = gr.Slider(label="α（アダプタAの割合）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                            with gr.Group() as ll_ta_group:
                                gr.Markdown("**Task Arithmetic 設定**")
                                with gr.Row():
                                    ll_lambda_a = gr.Slider(label="λA", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                                    ll_lambda_b = gr.Slider(label="λB（自動正規化）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                                with gr.Row():
                                    ll_base_adapter = gr.Dropdown(
                                        label="ベースアダプタ（Task Arithmetic用）",
                                        choices=["（なし）"] + initial_lm_adapters,
                                        value="（なし）",
                                        allow_custom_value=True, scale=4,
                                    )
                                    ll_ref_base = gr.Button("🔄", scale=1)

                        with gr.Accordion("🧩 部分マージ（グループ別手法）", open=False):
                            gr.Markdown(
                                "有効にすると、レイヤーグループごとに異なる手法でマージできます。\n"
                                "上の「マージ設定」より優先されます。"
                            )
                            ll_use_partial = gr.Checkbox(label="部分マージを有効にする", value=False)
                            _ll_mc = ["weighted_average", "slerp", "task_arithmetic"]
                            with gr.Group():
                                gr.Markdown("#### text グループ")
                                with gr.Row():
                                    ll_pg_text_m = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                                    ll_pg_text_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                    ll_pg_text_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                    ll_pg_text_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                gr.Markdown("#### speaker グループ")
                                with gr.Row():
                                    ll_pg_spk_m  = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                                    ll_pg_spk_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                    ll_pg_spk_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                    ll_pg_spk_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                gr.Markdown("#### diffusion_core グループ")
                                with gr.Row():
                                    ll_pg_diff_m = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                                    ll_pg_diff_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                    ll_pg_diff_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                    ll_pg_diff_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                gr.Markdown("#### io グループ")
                                with gr.Row():
                                    ll_pg_io_m   = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                                    ll_pg_io_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                    ll_pg_io_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                    ll_pg_io_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        with gr.Accordion("💾 出力設定", open=True):
                            ll_output_dir = gr.Textbox(
                                label="保存先フォルダ（空欄=lora/lora_merged_*/）",
                                value="",
                                placeholder=str(Path(__file__).resolve().parent / "lora" / "lora_merged_*"),
                            )

                        ll_run_btn = gr.Button("🔀 LoRAマージ実行", variant="primary", size="lg")
                        ll_status  = gr.Textbox(label="実行結果", interactive=False, lines=10)

                        # ── イベント ──
                        def _ll_rescan():
                            ads = scan_lora_adapters_for_merge()
                            return gr.Dropdown(choices=["（なし）"] + ads)

                        def _ll_ver(v):
                            if not v or str(v).strip() in ("", "（なし）"):
                                return ""
                            return peek_adapter_version(str(v).strip())

                        def _ll_method_change(m):
                            return gr.update(visible=(m == "task_arithmetic"))

                        ll_ref_a.click(_ll_rescan, outputs=[ll_adapter_a])
                        ll_ref_b.click(_ll_rescan, outputs=[ll_adapter_b])
                        ll_ref_base.click(_ll_rescan, outputs=[ll_base_adapter])
                        ll_adapter_a.change(_ll_ver, inputs=[ll_adapter_a], outputs=[ll_ver_a])
                        ll_adapter_b.change(_ll_ver, inputs=[ll_adapter_b], outputs=[ll_ver_b])
                        ll_method.change(_ll_method_change, inputs=[ll_method], outputs=[ll_ta_group])

                        def _run_ll_merge_ui(
                            adapter_a, adapter_b,
                            method, alpha, lambda_a, lambda_b, base_adapter,
                            use_partial,
                            pg_text_m, pg_text_a, pg_text_la, pg_text_lb,
                            pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb,
                            pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb,
                            pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb,
                            output_dir,
                        ) -> str:
                            if str(adapter_a).strip() in ("", "（なし）"):
                                return "❌ アダプタAを選択してください。"
                            if str(adapter_b).strip() in ("", "（なし）"):
                                return "❌ アダプタBを選択してください。"

                            def _norm(a, b):
                                t = float(a) + float(b)
                                return (float(a)/t, float(b)/t) if t > 0 else (0.5, 0.5)

                            gm = None
                            if use_partial:
                                def _gc(m, al, la, lb):
                                    if m == "task_arithmetic":
                                        na, nb = _norm(la, lb)
                                        return {"method": m, "lambda_a": na, "lambda_b": nb}
                                    return {"method": m, "alpha": float(al)}
                                gm = {
                                    "text":          _gc(pg_text_m, pg_text_a, pg_text_la, pg_text_lb),
                                    "speaker":       _gc(pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb),
                                    "diffusion_core":_gc(pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb),
                                    "io":            _gc(pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb),
                                }

                            ba = str(base_adapter).strip()
                            ba = None if ba in ("", "（なし）") else ba
                            la_n, lb_n = _norm(lambda_a, lambda_b)

                            _, msg = run_lora_lora_merge(
                                adapter_dir_a=str(adapter_a).strip(),
                                adapter_dir_b=str(adapter_b).strip(),
                                method=str(method),
                                alpha=float(alpha),
                                lambda_a=la_n,
                                lambda_b=lb_n,
                                base_adapter_dir=ba,
                                use_partial=bool(use_partial),
                                group_methods=gm,
                                output_dir=str(output_dir).strip() or None,
                            )
                            return msg

                        _ll_inputs = [
                            ll_adapter_a, ll_adapter_b,
                            ll_method, ll_alpha, ll_lambda_a, ll_lambda_b, ll_base_adapter,
                            ll_use_partial,
                            ll_pg_text_m, ll_pg_text_a, ll_pg_text_la, ll_pg_text_lb,
                            ll_pg_spk_m,  ll_pg_spk_a,  ll_pg_spk_la,  ll_pg_spk_lb,
                            ll_pg_diff_m, ll_pg_diff_a, ll_pg_diff_la, ll_pg_diff_lb,
                            ll_pg_io_m,   ll_pg_io_a,   ll_pg_io_la,   ll_pg_io_lb,
                            ll_output_dir,
                        ]
                        ll_run_btn.click(_run_ll_merge_ui, inputs=_ll_inputs, outputs=[ll_status])

                    # ─────────────────────────────────────────────────────
                    # サブタブ2: 本体モデルマージ（焼き込み）
                    # ─────────────────────────────────────────────────────
                    with gr.Tab("🔥 本体モデルマージ（焼き込み）"):
                        gr.Markdown(
                            "## 本体モデルマージ（焼き込み）\n"
                            "LoRAアダプタをベースモデルに焼き込み、マージ済みモデルを生成します。\n\n"
                            "> **出力**: `checkpoints/lora_merged/` フォルダ（推論タブで直接使用可）"
                        )

                        with gr.Row():
                            lm_base_model = gr.Dropdown(
                                label="ベースモデル (.pt / .safetensors)",
                                choices=initial_lm_ckpts,
                                value=default_lm_base if default_lm_base in initial_lm_ckpts else (initial_lm_ckpts[-1] if initial_lm_ckpts else None),
                                allow_custom_value=True, scale=4,
                            )
                            lm_refresh_base = gr.Button("🔄", scale=1)

                        with gr.Accordion("🅰️ アダプタA（必須）", open=True):
                            with gr.Row():
                                lm_adapter_a1 = gr.Dropdown(
                                    label="アダプタA-1",
                                    choices=["（なし）"] + initial_lm_adapters,
                                    value=initial_lm_adapters[0] if initial_lm_adapters else "（なし）",
                                    allow_custom_value=True, scale=4,
                                )
                                lm_scale_a1 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                                lm_ver_a1   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                                lm_ref_a1   = gr.Button("🔄", scale=1)
                            with gr.Row():
                                lm_adapter_a2 = gr.Dropdown(
                                    label="アダプタA-2（省略可）",
                                    choices=["（なし）"] + initial_lm_adapters,
                                    value="（なし）",
                                    allow_custom_value=True, scale=4,
                                )
                                lm_scale_a2 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                                lm_ver_a2   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                                lm_ref_a2   = gr.Button("🔄", scale=1)
                            with gr.Accordion("🧩 部分焼き込みA", open=False):
                                lm_use_pbake_a = gr.Checkbox(label="部分焼き込みAを有効にする", value=False)
                                with gr.Row():
                                    lm_pbake_a_text  = gr.Checkbox(label="text",           value=True)
                                    lm_pbake_a_spk   = gr.Checkbox(label="speaker",        value=True)
                                    lm_pbake_a_diff  = gr.Checkbox(label="diffusion_core", value=True)
                                    lm_pbake_a_io    = gr.Checkbox(label="io",             value=True)

                        with gr.Accordion("🔀 焼き込み後マージ（オプション）", open=False):
                            lm_post_method = gr.Dropdown(
                                label="マージ手法",
                                choices=["none", "weighted_average", "slerp", "task_arithmetic"],
                                value="none",
                                info="none=焼き込みのみ",
                            )
                            with gr.Group() as lm_post_group:
                                with gr.Row():
                                    lm_post_alpha = gr.Slider(label="α（アダプタA側の割合）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                                with gr.Row():
                                    lm_post_lam_a = gr.Slider(label="λA", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                                    lm_post_lam_b = gr.Slider(label="λB", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                                with gr.Row():
                                    lm_post_base = gr.Dropdown(
                                        label="Task Arithmetic用ベースモデル（省略時=ベースモデルと同じ）",
                                        choices=["（省略）"] + initial_lm_ckpts,
                                        value="（省略）",
                                        allow_custom_value=True, scale=4,
                                    )
                                    lm_ref_post_base = gr.Button("🔄", scale=1)

                            with gr.Group() as lm_adp_b_group:
                                gr.Markdown("**アダプタB**")
                                with gr.Row():
                                    lm_adapter_b1 = gr.Dropdown(
                                        label="アダプタB-1",
                                        choices=["（なし）"] + initial_lm_adapters,
                                        value="（なし）",
                                        allow_custom_value=True, scale=4,
                                    )
                                    lm_scale_b1 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                                    lm_ver_b1   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                                    lm_ref_b1   = gr.Button("🔄", scale=1)
                                with gr.Row():
                                    lm_adapter_b2 = gr.Dropdown(
                                        label="アダプタB-2（省略可）",
                                        choices=["（なし）"] + initial_lm_adapters,
                                        value="（なし）",
                                        allow_custom_value=True, scale=4,
                                    )
                                    lm_scale_b2 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                                    lm_ver_b2   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                                    lm_ref_b2   = gr.Button("🔄", scale=1)
                                with gr.Accordion("🧩 部分焼き込みB", open=False):
                                    lm_use_pbake_b = gr.Checkbox(label="部分焼き込みBを有効にする", value=False)
                                    with gr.Row():
                                        lm_pbake_b_text = gr.Checkbox(label="text",           value=True)
                                        lm_pbake_b_spk  = gr.Checkbox(label="speaker",        value=True)
                                        lm_pbake_b_diff = gr.Checkbox(label="diffusion_core", value=True)
                                        lm_pbake_b_io   = gr.Checkbox(label="io",             value=True)

                            with gr.Accordion("🧩 部分マージ（焼き込み後・グループ別）", open=False):
                                lm_use_partial = gr.Checkbox(label="部分マージを有効にする", value=False)
                                _lm_mc = ["weighted_average", "slerp", "task_arithmetic"]
                                with gr.Group():
                                    gr.Markdown("#### text グループ")
                                    with gr.Row():
                                        lm_pg_text_m = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                        lm_pg_text_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                        lm_pg_text_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                        lm_pg_text_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                    gr.Markdown("#### speaker グループ")
                                    with gr.Row():
                                        lm_pg_spk_m  = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                        lm_pg_spk_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                        lm_pg_spk_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                        lm_pg_spk_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                    gr.Markdown("#### diffusion_core グループ")
                                    with gr.Row():
                                        lm_pg_diff_m = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                        lm_pg_diff_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                        lm_pg_diff_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                        lm_pg_diff_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                                    gr.Markdown("#### io グループ")
                                    with gr.Row():
                                        lm_pg_io_m   = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                        lm_pg_io_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                        lm_pg_io_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                        lm_pg_io_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        with gr.Accordion("💾 出力設定", open=True):
                            with gr.Row():
                                lm_output_format = gr.Dropdown(
                                    label="保存形式",
                                    choices=[".safetensors", ".pt"],
                                    value=".safetensors",
                                    scale=1,
                                )
                                lm_output_dir = gr.Textbox(
                                    label="保存先フォルダ（空欄=checkpoints/lora_merged/）",
                                    value="",
                                    placeholder=str(CHECKPOINTS_DIR / "lora_merged"),
                                    scale=3,
                                )

                        lm_run_btn = gr.Button("🔥 焼き込みマージ実行", variant="primary", size="lg")
                        lm_status  = gr.Textbox(label="実行結果", interactive=False, lines=12)

                        # ── イベント ──
                        def _lm_rescan_ckpts():
                            ckpts = _merge_scan()
                            return gr.Dropdown(choices=ckpts, value=ckpts[-1] if ckpts else None)

                        def _lm_rescan_adapters():
                            ads = scan_lora_adapters_for_merge()
                            return gr.Dropdown(choices=["（なし）"] + ads)

                        def _lm_ver(v):
                            if not v or str(v).strip() in ("", "（なし）"):
                                return ""
                            return peek_adapter_version(str(v).strip())

                        def _lm_post_method_change(m):
                            vis = m != "none"
                            return gr.update(visible=vis), gr.update(visible=vis)

                        lm_refresh_base.click(_lm_rescan_ckpts, outputs=[lm_base_model])
                        lm_ref_a1.click(_lm_rescan_adapters, outputs=[lm_adapter_a1])
                        lm_ref_a2.click(_lm_rescan_adapters, outputs=[lm_adapter_a2])
                        lm_ref_b1.click(_lm_rescan_adapters, outputs=[lm_adapter_b1])
                        lm_ref_b2.click(_lm_rescan_adapters, outputs=[lm_adapter_b2])
                        lm_ref_post_base.click(_lm_rescan_ckpts, outputs=[lm_post_base])
                        lm_adapter_a1.change(_lm_ver, inputs=[lm_adapter_a1], outputs=[lm_ver_a1])
                        lm_adapter_a2.change(_lm_ver, inputs=[lm_adapter_a2], outputs=[lm_ver_a2])
                        lm_adapter_b1.change(_lm_ver, inputs=[lm_adapter_b1], outputs=[lm_ver_b1])
                        lm_adapter_b2.change(_lm_ver, inputs=[lm_adapter_b2], outputs=[lm_ver_b2])
                        lm_post_method.change(
                            _lm_post_method_change, inputs=[lm_post_method],
                            outputs=[lm_post_group, lm_adp_b_group],
                        )

                        def _run_lm_bake_ui(
                            base_model,
                            adapter_a1, scale_a1, adapter_a2, scale_a2,
                            use_pbake_a, pbake_a_text, pbake_a_spk, pbake_a_diff, pbake_a_io,
                            post_method, post_alpha, post_lam_a, post_lam_b, post_base,
                            adapter_b1, scale_b1, adapter_b2, scale_b2,
                            use_pbake_b, pbake_b_text, pbake_b_spk, pbake_b_diff, pbake_b_io,
                            use_partial,
                            pg_text_m, pg_text_a, pg_text_la, pg_text_lb,
                            pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb,
                            pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb,
                            pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb,
                            output_format, output_dir,
                        ) -> str:
                            def _norm(a, b):
                                t = float(a) + float(b)
                                return (float(a)/t, float(b)/t) if t > 0 else (0.5, 0.5)

                            dirs_a, scales_a = [], []
                            for ad, sc in [(adapter_a1, scale_a1), (adapter_a2, scale_a2)]:
                                if str(ad).strip() not in ("", "（なし）"):
                                    dirs_a.append(str(ad).strip()); scales_a.append(float(sc))
                            if not dirs_a:
                                return "❌ アダプタA-1を選択してください。"

                            dirs_b, scales_b = [], []
                            for ad, sc in [(adapter_b1, scale_b1), (adapter_b2, scale_b2)]:
                                if str(ad).strip() not in ("", "（なし）"):
                                    dirs_b.append(str(ad).strip()); scales_b.append(float(sc))

                            gb_a = {
                                "text": bool(pbake_a_text), "speaker": bool(pbake_a_spk),
                                "diffusion_core": bool(pbake_a_diff), "io": bool(pbake_a_io),
                            } if use_pbake_a else None
                            gb_b = {
                                "text": bool(pbake_b_text), "speaker": bool(pbake_b_spk),
                                "diffusion_core": bool(pbake_b_diff), "io": bool(pbake_b_io),
                            } if use_pbake_b else None

                            gm = None
                            if use_partial:
                                def _gc(m, al, la, lb):
                                    if m == "task_arithmetic":
                                        na, nb = _norm(la, lb)
                                        return {"method": m, "lambda_a": na, "lambda_b": nb}
                                    return {"method": m, "alpha": float(al)}
                                gm = {
                                    "text":          _gc(pg_text_m, pg_text_a, pg_text_la, pg_text_lb),
                                    "speaker":       _gc(pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb),
                                    "diffusion_core":_gc(pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb),
                                    "io":            _gc(pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb),
                                }

                            pb_str = str(post_base).strip()
                            pb = None if pb_str in ("", "（省略）") else pb_str
                            lam_a_n, lam_b_n = _norm(post_lam_a, post_lam_b)

                            _, msg = run_lora_merge(
                                base_path=str(base_model),
                                adapter_dirs_a=dirs_a, adapter_scales_a=scales_a,
                                adapter_dirs_b=dirs_b or None,
                                adapter_scales_b=scales_b or None,
                                post_merge_method=str(post_method),
                                post_alpha=float(post_alpha),
                                post_lambda_a=lam_a_n, post_lambda_b=lam_b_n,
                                post_base_path=pb,
                                use_partial=bool(use_partial), group_methods=gm,
                                use_partial_bake_a=bool(use_pbake_a), group_bake_a=gb_a,
                                use_partial_bake_b=bool(use_pbake_b), group_bake_b=gb_b,
                                output_format="safetensors" if output_format == ".safetensors" else "pt",
                                output_dir=str(output_dir).strip() or None,
                            )
                            return msg

                        _lm_inputs = [
                            lm_base_model,
                            lm_adapter_a1, lm_scale_a1, lm_adapter_a2, lm_scale_a2,
                            lm_use_pbake_a, lm_pbake_a_text, lm_pbake_a_spk, lm_pbake_a_diff, lm_pbake_a_io,
                            lm_post_method, lm_post_alpha, lm_post_lam_a, lm_post_lam_b, lm_post_base,
                            lm_adapter_b1, lm_scale_b1, lm_adapter_b2, lm_scale_b2,
                            lm_use_pbake_b, lm_pbake_b_text, lm_pbake_b_spk, lm_pbake_b_diff, lm_pbake_b_io,
                            lm_use_partial,
                            lm_pg_text_m, lm_pg_text_a, lm_pg_text_la, lm_pg_text_lb,
                            lm_pg_spk_m,  lm_pg_spk_a,  lm_pg_spk_la,  lm_pg_spk_lb,
                            lm_pg_diff_m, lm_pg_diff_a, lm_pg_diff_la, lm_pg_diff_lb,
                            lm_pg_io_m,   lm_pg_io_a,   lm_pg_io_la,   lm_pg_io_lb,
                            lm_output_format, lm_output_dir,
                        ]
                        lm_run_btn.click(_run_lm_bake_ui, inputs=_lm_inputs, outputs=[lm_status])


            # ═══════════════════════════════════════════════════════════════
            # タブ8: チェックポイント変換
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("🔄 チェックポイント変換"):
                with gr.Tab("📦 通常チェックポイント変換"):
                    gr.Markdown(
                        "## .pt → .safetensors 変換\n"
                        "学習チェックポイント（`.pt`）を推論用の `.safetensors` 形式に変換します。\n"
                        "変換後のファイルは元の `.pt` と同じフォルダに保存されます。"
                    )

                    with gr.Row():
                        conv_input = gr.Dropdown(
                            label="変換対象の .pt ファイル",
                            choices=initial_train_ckpts,
                            value=initial_train_ckpts[-1] if initial_train_ckpts else None,
                            allow_custom_value=True, scale=4,
                        )
                        conv_refresh_btn = gr.Button("🔄 更新", scale=1)

                    conv_btn    = gr.Button("⚙️ 変換実行", variant="primary", size="lg")
                    conv_status = gr.Textbox(label="変換結果", interactive=False, lines=6)

                    conv_refresh_btn.click(
                        lambda: gr.Dropdown(choices=_scan_train_checkpoints(), value=(_scan_train_checkpoints() or [None])[-1]),
                        outputs=[conv_input],
                    )
                    conv_btn.click(_run_convert, inputs=[conv_input], outputs=[conv_status])

                with gr.Tab("🚀 LoRA変換"):
                    gr.Markdown(
                        "## LoRA Full版 → EMA版 変換\n"
                        "`_full` フォルダの EMA shadow 重みから、推論用の `_ema` フォルダを生成します。\n\n"
                        "> **必要条件**: LoRA学習時に `--save-full` と `--ema-decay` を指定して保存したチェックポイント"
                    )

                    with gr.Row():
                        lora_conv_input = gr.Dropdown(
                            label="変換対象の _full フォルダ",
                            choices=_scan_lora_full_adapters(),
                            value=(_scan_lora_full_adapters() or [None])[-1],
                            allow_custom_value=True, scale=4,
                        )
                        lora_conv_refresh_btn = gr.Button("🔄 更新", scale=1)

                    lora_conv_force = gr.Checkbox(label="既存の出力を上書き (--force)", value=False)
                    lora_conv_btn = gr.Button("⚙️ LoRA変換実行", variant="primary", size="lg")
                    lora_conv_status = gr.Textbox(label="変換結果", interactive=False, lines=8)

                    lora_conv_refresh_btn.click(
                        lambda: gr.Dropdown(choices=_scan_lora_full_adapters(), value=(_scan_lora_full_adapters() or [None])[-1]),
                        outputs=[lora_conv_input],
                    )
                    lora_conv_btn.click(
                        _run_lora_convert,
                        inputs=[lora_conv_input, lora_conv_force],
                        outputs=[lora_conv_status],
                    )

            # ═══════════════════════════════════════════════════════════════
            # タブ9: モデル量子化
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("⚖️ モデル量子化"):
                gr.Markdown(
                    "## モデル量子化\n"
                    "推論用 `.safetensors` チェックポイントを torchao 量子化チェックポイント（int8 / int4 / float8）へ変換します。\n"
                    "出力ファイルはそのまま推論タブ・推論CLIで読み込めます。\n"
                    "v5 チェックポイントと v1〜v4 チェックポイントの両方に対応しています（世代はファイルから自動判別し、v1〜v4 は旧量子化経路で処理します）。\n\n"
                    "> **前提**: torchao のインストールが必要です（`uv sync --extra quantization`）\n"
                    "> **注意**: 量子化済みチェックポイントは推論専用です。学習再開や再量子化には使用できません。\n"
                    "> 学習チェックポイント（`.pt`）が対象の場合は、先にチェックポイント変換タブで `.safetensors` へ変換してください。"
                )

                initial_quant_ckpts = _quant_scan()

                with gr.Row():
                    quant_input = gr.Dropdown(
                        label="量子化対象の .safetensors ファイル",
                        choices=initial_quant_ckpts,
                        value=initial_quant_ckpts[-1] if initial_quant_ckpts else None,
                        allow_custom_value=True, scale=4,
                    )
                    quant_refresh_btn = gr.Button("🔄 更新", scale=1)

                with gr.Row():
                    quant_method = gr.Dropdown(
                        label="量子化方式",
                        choices=list(QUANTIZATION_CLI_CHOICES),
                        value="int8-weight-only",
                        info="int8-weight-only: 推奨・品質維持 / int8-dynamic: 追加削減 / int4: 最小サイズ / float8: 学習済み大型向け",
                        scale=3,
                    )
                    quant_profile = gr.Dropdown(
                        label="量子化範囲",
                        choices=list(QUANTIZATION_PROFILES),
                        value="core",
                        info="core: トランスフォーマ本体のみ（推奨）/ all-linear: 全Linear層",
                        scale=2,
                    )

                quant_int4_group = gr.Dropdown(
                    label="INT4グループサイズ",
                    choices=[str(g) for g in INT4_GROUP_SIZES],
                    value=str(DEFAULT_INT4_GROUP_SIZE),
                    visible=False,
                    info="int4-weight-only 選択時のみ使用",
                )

                with gr.Row():
                    quant_device = gr.Dropdown(
                        label="変換デバイス",
                        choices=["auto", "cpu", "cuda", "xpu"],
                        value="auto",
                        info="変換中の一時デバイス",
                        scale=2,
                    )
                    quant_force = gr.Checkbox(
                        label="既存の出力を上書き (--force)",
                        value=False,
                        scale=1,
                    )

                quant_output_dir = gr.Textbox(
                    label="保存先フォルダ（空欄=元ファイルと同じフォルダ・ファイル名は量子化方式を付与して自動生成）",
                    value="",
                    placeholder="(自動) 元ファイルと同じフォルダ",
                )

                quant_run_btn = gr.Button("⚖️ 量子化実行", variant="primary", size="lg")
                quant_status  = gr.Textbox(label="実行結果", interactive=False, lines=10)

                def _quant_rescan():
                    ckpts = _quant_scan()
                    return gr.Dropdown(choices=ckpts, value=ckpts[-1] if ckpts else None)

                def _quant_method_change(method):
                    return gr.update(visible=(str(method) == "int4-weight-only"))

                quant_refresh_btn.click(_quant_rescan, outputs=[quant_input])
                quant_method.change(_quant_method_change, inputs=[quant_method], outputs=[quant_int4_group])

                quant_run_btn.click(
                    _run_quantize_ui,
                    inputs=[
                        quant_input, quant_method, quant_profile, quant_int4_group,
                        quant_device, quant_output_dir, quant_force,
                    ],
                    outputs=[quant_status],
                )

            # ═══════════════════════════════════════════════════════════════
            # タブ: 設定（環境情報・ライブラリチェック・システムプロンプト・外観）
            # ═══════════════════════════════════════════════════════════════
            with gr.Tab("⚙️ 設定"):
                gr.Markdown("### 環境情報・ライブラリチェック")
                gr.Markdown(
                    "python / torch / CUDA / GPU のバージョンと、任意ライブラリ"
                    "（flash_attn など）の導入状況を表示します。"
                    "flash_attn が未導入の場合は attention が SDPA バックエンドで動作します。"
                )
                env_md = gr.Markdown(_environment_report_md())
                env_refresh_btn = gr.Button("🔄 環境情報を再収集")
                env_refresh_btn.click(fn=_environment_report_md, outputs=[env_md])

                gr.Markdown("### システムプロンプトファイル")
                gr.Markdown(
                    "絵文字キャプション / 音声分析キャプション / v5音声スタイルcaptionのシステムプロンプトは"
                    "外部テキストファイルから読み込みます。空欄の場合は `gui_setting/` 内の"
                    "既定ファイルを使用します。指定パスは temp 設定ファイルに保存され、"
                    "次回起動時も復元されます。🎙️ Dataset作成タブの絵文字キャプション実行時に使用されます。"
                )
                with gr.Row():
                    emoji_prompt_file_tb = gr.Textbox(
                        label="絵文字キャプション用システムプロンプトファイル (.txt)",
                        value=_PROMPT_FILES.get("emoji", str(DEFAULT_EMOJI_PROMPT_FILE)),
                    )
                    voice_prompt_file_tb = gr.Textbox(
                        label="音声分析キャプション用システムプロンプトファイル (.txt)",
                        value=_PROMPT_FILES.get("voice", str(DEFAULT_VOICE_PROMPT_FILE)),
                    )
                    tag_prompt_file_tb = gr.Textbox(
                        label="v5音声スタイルcaption用システムプロンプトファイル (.txt)",
                        value=_PROMPT_FILES.get("tag", str(DEFAULT_TAG_PROMPT_FILE)),
                    )
                prompt_check_btn = gr.Button("📄 指定ファイルの内容を確認")
                prompt_check_md = gr.Markdown()

                def _on_prompt_path(kind: str, default_file: Path, value: str) -> None:
                    val = str(value).strip() or str(default_file)
                    _PROMPT_FILES[kind] = val
                    _remember_setting(f"{kind}_prompt_file", val)

                def _check_prompt_files(emoji_path: str, voice_path: str, tag_path: str) -> str:
                    _on_prompt_path("emoji", DEFAULT_EMOJI_PROMPT_FILE, emoji_path)
                    _on_prompt_path("voice", DEFAULT_VOICE_PROMPT_FILE, voice_path)
                    _on_prompt_path("tag", DEFAULT_TAG_PROMPT_FILE, tag_path)
                    out: list[str] = []
                    for label, kind, default_file in (
                        ("EMOJI_ANNOTATIONS", "emoji", DEFAULT_EMOJI_PROMPT_FILE),
                        ("VOICE_ANALYSIS_CAPTION_RULES", "voice", DEFAULT_VOICE_PROMPT_FILE),
                        ("TAG_CAPTION_RULES", "tag", DEFAULT_TAG_PROMPT_FILE),
                    ):
                        path = _PROMPT_FILES[kind]
                        try:
                            text = dataset_tools.load_system_prompt_file(
                                path, Path(default_file), label,
                            )
                            preview = text[:300] + ("…" if len(text) > 300 else "")
                            out.append(
                                f"**{label}** ✅ `{path}`（{len(text)}文字）\n\n```\n{preview}\n```"
                            )
                        except Exception as e:
                            out.append(f"**{label}** ❌ {e}")
                    return "\n\n".join(out)

                prompt_check_btn.click(
                    _check_prompt_files,
                    inputs=[emoji_prompt_file_tb, voice_prompt_file_tb, tag_prompt_file_tb],
                    outputs=[prompt_check_md],
                )
                emoji_prompt_file_tb.change(
                    lambda v: _on_prompt_path("emoji", DEFAULT_EMOJI_PROMPT_FILE, v),
                    inputs=[emoji_prompt_file_tb], outputs=None,
                )
                voice_prompt_file_tb.change(
                    lambda v: _on_prompt_path("voice", DEFAULT_VOICE_PROMPT_FILE, v),
                    inputs=[voice_prompt_file_tb], outputs=None,
                )
                tag_prompt_file_tb.change(
                    lambda v: _on_prompt_path("tag", DEFAULT_TAG_PROMPT_FILE, v),
                    inputs=[tag_prompt_file_tb], outputs=None,
                )

                gr.Markdown("### 外観")
                gr.Markdown(
                    "*GUIの配色を選択します。選択その場で適用され、temp設定に保存されます"
                    "（次回起動時も同じテーマが適用されます）。*"
                )
                theme_radio = gr.Radio(
                    label="テーマ",
                    choices=list(_THEME_MODE_CHOICES.keys()),
                    value=next(
                        (k for k, v in _THEME_MODE_CHOICES.items() if v == _theme_mode_key()),
                        "システム準拠",
                    ),
                )
                theme_status = gr.Markdown()

                def _on_theme_change(mode: str) -> str:
                    _remember_setting("theme_mode", mode)
                    return (
                        f"✅ 「{mode}」を適用しました。"
                        "設定は保存済みで、次回起動時にも自動適用されます。"
                    )

                theme_radio.change(
                    _on_theme_change,
                    inputs=[theme_radio],
                    outputs=[theme_status],
                    js="(mode) => { try { window.__irodoriApplyTheme(window.__irodoriThemeMap[mode]); } catch (e) {} return [mode]; }",
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS GUI")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="サーバー起動完了後にブラウザを自動的に開く",
    )
    args = parser.parse_args()

    # temp設定（gui_setting/gui_settings_temp.json）を読み込んでからUIを構築し、
    # 前回ユーザーが入力した値を復元した状態で起動する。
    _load_gui_settings()

    # システム表記（フォーク版の版数。ブラウザUIのヘッダーにも表示される）
    for _line in model_version.fork_version_lines():
        print(f"[GUI] {_line}")

    demo = build_ui()
    restored = _restore_component_values(demo)
    _attach_value_persistence(demo)
    if restored:
        print(f"[GUI] {GUI_SETTINGS_TEMP} から {restored} 件の入力値を復元しました")
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
        inbrowser=bool(args.open_browser),
        theme=gr.themes.Soft(),
        css=EMOJI_PALETTE_CSS + "\n" + TAG_HELPER_CSS,
        js=_theme_js() + "\n" + _tag_autocomplete_js(),
    )


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
