#!/usr/bin/env python3
"""LoRA差分学習スクリプト for Irodori-TTS.

train.py をベースとして LoRA 差分学習に特化。
peft ライブラリを使用し、操作面・引数仕様を train.py に最大限準拠。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from irodori_tts.legacy_v4.config import (
    ModelConfig,
    TrainConfig,
    dump_configs,
    load_experiment_yaml,
    merge_dataclass_overrides,
)
from irodori_tts.legacy_v4.dataset import LatentTextDataset, TTSCollator
from irodori_tts.legacy_v4.duration import set_duration_has_speaker_feature
from irodori_tts.legacy_v4.model import TextToLatentRFDiT
from irodori_tts import model_version
from irodori_tts.model_version import describe_model_version
from irodori_tts.legacy_v4.optim import build_optimizer_extended, build_scheduler, current_lr
from irodori_tts.legacy_v4.progress import TrainProgress
from irodori_tts.legacy_v4.rf import (
    rf_interpolate,
    rf_velocity_target,
    sample_logit_normal_t,
    sample_stratified_logit_normal_t,
)
from irodori_tts.legacy_v4.tokenizer import PretrainedTextTokenizer

# train.py から共通関数を流用
from train import (
    EMAModel,
    EarlyStopping,
    SAFETENSORS_CONFIG_META_KEY,
    SAFETENSORS_INFERENCE_CONFIG_KEYS,
    _check_model_config_compatibility,
    _load_model_state_from_checkpoint,
    apply_attention_backend,
    apply_gradient_checkpointing,
    build_text_tokenizer,
    cli_provided,
    compute_rf_loss,
    echo_style_masked_mse,
    enforce_periodic_checkpoint_limit,
    list_best_val_loss_checkpoints,
    maybe_save_best_val_loss_checkpoint,
    prune_best_val_loss_checkpoints,
    run_validation,
    set_seed,
    split_train_valid_indices,
    validate_text_backbone_dim,
)

from irodori_tts.training import resource_logging

WANDB_MODES = {"online", "offline", "disabled"}


def _log_resource_snapshot(
    model, device, label: str, *, include_params: bool = False
) -> None:
    """診断ログ（v2.60 の v5 全文参学習と同じ形式。v2.61 で --resource-logging 切替対応）。
    start/final では params 行付きのスナップショット、ステップでは resources 行のみ。"""
    if include_params:
        total, trainable = resource_logging.param_counts(model)
        print(
            f"resources {label}: params total={resource_logging.fmt_millions(total)}"
            f" trainable={resource_logging.fmt_millions(trainable)}"
        )
    print(resource_logging.resources_line(device, label))

# LoRAデフォルト出力先（このスクリプトと同階層の lora/ フォルダ）
_DEFAULT_LORA_DIR = Path(__file__).resolve().parent / "lora"

# pyファイル基準のcheckpointsフォルダ
_PROJECT_CHECKPOINTS_DIR = Path(__file__).resolve().parent / "checkpoints"
_HF_TOKENIZER_CACHE_DIR = _PROJECT_CHECKPOINTS_DIR / "tokenizers"

# LoRAターゲットモジュール
DEFAULT_TARGET_MODULES = ["wq", "wk", "wv", "wo"]
EXTENDED_TARGET_MODULES = [
    "wq", "wk", "wv", "wo",         # JointAttention コア
    "wk_text", "wv_text",           # テキスト KV 投影
    "wk_speaker", "wv_speaker",     # 話者 KV 投影
    "w1", "w2", "w3",               # SwiGLU MLP
]

LORA_TRAINER_STATE_NAME = "trainer_state.pt"
LORA_METADATA_NAME = "irodori_lora_metadata.json"

# フォーク版独自のチェックポイント名パターン（resume互換用）
LORA_CHECKPOINT_STEP_RE = re.compile(r"^lora_checkpoint_(\d+)_(ema|full)$")


# ---------------------------------------------------------------------------
# LoRA チェックポイント保存（本家互換形式）
# ---------------------------------------------------------------------------

def save_lora_checkpoint(
    output_dir: Path,
    model,  # PeftModel
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    base_model_path: str,
    base_model_cfg: dict,
    lora_cfg_dict: dict,
    train_cfg: TrainConfig,
    ema_model: EMAModel | None = None,
    save_full: bool = False,
) -> None:
    """LoRAチェックポイントを本家互換形式で保存する。

    保存形式:
    - EMAが有効な場合:
        lora_checkpoint_XXXXXXX_ema/  ... EMA版（推論用）: adapter_config.json + adapter_model.safetensors
        lora_checkpoint_XXXXXXX_full/ ... フル版（再開用、--save-full時）: 上記 + trainer_state.pt + lora_metadata.json
    - EMAが無効な場合:
        lora_checkpoint_XXXXXXX_ema/ ... 生重みをEMA版フォルダに保存（同形式）

    trainer_state.pt / lora_metadata.json は本家 ori_train.py の形式に準拠。
    """
    ema_dir = output_dir / f"lora_checkpoint_{step:07d}_ema"
    ema_dir.mkdir(parents=True, exist_ok=True)

    if ema_model is not None:
        ema_model.apply_shadow(model)
        _save_lora_adapter_safetensors(model, ema_dir)
        ema_model.restore(model)
    else:
        _save_lora_adapter_safetensors(model, ema_dir)

    if save_full:
        full_dir = output_dir / f"lora_checkpoint_{step:07d}_full"
        full_dir.mkdir(parents=True, exist_ok=True)

        # 生重みで adapter 保存
        _save_lora_adapter_safetensors(model, full_dir)

        # 本家互換: trainer_state.pt
        torch.save(
            {
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": base_model_cfg,
                "train_config": lora_cfg_dict,
                "base_init": {"mode": "checkpoint", "checkpoint_path": base_model_path},
                # フォーク拡張フィールド
                "ema_decay": ema_model.decay if ema_model is not None else None,
            },
            full_dir / LORA_TRAINER_STATE_NAME,
        )

        # 本家互換: lora_metadata.json
        (full_dir / LORA_METADATA_NAME).write_text(
            json.dumps(
                {"base_init": {"mode": "checkpoint", "checkpoint_path": base_model_path}},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

        # EMA shadow 重みを独立保存（フォーク拡張）
        if ema_model is not None:
            torch.save(
                {"shadow": ema_model.shadow, "step_count": ema_model.step_count},
                full_dir / "ema_shadow.pt",
            )


def _save_lora_adapter_safetensors(model, out_dir: Path) -> None:
    """PeftModel から LoRA差分アダプタを safetensors 形式で保存する。"""
    from safetensors.torch import save_file as save_safetensors

    # adapter_config.json を保存
    model.save_pretrained(str(out_dir))

    # save_pretrained が生成した adapter_model.bin を safetensors に変換
    # peft >= 0.5 は safetensors を自動で吐くが、念のため明示的に処理
    bin_path = out_dir / "adapter_model.bin"
    safe_path = out_dir / "adapter_model.safetensors"
    if bin_path.exists() and not safe_path.exists():
        weights = torch.load(bin_path, map_location="cpu", weights_only=True)
        tensors = {k: v.contiguous().cpu() for k, v in weights.items()}
        save_safetensors(tensors, str(safe_path))
        bin_path.unlink()


def save_lora_final(
    output_dir: Path,
    model,
    ema_model: EMAModel | None,
    save_full: bool = False,
    optimizer: "torch.optim.Optimizer | None" = None,
    scheduler=None,
    base_model_path: str = "",
    base_model_cfg: dict | None = None,
    lora_cfg_dict: dict | None = None,
    step: int = 0,
) -> None:
    """学習完了時に lora_checkpoint_final_ema/ を保存する。

    save_full=True の場合は lora_checkpoint_final_full/ も出力する。
    """
    final_dir = output_dir / "lora_checkpoint_final_ema"
    final_dir.mkdir(parents=True, exist_ok=True)
    if ema_model is not None:
        ema_model.apply_shadow(model)
        _save_lora_adapter_safetensors(model, final_dir)
        ema_model.restore(model)
    else:
        _save_lora_adapter_safetensors(model, final_dir)

    if save_full:
        full_dir = output_dir / "lora_checkpoint_final_full"
        full_dir.mkdir(parents=True, exist_ok=True)

        # 生重みで adapter 保存
        _save_lora_adapter_safetensors(model, full_dir)

        # trainer_state.pt
        torch.save(
            {
                "step": step,
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": base_model_cfg or {},
                "train_config": lora_cfg_dict or {},
                "base_init": {"mode": "checkpoint", "checkpoint_path": base_model_path},
                "ema_decay": ema_model.decay if ema_model is not None else None,
            },
            full_dir / LORA_TRAINER_STATE_NAME,
        )

        # lora_metadata.json
        (full_dir / LORA_METADATA_NAME).write_text(
            json.dumps(
                {"base_init": {"mode": "checkpoint", "checkpoint_path": base_model_path}},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

        # EMA shadow 重み
        if ema_model is not None:
            torch.save(
                {"shadow": ema_model.shadow, "step_count": ema_model.step_count},
                full_dir / "ema_shadow.pt",
            )


def save_lora_best_val(
    output_dir: Path,
    model,
    ema_model: EMAModel | None,
    step: int,
    val_loss: float,
) -> Path:
    """ベストバリデーション損失時の LoRA チェックポイントを保存する。"""
    dir_name = f"lora_checkpoint_best_val_loss_{step:07d}_{val_loss:.6f}_ema"
    best_dir = output_dir / dir_name
    best_dir.mkdir(parents=True, exist_ok=True)
    if ema_model is not None:
        ema_model.apply_shadow(model)
        _save_lora_adapter_safetensors(model, best_dir)
        ema_model.restore(model)
    else:
        _save_lora_adapter_safetensors(model, best_dir)
    return best_dir


def _load_base_model(
    base_model_path: str,
    device: torch.device,
    *,
    version_choice: str = model_version.VERSION_AUTO,
) -> tuple[TextToLatentRFDiT, dict, "model_version.ModelVersionInfo | None"]:
    """ベースモデルをロードして (model, model_cfg_dict, version_info) を返す。"""
    p = Path(base_model_path)
    if not p.is_file():
        raise FileNotFoundError(f"Base model not found: {base_model_path}")

    # train.py の共通関数でモデル重みと設定を読み込む
    model_state, checkpoint_model_cfg, _, text_encoder_config = _load_model_state_from_checkpoint(p)

    if checkpoint_model_cfg is None:
        raise ValueError(
            f"Checkpoint has no model config metadata. "
            f"Safetensors files require '{SAFETENSORS_CONFIG_META_KEY}' metadata, "
            f".pt files require 'model_config' key: {p}"
        )

    version_info = model_version.resolve_model_version(
        version_choice,
        checkpoint_model_cfg,
        model_state.keys(),
    )

    # SAFETENSORS_INFERENCE_CONFIG_KEYS (train.py と共有) を除外してモデル設定を取得
    model_cfg_dict = {k: v for k, v in checkpoint_model_cfg.items() if k not in SAFETENSORS_INFERENCE_CONFIG_KEYS}
    model_cfg = ModelConfig(**{k: v for k, v in model_cfg_dict.items() if hasattr(ModelConfig, k) or k in ModelConfig.__dataclass_fields__})

    if model_cfg.use_pretrained_text_encoder:
        # v4系: 埋め込まれた text encoder config から構築し、重みはチェックポイント復元で満たす
        # （HFからbackbone重みを再ダウンロードしない）。
        model = TextToLatentRFDiT(
            model_cfg,
            pretrained_backbone_config=text_encoder_config,
            load_pretrained_backbone_weights=False,
        )
        missing, unexpected = model.load_state_dict(
            model_state, strict=False, assign=True,
        )
        model = model.to(device)
    else:
        model = TextToLatentRFDiT(model_cfg).to(device)
        missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing:
        print(f"  Base model missing keys: {len(missing)}")
    if unexpected:
        print(f"  Base model unexpected keys: {len(unexpected)}")

    return model, model_cfg_dict, version_info


# ---------------------------------------------------------------------------
# v5 base 判定と v5 LoRA 学習（フォーク拡張）
#
# v5 base の LoRA 学習内部は上流 v5 学習スタックへ接続する:
#   read_v5_model_config → RunConfig → resolve_mode_settings / validate_run_config /
#   resolve_precision / configure_tf32 → load_run_base → load_text_tokenizer →
#   build_training_data → build_training_model（内部で irodori_tts.lora.apply_lora）→
#   build_optimization → training_step / training.validation.run_validation のループ。
# 保存契約（lora_checkpoint_*_ema/_full + ema_shadow.pt + base_init）は世代共通で
# 従来経路と同じ。v1〜v4 base は上の _load_base_model から先の従来経路のまま。
# ---------------------------------------------------------------------------

def _read_base_version_metadata(base_model_path: str):
    """ベースモデルの世代メタデータ（model_config dict・state_dict キー）を軽量に事前読込する。

    --base-model が取り得る形式（.pt / .safetensors ファイル）のみ対象。読めない場合は
    (None, None) を返し、自動判別は失敗として従来経路（v1〜v4）へそのまま進む。
    """
    p = Path(base_model_path)
    if not p.is_file():
        return None, None
    if p.suffix.lower() == ".safetensors":
        try:
            from safetensors import safe_open

            with safe_open(str(p), framework="pt") as f:
                meta = f.metadata() or {}
            raw = meta.get(SAFETENSORS_CONFIG_META_KEY)
            if isinstance(raw, str):
                cfg = json.loads(raw)
                return (cfg if isinstance(cfg, dict) else None), None
        except Exception:
            pass
        return None, None
    try:
        from irodori_tts.checkpoint import load_torch_payload

        payload = load_torch_payload(p, mmap=True)
    except Exception:
        return None, None
    cfg = payload.get("model_config")
    model_state = payload.get("model")
    state_keys = list(model_state.keys()) if isinstance(model_state, dict) else None
    return (cfg if isinstance(cfg, dict) else None), state_keys


def _resolve_v5_lora_base(args) -> dict | None:
    """ベースモデルが v5 世代ならその model_config dict を返し、そうでなければ None を返す。

    世代判定は推論・Gradio と同じ resolve_model_version を使う（--model-version の明示指定が
    最優先、'auto' はチェックポイントのメタデータから判別）。None（非v5・判別不能）は
    従来経路のままとし、v1〜v4 の挙動を変えない。
    """
    cfg_dict, state_keys = _read_base_version_metadata(args.base_model)
    version_info = model_version.resolve_model_version(args.model_version, cfg_dict, state_keys)
    if version_info is None or version_info.key != "v5":
        return None
    if cfg_dict is None:
        raise ValueError(
            "v5 ベースモデルとして判定できません（model_config メタデータが読めません）: "
            f"{args.base_model}"
        )
    print("v5 ベースモデルを検出しました。上流 v5 学習経路（irodori_tts.lora.apply_lora）で学習します。")
    # 推論用 safetensors の config_json は model config と推論・学習設定
    # (max_text_len 等 / INFERENCE_CONFIG_KEYS) を平坦に混ぜた表記。
    # model_config として使うには分離が必須（上流 checkpoint.split_export_config と同じ手順）。
    from irodori_tts.checkpoint import split_export_config
    model_part, _inference_part = split_export_config(cfg_dict)
    return model_part


def _run_v5_lora_training(
    args,
    output_dir: Path,
    run_name: str,
    device: torch.device,
    precision: str,
    base_cfg_dict: dict,
) -> None:
    """v5 base の LoRA 学習（フォーク拡張）。

    上流 v5 学習スタックを再利用し、ドライバループ・EMA・保存・early stopping・
    メトリクスログは本スクリプトの従来経路（v1〜v4）と同じ契約で動作させる。
    Resume は上流の _read_resume_checkpoint でアダプタを読み、オプティマイザ・
    スケジューラ・step はフォークの trainer_state.pt から復元する
    （上流 restore_resume_state は full 学習用の sampling/length_repeat 前提のため使わない）。
    """
    from irodori_tts.checkpoint import read_v5_model_config
    from irodori_tts.config import TrainConfig as V5TrainConfig
    from irodori_tts.lora import (
        resolve_lora_modules_to_save,
        resolve_lora_target_modules,
    )
    from irodori_tts.optim import current_lr as v5_current_lr
    from irodori_tts.training.checkpoint_init import load_run_base
    from irodori_tts.training.cli import RunConfig, _read_resume_checkpoint
    from irodori_tts.training.config_checks import (
        configure_tf32,
        resolve_mode_settings,
        resolve_precision,
        validate_run_config,
    )
    from irodori_tts.training.data import build_training_data
    from irodori_tts.training.distributed import DistributedContext
    from irodori_tts.training.model_setup import build_optimization, build_training_model
    from irodori_tts.training.step import StepContext, training_step
    from irodori_tts.training.text_assets import load_text_tokenizer
    from irodori_tts.training.validation import run_validation as run_v5_validation

    print(describe_model_version(model_version.version_info("v5")))

    model_cfg = read_v5_model_config(base_cfg_dict)

    # LoRA対象解決: 'auto' は model_version 表の v5 既定値（上流プリセット名）。
    # プリセット名・正規表現・カンマ区切りは上流 irodori_tts.lora の resolver が解釈する。
    target_spec = str(args.target_modules).strip()
    if target_spec.lower() == "auto":
        target_spec = model_version.version_info("v5").lora_target_modules
    modules_save_spec = str(args.modules_to_save).strip()
    if modules_save_spec.lower() in ("", "none"):
        modules_save_spec = None
    # 'auto' は base の Duration Predictor 有無で上流 resolver が解決する。

    if str(args.optimizer).strip().lower() not in ("adamw", "muon"):
        raise ValueError(
            "v5 base の LoRA 学習は上流 v5 学習のオプティマイザ "
            f"(adamw, muon) を使います: {args.optimizer!r}"
        )

    train_cfg = V5TrainConfig(
        manifest_path=args.manifest,
        output_dir=str(output_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        precision=precision,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_eps=args.adam_eps,
        muon_momentum=args.muon_momentum,
        lr_scheduler=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        stable_steps=args.stable_steps,
        min_lr_scale=args.min_lr_scale,
        max_steps=args.max_steps,
        log_every=args.log_every,
        save_every=args.save_every,
        valid_ratio=args.valid_ratio,
        valid_every=args.valid_every,
        grad_clip_norm=args.clip_grad_norm,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_text_len=args.max_text_len,
        text_condition_dropout=args.text_condition_dropout,
        speaker_condition_dropout=args.speaker_condition_dropout,
        gradient_checkpointing=bool(args.grad_checkpoint),
        gradient_checkpointing_store_every=int(args.grad_checkpoint_store_every),
        seed=args.seed,
        wandb_enabled=args.wandb_enabled,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name or run_name,
        wandb_mode=args.wandb_mode,
        lora_enabled=True,
        lora_r=args.lora_rank,
        lora_alpha=int(args.lora_alpha),
        lora_dropout=args.lora_dropout,
        lora_bias="none",
        lora_target_modules=target_spec,
        lora_modules_to_save=modules_save_spec,
    )

    resume = None
    if args.resume_lora:
        resume_dir = Path(args.resume_lora)
        print(f"LoRA Resume: {resume_dir}")
        resume = _read_resume_checkpoint(resume_dir)

    run = RunConfig(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        # base は常に明示指定（ファイルが移動・改名されても resume 継続できる、
        # 上流 model_setup._initialize_weights のサポート形式）。
        init_checkpoint=str(args.base_model),
        resume=resume,
        optimizer_explicit=True,
    )

    # 設定解決と検証（train.py の上流経路と同じ順序）。
    run = resolve_mode_settings(run)
    for _warning in validate_run_config(run):
        print(_warning)
    train_cfg = resolve_precision(run.train_cfg, device, is_main_process=True)
    run = replace(run, train_cfg=train_cfg)
    precision = train_cfg.precision
    use_bf16 = precision == "bf16"
    configure_tf32(train_cfg, device, is_main_process=True)
    base = load_run_base(run)

    dist_ctx = DistributedContext(
        rank=0, world_size=1, local_rank=0, distributed=False, device=device
    )

    # データ → モデル（apply_lora / resume は build_training_model 内部）→ 最適化。
    tokenizer = load_text_tokenizer(run, base, dist_ctx)
    data = build_training_data(run.model_cfg, train_cfg, tokenizer, dist_ctx)
    training_model = build_training_model(run, tokenizer, dist_ctx, base)
    del base
    model = training_model.raw_model  # LoRA 時は PeftModel

    # フォークの trainer_state.pt には上流が解決した実値を記録する（従来形式と同一キー）。
    lora_cfg_dict = {
        "r": train_cfg.lora_r,
        "lora_alpha": train_cfg.lora_alpha,
        "lora_dropout": train_cfg.lora_dropout,
        "target_modules": resolve_lora_target_modules(train_cfg.lora_target_modules),
        "modules_to_save": resolve_lora_modules_to_save(
            train_cfg.lora_modules_to_save,
            use_duration_predictor=bool(model_cfg.use_duration_predictor),
        ),
    }

    optimizer, scheduler = build_optimization(training_model.raw_model, train_cfg, dist_ctx)

    step = 0
    if resume is not None:
        # アダプタ自体は build_training_model が is_trainable=True で読み込み済み。
        # オプティマイザ・スケジューラ・step は従来経路と同じく trainer_state.pt から復元する。
        payload = resume.payload
        step = int(payload.get("step", 0))
        opt_state = payload.get("optimizer")
        if opt_state is not None:
            try:
                optimizer.load_state_dict(opt_state)
                print("オプティマイザ状態を復元しました。")
            except Exception as e:
                print(f"warning: オプティマイザ状態の復元に失敗: {e}")
        sched_state = payload.get("scheduler")
        if scheduler is not None and sched_state is not None:
            try:
                scheduler.load_state_dict(sched_state)
                print("スケジューラ状態を復元しました。")
            except Exception as e:
                print(f"warning: スケジューラ状態の復元に失敗: {e}")
        print(f"Resume (trainer_state.pt): step={step} を復元")

    # ── EMA（train.py の EMAModel は requires_grad 対象のみ。LoRAパラメータのみが対象）──
    ema_model: EMAModel | None = None
    if args.ema_decay is not None:
        ema_model = EMAModel(model, decay=args.ema_decay)
        if args.resume_lora:
            shadow_path = Path(args.resume_lora) / "ema_shadow.pt"
            if shadow_path.exists():
                _ema_state = torch.load(str(shadow_path), map_location="cpu", weights_only=True)
                # 旧形式（tensor dict 直接保存）との後方互換
                if isinstance(_ema_state, dict) and "shadow" in _ema_state:
                    ema_model.shadow = _ema_state["shadow"]
                    ema_model.step_count = int(_ema_state.get("step_count", 0))
                else:
                    ema_model.shadow = _ema_state
                    ema_model.step_count = 0
                print("EMA shadow重みを復元しました。")
        print(f"EMA有効 (decay={args.ema_decay})")

    # ── Early Stopping ────────────────────────────────────────────
    early_stopper: EarlyStopping | None = None
    if args.early_stopping:
        if args.valid_ratio <= 0.0:
            raise ValueError("--early-stopping には --valid-ratio > 0 が必要です。")
        early_stopper = EarlyStopping(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
            mode="min",
        )
        print(f"Early Stopping: patience={args.early_stopping_patience}")

    # ── W&B ──────────────────────────────────────────────────────
    wandb_run = None
    if args.wandb_enabled:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name or run_name,
                mode=args.wandb_mode,
                dir=str(output_dir),
                config={
                    "base_model": args.base_model,
                    "lora": lora_cfg_dict,
                    "train": asdict(train_cfg),
                    "script": "lora_train.py",
                    "generation": "v5",
                },
            )
            print(f"W&B 有効: project={args.wandb_project}")
        except ImportError as exc:
            raise RuntimeError("wandb が未インストールです。`pip install wandb` を実行してください。") from exc

    # ── ローカルメトリクスログ ────────────────────────────────────
    _metrics_log_file = None
    if args.metrics_log_dir is not None:
        _metrics_log_dir = Path(args.metrics_log_dir)
    else:
        _metrics_log_dir = output_dir / "logs"
    _metrics_log_dir.mkdir(parents=True, exist_ok=True)
    _metrics_log_path = _metrics_log_dir / "lora_metrics_log.jsonl"
    _metrics_log_file = open(_metrics_log_path, "a", encoding="utf-8", buffering=1)
    print(f"ローカルメトリクスログ有効: {_metrics_log_path}")

    # ── 学習ループ（training_step / run_validation は上流 v5 実装）────────
    accum_steps = train_cfg.gradient_accumulation_steps
    has_validation = data.valid_loader is not None and train_cfg.valid_every > 0
    best_val_loss = float("inf")

    if scheduler is not None and step == 0:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    accum_micro_steps = 0
    accum_loss    = torch.zeros((), device=device, dtype=torch.float32)
    accum_rf_loss = torch.zeros((), device=device, dtype=torch.float32)

    step_ctx = StepContext(
        train_cfg=train_cfg,
        device=device,
        use_bf16=use_bf16,
        use_duration_predictor=bool(model_cfg.use_duration_predictor),
    )

    print(f"学習開始: max_steps={train_cfg.max_steps} save_every={train_cfg.save_every}")
    if args.resource_logging:
        _log_resource_snapshot(model, device, "start", include_params=True)

    import time as _time

    _step_times: list[float] = []   # 直近ステップの完了時刻（最大100件）
    _MAX_TIME_WINDOW = 100

    def _v5_validate_and_log(final_label: str) -> float:
        nonlocal best_val_loss
        valid_metrics = run_v5_validation(
            model, data.valid_loader, step_ctx, distributed=False,
        )
        v_loss = valid_metrics["loss"]
        print(f"valid {final_label} step={step} loss={v_loss:.6f}")
        if wandb_run is not None:
            wandb_run.log({"valid/loss": v_loss}, step=step)
        if _metrics_log_file is not None:
            _vmetrics = {"type": "valid", "step": step, "loss": v_loss, "rf_loss": valid_metrics.get("rf_loss", 0.0)}
            _metrics_log_file.write(json.dumps(_vmetrics) + "\n")
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_dir = save_lora_best_val(output_dir, model, ema_model, step, v_loss)
            print(f"best val checkpoint: {best_dir.name} (loss={v_loss:.6f})")
        return v_loss

    try:
        model.train()
        while step < train_cfg.max_steps and not (early_stopper is not None and early_stopper.should_stop):
            for batch in data.loader:
                accum_micro_steps += 1

                # batch は training_step 内部（draw_condition_dropout）で device へ移動する。
                out = training_step(model, batch, step_ctx)
                (out.loss / float(accum_steps)).backward()
                accum_loss    += out.loss.detach()
                accum_rf_loss += out.rf_loss.detach()

                should_step = (accum_micro_steps % accum_steps) == 0
                if not should_step:
                    continue

                step_loss    = (accum_loss    / float(accum_steps)).item()
                step_rf_loss = (accum_rf_loss / float(accum_steps)).item()
                accum_loss.zero_()
                accum_rf_loss.zero_()

                clip_grad_norm = train_cfg.grad_clip_norm
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    clip_grad_norm if clip_grad_norm > 0 else float("inf"),
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                if ema_model is not None:
                    ema_model.update(model)
                step += 1
                _step_times.append(_time.monotonic())
                if len(_step_times) > _MAX_TIME_WINDOW + 1:
                    _step_times.pop(0)

                # 最初の5ステップは強制ログ出力（早期ETA概算のため）
                if step <= 5 or step % train_cfg.log_every == 0:
                    lr_val = v5_current_lr(optimizer)
                    if len(_step_times) >= 2:
                        elapsed = _step_times[-1] - _step_times[0]
                        n_intervals = len(_step_times) - 1
                        sec_per_step = elapsed / n_intervals
                        remaining_steps = train_cfg.max_steps - step
                        eta_sec = sec_per_step * remaining_steps
                        def _fmt_eta(s):
                            s = int(s)
                            h, rem = divmod(s, 3600)
                            m, sec = divmod(rem, 60)
                            if h > 0:
                                return f"{h}時間{m}分"
                            elif m > 0:
                                return f"{m}分{sec}秒"
                            else:
                                return f"{sec}秒"
                        speed_str = f"{1.0/sec_per_step:.3f}steps/s" if sec_per_step > 0 else "?"
                        print(f"step={step} loss={step_loss:.6f} lr={lr_val:.3e} speed={speed_str} eta={_fmt_eta(eta_sec)}")
                    else:
                        print(f"step={step} loss={step_loss:.6f} lr={lr_val:.3e}")
                    if wandb_run is not None:
                        wandb_run.log({"train/loss": step_loss, "train/lr": lr_val}, step=step)
                    if _metrics_log_file is not None:
                        _wmetrics = {"type": "train", "step": step, "loss": step_loss, "rf_loss": step_rf_loss, "lr": lr_val}
                        _metrics_log_file.write(json.dumps(_wmetrics) + "\n")
                    if args.resource_logging:
                        _log_resource_snapshot(model, device, f"step={step}")

                if train_cfg.save_every > 0 and step % train_cfg.save_every == 0:
                    print(f"チェックポイント保存中 (step={step})...")
                    save_lora_checkpoint(
                        output_dir=output_dir, model=model,
                        optimizer=optimizer, scheduler=scheduler, step=step,
                        base_model_path=args.base_model,
                        base_model_cfg=base_cfg_dict,
                        lora_cfg_dict=lora_cfg_dict,
                        train_cfg=train_cfg, ema_model=ema_model,
                        save_full=args.save_full,
                    )
                    print(f"チェックポイント保存完了: step={step}")

                if has_validation and step % train_cfg.valid_every == 0:
                    _v_loss = _v5_validate_and_log("valid")
                    if early_stopper is not None:
                        if early_stopper.step(score=_v_loss, current_step=step):
                            print(f"Early Stopping: best step={early_stopper.best_step} loss={early_stopper.best_score:.6f}")
                            break

                if step >= train_cfg.max_steps:
                    break
                if early_stopper is not None and early_stopper.should_stop:
                    break

        # 最終バリデーション（上流 loop.Trainer と同じく、最後が valid 未実行なら行う）
        if has_validation and step % train_cfg.valid_every != 0:
            _v5_validate_and_log("final")

        # 最終チェックポイント保存
        print("最終チェックポイントを保存中...")
        save_lora_final(
            output_dir=output_dir,
            model=model,
            ema_model=ema_model,
            save_full=args.save_full,
            optimizer=optimizer,
            scheduler=scheduler,
            base_model_path=args.base_model,
            base_model_cfg=base_cfg_dict,
            lora_cfg_dict=lora_cfg_dict,
            step=step,
        )
        _final_dirs = ["lora_checkpoint_final_ema"]
        if args.save_full:
            _final_dirs.append("lora_checkpoint_final_full")
        print(f"学習完了 (step={step}): " + ", ".join(_final_dirs))
        if args.resource_logging:
            _log_resource_snapshot(model, device, "final", include_params=True)

        if wandb_run is not None:
            wandb_run.summary["train/final_step"] = step

    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if _metrics_log_file is not None:
            _metrics_log_file.close()
            _metrics_log_file = None

        # DataLoaderワーカーを先にシャットダウン（SIGINTで中断した際のpickleエラー抑制）
        for _dl in [data.loader, data.valid_loader]:
            if _dl is None:
                continue
            try:
                _dl._iterator = None  # イテレータを解放
            except Exception:
                pass
            try:
                if hasattr(_dl, "_workers") and _dl._workers:
                    for _w in _dl._workers:
                        try:
                            _w.terminate()
                        except Exception:
                            pass
            except Exception:
                pass

        # VRAMアンロード（学習終了・中断いずれの場合も実行）
        print("モデルをVRAMからアンロード中...")
        try:
            model.cpu()
        except Exception:
            pass
        if ema_model is not None:
            try:
                # EMAのshadow重みもCPU上に残るだけなのでclearして解放
                ema_model.shadow.clear()
                ema_model.backup.clear()
            except Exception:
                pass
        del model
        if ema_model is not None:
            del ema_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("VRAMアンロード完了")


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

def main() -> None:
    # システム表記（フォーク版の版数。台帳: docs/version_management.md）
    for _line in model_version.fork_version_lines():
        print(_line)

    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Irodori-TTS.")

    # ── LoRA固有引数 ──────────────────────────────────────────────
    parser.add_argument("--base-model", required=True,
                        help="ベースモデルパス (.pt または .safetensors)。必須。")
    parser.add_argument("--lora-rank", type=int, default=16,
                        help="LoRA ランク (デフォルト: 16)。")
    parser.add_argument("--lora-alpha", type=float, default=32.0,
                        help="LoRA スケール (デフォルト: 32)。")
    parser.add_argument("--lora-dropout", type=float, default=0.05,
                        help="LoRA ドロップアウト率 (デフォルト: 0.05)。")
    parser.add_argument("--target-modules", default="auto",
                        help="LoRA適用モジュール カンマ区切り、または ^ で始まる正規表現1本。"
                             "'auto' でベースモデルの世代に応じた既定値 "
                             "(v1〜v3: wq,wk,wv,wo / v4: 拡散ブロックattention限定)。")
    parser.add_argument("--modules-to-save", default="auto",
                        help="LoRAとは別に全パラメータを学習するモジュール カンマ区切り。"
                             "'auto' で世代に応じた既定値 (v4: duration_predictor / その他: none)。")
    parser.add_argument("--model-version", choices=list(model_version.VERSION_CHOICES),
                        default=model_version.VERSION_AUTO,
                        help="ベースモデルの世代指定。'auto' はチェックポイントから自動判別。")
    parser.add_argument("--run-name", default=None,
                        help="出力サブフォルダ名 (デフォルト: タイムスタンプ自動生成)。")
    parser.add_argument("--resume-lora", default=None,
                        help="既存 _full フォルダパスを指定して Resume。")

    # ── train.py 共通引数 ─────────────────────────────────────────
    parser.add_argument("--manifest", required=True,
                        help="JSONL マニフェストファイルパス。")
    parser.add_argument("--output-dir", default=None,
                        help=f"LoRA出力フォルダ (デフォルト: lora/{{run_name}}/)。")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-text-len", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["adamw", "muon", "lion", "ademamix", "sgd"], default="adamw")
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--lr-scheduler", choices=["none", "cosine", "wsd"], default="none")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--stable-steps", type=int, default=0)
    parser.add_argument("--min-lr-scale", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--valid-ratio", type=float, default=0.0)
    parser.add_argument("--valid-every", type=int, default=0)
    parser.add_argument("--early-stopping", action="store_true", default=False)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-full", action="store_true", default=False,
                        help="EMA版に加えてフル版 (_full/) も保存する。Resume前提の学習時に指定。")
    parser.add_argument("--attention-backend",
                        choices=["sdpa", "flash2", "sage", "eager"], default="sdpa")
    parser.add_argument("--grad-checkpoint", action="store_true", default=False)
    parser.add_argument("--grad-checkpoint-store-every", type=int, default=0,
                        help="勾配チェックポイント時に1/Nブロックごとに活性化を保持し再計算を削減するVRAM最適化"
                             "（0=全ブロック再計算・従来動作）。--grad-checkpoint と併用時にのみ有効。")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text-condition-dropout", type=float, default=0.1)
    parser.add_argument("--caption-condition-dropout", type=float, default=0.1)
    parser.add_argument("--speaker-condition-dropout", type=float, default=0.1)
    parser.add_argument("--timestep-stratified", action="store_true")
    parser.add_argument("--max-latent-steps", type=int, default=750)
    parser.add_argument("--fixed-target-latent-steps", type=int, default=None)
    parser.add_argument("--fixed-target-full-mask", action="store_true")
    parser.add_argument("--wandb", dest="wandb_enabled", action="store_true", default=False)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=sorted(WANDB_MODES), default="online")
    parser.add_argument("--lion-beta1", type=float, default=0.9)
    parser.add_argument("--lion-beta2", type=float, default=0.99)
    parser.add_argument("--ademamix-alpha", type=float, default=5.0)
    parser.add_argument("--ademamix-beta3", type=float, default=0.9999)
    parser.add_argument("--metrics-log-dir", default=None,
                        help="メトリクスログ(lora_metrics_log.jsonl)の出力先ディレクトリ (デフォルト: <output_dir>/logs)。")
    # フォーク拡張 (v2.61): VRAM・実行時間などの診断ログの出力切替（GUI 対応）。
    parser.add_argument("--resource-logging", action=argparse.BooleanOptionalAction, default=True,
                        help="VRAM・実行時間などの診断ログを出力する（デフォルト: 有効）。")

    args = parser.parse_args()

    # run_name 決定
    run_name = args.run_name if args.run_name else datetime.now().strftime("lora_%Y%m%d_%H%M%S")

    # 出力先決定
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = _DEFAULT_LORA_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 基本設定 ──────────────────────────────────────────────────
    device = torch.device(args.device)
    set_seed(args.seed)

    precision = args.precision
    if precision == "bf16" and device.type != "cuda":
        print("warning: bf16 on non-CUDA. Falling back to fp32.")
        precision = "fp32"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("warning: bf16 not supported. Falling back to fp32.")
        precision = "fp32"
    use_bf16 = precision == "bf16"

    print(f"LoRA学習開始: run_name={run_name}")
    print(f"出力先: {output_dir}")
    print(f"ベースモデル: {args.base_model}")
    print(f"デバイス: {device} / 精度: {precision}")

    # ── 世代判定（v5 base は上流 v5 学習スタックへ分岐、フォーク拡張）────
    v5_base_cfg = _resolve_v5_lora_base(args)
    if v5_base_cfg is not None:
        _run_v5_lora_training(
            args,
            output_dir=output_dir,
            run_name=run_name,
            device=device,
            precision=precision,
            base_cfg_dict=v5_base_cfg,
        )
        return

    # ── ベースモデルロード ─────────────────────────────────────────
    print("ベースモデルをロード中...")
    raw_model, base_model_cfg_dict, version_info = _load_base_model(
        args.base_model, device, version_choice=args.model_version,
    )
    # base_model_cfg_dict には SAFETENSORS_INFERENCE_CONFIG_KEYS 除外のみが施されており、
    # ModelConfig の dataclass フィールドに存在しないキーが残っている可能性がある。
    # _load_base_model 内部と同様にフィルタしてから展開する。
    _mc_fields = ModelConfig.__dataclass_fields__
    model_cfg = ModelConfig(**{k: v for k, v in base_model_cfg_dict.items()
                               if hasattr(ModelConfig, k) or k in _mc_fields})
    print(f"ベースモデルロード完了: {args.base_model}")

    # ── Attention Backend ──────────────────────────────────────────
    if device.type == "cuda":
        apply_attention_backend(raw_model, args.attention_backend)

    # ── 勾配チェックポイント ───────────────────────────────────────
    if args.grad_checkpoint:
        if int(args.grad_checkpoint_store_every) < 0:
            raise ValueError(
                "grad-checkpoint-store-every must be >= 0, "
                f"got {args.grad_checkpoint_store_every}"
            )
        # DiffusionBlock は model.py 内蔵機構で処理（store_every 対応）
        raw_model.set_gradient_checkpointing(True, store_every=int(args.grad_checkpoint_store_every))
        # TextBlock（テキスト/キャプションエンコーダ）はクロージャ方式で適用
        apply_gradient_checkpointing(raw_model)

    print(describe_model_version(version_info))

    # v3モデル判定
    use_caption = bool(getattr(model_cfg, "use_caption_condition", False))
    use_duration = bool(getattr(model_cfg, "use_duration_predictor", False))
    use_speaker = bool(model_cfg.use_speaker_condition_resolved)
    if use_caption:
        print(f"v3 caption conditioning enabled: {model_cfg.caption_tokenizer_repo_resolved}")
    if use_duration:
        print("v3 duration predictor enabled.")

    # ── LoRA 設定 ──────────────────────────────────────────────────
    try:
        from peft import LoraConfig, get_peft_model, PeftModel
    except ImportError as exc:
        raise RuntimeError(
            "peft ライブラリが必要です。`pip install peft` を実行してください。"
        ) from exc

    # LoRA対象モジュール解決（フォーク版仕様: カンマ区切りlist または ^ 始まりの正規表現1本）
    target_spec = str(args.target_modules).strip()
    if target_spec.lower() == "auto":
        target_spec = (
            version_info.lora_target_modules
            if version_info is not None
            else "wq,wk,wv,wo"
        )
    use_regex = target_spec.startswith("^")
    if use_regex:
        target_modules: list[str] = [target_spec]
    else:
        target_modules = [m.strip() for m in target_spec.split(",") if m.strip()]
    if not target_modules:
        raise ValueError(f"Invalid --target-modules: {args.target_modules!r}")

    modules_save_spec = str(args.modules_to_save).strip()
    if modules_save_spec.lower() == "auto":
        modules_save_spec = (
            version_info.lora_modules_to_save
            if version_info is not None
            else "none"
        )
    modules_to_save: list[str] | None = None
    if modules_save_spec and modules_save_spec.lower() != "none":
        modules_to_save = [m.strip() for m in modules_save_spec.split(",") if m.strip()] or None
    if modules_to_save and "duration_predictor" in modules_to_save and not use_duration:
        raise ValueError(
            "--modules-to-save duration_predictor を指定しましたが、ベースモデルにduration predictorがありません。"
        )
    if use_regex:
        print(f"LoRA target regex: {target_spec}")
    else:
        print(f"LoRA target modules: {', '.join(target_modules)}")
    if modules_to_save:
        print(f"LoRA modules_to_save (full-parameter training): {', '.join(modules_to_save)}")

    lora_cfg_dict = {
        "r": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_spec if use_regex else target_modules,
        "modules_to_save": modules_to_save,
    }

    step = 0
    optimizer_state = None
    scheduler_state = None

    if args.resume_lora:
        # _full フォルダから Resume（本家互換: trainer_state.pt 優先、次に train_state.json）
        resume_dir = Path(args.resume_lora)
        print(f"LoRA Resume: {resume_dir}")
        model = PeftModel.from_pretrained(raw_model, str(resume_dir), is_trainable=True)

        trainer_state_path = resume_dir / LORA_TRAINER_STATE_NAME
        legacy_state_path = resume_dir / "train_state.json"
        if trainer_state_path.exists():
            # 本家互換形式
            train_state = torch.load(str(trainer_state_path), map_location="cpu", weights_only=True)
            step = int(train_state.get("step", 0))
            optimizer_state = train_state.get("optimizer")
            scheduler_state = train_state.get("scheduler")
            print(f"Resume (trainer_state.pt): step={step} を復元")
        elif legacy_state_path.exists():
            # フォーク旧形式フォールバック
            train_state = json.loads(legacy_state_path.read_text(encoding="utf-8"))
            step = int(train_state.get("step", 0))
            opt_path = resume_dir / "optimizer.pt"
            if opt_path.exists():
                optimizer_state = torch.load(str(opt_path), map_location="cpu", weights_only=True)
            sched_path = resume_dir / "scheduler.pt"
            if sched_path.exists():
                scheduler_state = torch.load(str(sched_path), map_location="cpu", weights_only=True)
            print(f"Resume (train_state.json legacy): step={step} を復元")
    else:
        # 新規LoRA学習
        lora_kwargs = dict(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            modules_to_save=modules_to_save,
            bias="none",
        )
        if use_regex:
            try:
                # peft 0.11〜0.18系: use_regex=True + list
                lora_config = LoraConfig(target_modules=[target_spec], use_regex=True, **lora_kwargs)
            except TypeError:
                # peft>=0.19: target_modules へ正規表現文字列を直接渡す
                lora_config = LoraConfig(target_modules=target_spec, **lora_kwargs)
        else:
            lora_config = LoraConfig(target_modules=target_modules, **lora_kwargs)
        model = get_peft_model(raw_model, lora_config)

    model.print_trainable_parameters()
    model = model.to(device)
    if use_bf16:
        model = model.to(dtype=torch.bfloat16)
    model.train()

    # ── トークナイザー ──────────────────────────────────────────────
    _HF_TOKENIZER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = build_text_tokenizer(model_cfg, local_files_only=False)

    caption_tokenizer = None
    if use_caption:
        from irodori_tts.legacy_v4.tokenizer import PretrainedTextTokenizer as _PT
        caption_tokenizer = _PT.from_pretrained(
            repo_id=model_cfg.caption_tokenizer_repo_resolved,
            add_bos=model_cfg.caption_add_bos_resolved,
            local_files_only=False,
        )
        print(f"Caption tokenizer loaded: {model_cfg.caption_tokenizer_repo_resolved} vocab={caption_tokenizer.vocab_size}")

    # ── データセット ────────────────────────────────────────────────
    full_dataset = LatentTextDataset(
        manifest_path=args.manifest,
        latent_dim=model_cfg.latent_dim,
        max_latent_steps=args.max_latent_steps,
        enable_caption_condition=use_caption,
        enable_speaker_condition=use_speaker,
    )

    train_dataset = full_dataset
    valid_dataset = None
    if args.valid_ratio > 0.0:
        train_indices, valid_indices = split_train_valid_indices(
            num_samples=len(full_dataset),
            valid_ratio=args.valid_ratio,
            seed=args.seed,
        )
        train_dataset = LatentTextDataset(
            manifest_path=args.manifest,
            latent_dim=model_cfg.latent_dim,
            max_latent_steps=args.max_latent_steps,
            subset_indices=train_indices,
            enable_caption_condition=use_caption,
            enable_speaker_condition=use_speaker,
            manifest_index=full_dataset.manifest_index,
        )
        valid_dataset = LatentTextDataset(
            manifest_path=args.manifest,
            latent_dim=model_cfg.latent_dim,
            max_latent_steps=args.max_latent_steps,
            subset_indices=valid_indices,
            enable_caption_condition=use_caption,
            enable_speaker_condition=use_speaker,
            manifest_index=full_dataset.manifest_index,
        )
        print(f"バリデーション分割: train={len(train_dataset)} valid={len(valid_dataset)}")

    collator = TTSCollator(
        tokenizer=tokenizer,
        caption_tokenizer=caption_tokenizer,
        latent_dim=model_cfg.latent_dim,
        latent_patch_size=model_cfg.latent_patch_size,
        fixed_target_latent_steps=args.fixed_target_latent_steps,
        fixed_target_full_mask=args.fixed_target_full_mask,
        max_text_len=args.max_text_len,
        max_caption_len=args.max_text_len,
    )

    drop_last = len(train_dataset) >= args.batch_size
    loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
        drop_last=drop_last,
        persistent_workers=(args.num_workers > 0),
    )

    valid_loader = None
    if valid_dataset is not None:
        valid_loader = DataLoader(
            dataset=valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collator,
            drop_last=False,
        )

    # ── オプティマイザ（LoRAパラメータのみ） ────────────────────────
    # TrainConfig を仮生成してbuild_optimizer_extendedに渡す
    train_cfg = TrainConfig(
        manifest_path=args.manifest,
        output_dir=str(output_dir),
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
        precision=precision,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_eps=args.adam_eps,
        muon_momentum=args.muon_momentum,
        lr_scheduler=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        stable_steps=args.stable_steps,
        min_lr_scale=args.min_lr_scale,
        max_steps=args.max_steps,
        max_text_len=args.max_text_len,
        log_every=args.log_every,
        save_every=args.save_every,
        valid_ratio=args.valid_ratio,
        valid_every=args.valid_every,
        seed=args.seed,
        text_condition_dropout=args.text_condition_dropout,
        caption_condition_dropout=args.caption_condition_dropout,
        speaker_condition_dropout=args.speaker_condition_dropout,
        timestep_stratified=args.timestep_stratified,
        max_latent_steps=args.max_latent_steps,
        fixed_target_latent_steps=args.fixed_target_latent_steps,
        fixed_target_full_mask=args.fixed_target_full_mask,
        wandb_enabled=args.wandb_enabled,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_mode=args.wandb_mode,
    )

    # LoRAパラメータのみをオプティマイザに渡す
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"学習対象パラメータ数: {sum(p.numel() for p in trainable_params):,}")

    optimizer = build_optimizer_extended(
        model,
        train_cfg,
        optimizer_name=args.optimizer,
        lion_betas=(args.lion_beta1, args.lion_beta2),
        ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
        trainable_params_override=trainable_params,
    )

    if optimizer_state is not None:
        try:
            optimizer.load_state_dict(optimizer_state)
            print("オプティマイザ状態を復元しました。")
        except Exception as e:
            print(f"warning: オプティマイザ状態の復元に失敗: {e}")

    scheduler = build_scheduler(optimizer, train_cfg)
    if scheduler_state is not None and scheduler is not None:
        try:
            scheduler.load_state_dict(scheduler_state)
            print("スケジューラ状態を復元しました。")
        except Exception as e:
            print(f"warning: スケジューラ状態の復元に失敗: {e}")

    print(f"Optimizer={args.optimizer} lr={current_lr(optimizer):.3e}")

    # ── EMA ──────────────────────────────────────────────────────
    ema_model: EMAModel | None = None
    if args.ema_decay is not None:
        # LoRAパラメータのみを対象にEMAを構築
        class LoRAEMAModel(EMAModel):
            def __init__(self, model, decay):
                self.decay = decay
                self.step_count: int = 0
                self.shadow: dict[str, torch.Tensor] = {}
                self.backup: dict[str, torch.Tensor] = {}
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.shadow[name] = param.data.clone().float()

        ema_model = LoRAEMAModel(model, decay=args.ema_decay)

        # Resume時にema_shadow.ptがあれば復元（フォーク拡張フィールド）
        if args.resume_lora:
            shadow_path = Path(args.resume_lora) / "ema_shadow.pt"
            if shadow_path.exists():
                _ema_state = torch.load(str(shadow_path), map_location="cpu", weights_only=True)
                # 旧形式（tensor dict 直接保存）との後方互換
                if isinstance(_ema_state, dict) and "shadow" in _ema_state:
                    ema_model.shadow = _ema_state["shadow"]
                    ema_model.step_count = int(_ema_state.get("step_count", 0))
                else:
                    # 旧形式: shadow tensors が直接保存されている
                    ema_model.shadow = _ema_state
                    ema_model.step_count = 0
                print("EMA shadow重みを復元しました。")

        print(f"EMA有効 (decay={args.ema_decay})")

    # ── Early Stopping ────────────────────────────────────────────
    early_stopper: EarlyStopping | None = None
    if args.early_stopping:
        if args.valid_ratio <= 0.0:
            raise ValueError("--early-stopping には --valid-ratio > 0 が必要です。")
        early_stopper = EarlyStopping(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
            mode="min",
        )
        print(f"Early Stopping: patience={args.early_stopping_patience}")

    # ── W&B ──────────────────────────────────────────────────────
    wandb_run = None
    if args.wandb_enabled:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name or run_name,
                mode=args.wandb_mode,
                dir=str(output_dir),
                config={
                    "base_model": args.base_model,
                    "lora": lora_cfg_dict,
                    "train": asdict(train_cfg),
                    "script": "lora_train.py",
                },
            )
            print(f"W&B 有効: project={args.wandb_project}")
        except ImportError as exc:
            raise RuntimeError("wandb が未インストールです。`pip install wandb` を実行してください。") from exc

    # ── ローカルメトリクスログ ────────────────────────────────────
    _metrics_log_file = None
    if args.metrics_log_dir is not None:
        _metrics_log_dir = Path(args.metrics_log_dir)
    else:
        _metrics_log_dir = output_dir / "logs"
    _metrics_log_dir.mkdir(parents=True, exist_ok=True)
    _metrics_log_path = _metrics_log_dir / "lora_metrics_log.jsonl"
    _metrics_log_file = open(_metrics_log_path, "a", encoding="utf-8", buffering=1)
    print(f"ローカルメトリクスログ有効: {_metrics_log_path}")

    # ── 学習ループ ─────────────────────────────────────────────────
    accum_steps = args.gradient_accumulation_steps
    clip_grad_norm = args.clip_grad_norm

    has_validation = valid_loader is not None and args.valid_every > 0
    best_val_checkpoints: list[tuple[float, int, Path]] = []

    if scheduler is not None and step == 0:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    accum_micro_steps = 0
    accum_loss    = torch.zeros((), device=device, dtype=torch.float32)
    accum_rf_loss = torch.zeros((), device=device, dtype=torch.float32)
    epoch = 0

    print(f"学習開始: max_steps={args.max_steps} save_every={args.save_every}")
    if args.resource_logging:
        _log_resource_snapshot(model, device, "start", include_params=True)

    import time as _time

    _step_times: list[float] = []   # 直近ステップの完了時刻（最大100件）
    _MAX_TIME_WINDOW = 100           # 移動平均の窓サイズ

    try:
        while step < args.max_steps and not (early_stopper is not None and early_stopper.should_stop):
            epoch += 1
            for batch in loader:
                accum_micro_steps += 1

                text_ids = batch["text_ids"].to(device, non_blocking=True)
                text_mask = batch["text_mask"].to(device, non_blocking=True)

                # v3: caption conditioning
                caption_ids = None
                caption_mask = None
                has_caption = None
                if use_caption:
                    caption_ids = batch["caption_ids"].to(device, non_blocking=True)
                    caption_mask = batch["caption_mask"].to(device, non_blocking=True)
                    has_caption = batch["has_caption"].to(device, non_blocking=True)

                # v3: duration predictor
                num_frames = batch["num_frames"].to(device, non_blocking=True)
                duration_features = batch["duration_features"].to(device, non_blocking=True)

                # speaker conditioning
                ref_latent = None
                ref_mask = None
                has_speaker = None
                if use_speaker:
                    ref_latent = batch["ref_latent_patched"].to(device, non_blocking=True)
                    ref_mask = batch["ref_latent_mask_patched"].to(device, non_blocking=True)
                    has_speaker = batch["has_speaker"].to(device, non_blocking=True)

                bsz = text_ids.shape[0]

                x0 = batch["latent_patched"].to(device, non_blocking=True)
                x_mask = batch["latent_mask_patched"].to(device, non_blocking=True)
                x_mask_valid = batch["latent_mask_valid_patched"].to(device, non_blocking=True)

                if args.timestep_stratified:
                    t = sample_stratified_logit_normal_t(
                        batch_size=bsz, device=device,
                        mean=train_cfg.timestep_logit_mean, std=train_cfg.timestep_logit_std,
                        t_min=train_cfg.timestep_min, t_max=train_cfg.timestep_max,
                    )
                else:
                    t = sample_logit_normal_t(
                        batch_size=bsz, device=device,
                        mean=train_cfg.timestep_logit_mean, std=train_cfg.timestep_logit_std,
                        t_min=train_cfg.timestep_min, t_max=train_cfg.timestep_max,
                    )

                noise = torch.randn_like(x0)
                x_t = rf_interpolate(x0, noise, t)
                v_target = rf_velocity_target(x0, noise)

                # ── Conditioning dropout ────────────────────────────────
                text_cond_drop = torch.rand(bsz, device=device) < args.text_condition_dropout

                caption_drop_for_model = None
                duration_has_caption = None
                if use_caption:
                    caption_cond_drop = torch.rand(bsz, device=device) < args.caption_condition_dropout
                    use_cap = has_caption & (~caption_cond_drop)
                    caption_drop_for_model = ~use_cap
                    duration_caption_drop = torch.rand(bsz, device=device) < train_cfg.duration_caption_dropout
                    duration_has_caption = has_caption & (~duration_caption_drop)
                    if not use_duration:
                        caption_mask = caption_mask & use_cap[:, None]

                speaker_drop_for_model = None
                duration_has_speaker = None
                if use_speaker:
                    speaker_cond_drop = torch.rand(bsz, device=device) < args.speaker_condition_dropout
                    use_sp = has_speaker & (~speaker_cond_drop)
                    speaker_drop_for_model = ~use_sp
                    duration_speaker_drop = torch.rand(bsz, device=device) < train_cfg.duration_speaker_dropout
                    duration_has_speaker = has_speaker & (~duration_speaker_drop)
                    duration_features = set_duration_has_speaker_feature(duration_features, duration_has_speaker)
                    if not use_duration:
                        # v2以前: 手動マスク
                        ref_mask = ref_mask & use_sp[:, None]
                        ref_latent = ref_latent * use_sp[:, None, None].to(ref_latent.dtype)

                should_step = (accum_micro_steps % accum_steps) == 0

                with (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16 else nullcontext()
                ):
                    if use_duration:
                        # v3: duration predictor あり
                        v_pred, duration_pred = model(
                            x_t=x_t, t=t,
                            text_input_ids=text_ids, text_mask=text_mask,
                            ref_latent=ref_latent, ref_mask=ref_mask,
                            caption_input_ids=caption_ids, caption_mask=caption_mask,
                            latent_mask=x_mask,
                            text_condition_dropout=text_cond_drop,
                            speaker_condition_dropout=speaker_drop_for_model,
                            caption_condition_dropout=caption_drop_for_model,
                            duration_features=duration_features,
                            duration_has_speaker=duration_has_speaker,
                            duration_has_caption=duration_has_caption,
                        )
                    else:
                        # v1/v2: duration predictor なし
                        v_pred = model(
                            x_t=x_t, t=t,
                            text_input_ids=text_ids, text_mask=text_mask,
                            ref_latent=ref_latent, ref_mask=ref_mask,
                            caption_input_ids=caption_ids, caption_mask=caption_mask,
                            latent_mask=x_mask,
                        )
                        duration_pred = None

                v_pred = v_pred.float()
                rf_loss = compute_rf_loss(
                    pred=v_pred, target=v_target.float(),
                    loss_mask=x_mask, valid_mask=x_mask_valid,
                    mode=train_cfg.rf_loss_mode,
                )

                duration_loss = torch.zeros((), device=device, dtype=torch.float32)
                if use_duration and duration_pred is not None:
                    duration_target = torch.log1p(num_frames.float())
                    duration_loss = F.huber_loss(
                        duration_pred.float(), duration_target,
                        delta=float(train_cfg.duration_huber_delta), reduction="mean",
                    )

                loss = rf_loss + float(train_cfg.duration_loss_weight) * duration_loss
                (loss / float(accum_steps)).backward()
                accum_loss    += loss.detach()
                accum_rf_loss += rf_loss.detach()

                if not should_step:
                    continue

                step_loss    = (accum_loss    / float(accum_steps)).item()
                step_rf_loss = (accum_rf_loss / float(accum_steps)).item()
                accum_loss.zero_()
                accum_rf_loss.zero_()

                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    clip_grad_norm if clip_grad_norm > 0 else float("inf"),
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                if ema_model is not None:
                    ema_model.update(model)
                step += 1
                _step_times.append(_time.monotonic())
                if len(_step_times) > _MAX_TIME_WINDOW + 1:
                    _step_times.pop(0)

                # 最初の5ステップは強制ログ出力（早期ETA概算のため）
                if step <= 5 or step % args.log_every == 0:
                    lr_val = current_lr(optimizer)
                    # 残り時間推定（2ステップ目から即座に概算を出す）
                    if len(_step_times) >= 2:
                        elapsed = _step_times[-1] - _step_times[0]
                        n_intervals = len(_step_times) - 1
                        sec_per_step = elapsed / n_intervals
                        remaining_steps = args.max_steps - step
                        eta_sec = sec_per_step * remaining_steps
                        # 〇時間〇分〇秒 形式でフォーマット
                        def _fmt_eta(s):
                            s = int(s)
                            h, rem = divmod(s, 3600)
                            m, sec = divmod(rem, 60)
                            if h > 0:
                                return f"{h}時間{m}分"
                            elif m > 0:
                                return f"{m}分{sec}秒"
                            else:
                                return f"{sec}秒"
                        speed_str = f"{1.0/sec_per_step:.3f}steps/s" if sec_per_step > 0 else "?"
                        print(f"step={step} loss={step_loss:.6f} lr={lr_val:.3e} speed={speed_str} eta={_fmt_eta(eta_sec)}")
                    else:
                        print(f"step={step} loss={step_loss:.6f} lr={lr_val:.3e}")
                    if wandb_run is not None:
                        wandb_run.log({"train/loss": step_loss, "train/lr": lr_val}, step=step)
                    if _metrics_log_file is not None:
                        _wmetrics = {"type": "train", "step": step, "loss": step_loss, "rf_loss": step_rf_loss, "lr": lr_val}
                        _metrics_log_file.write(json.dumps(_wmetrics) + "\n")
                    if args.resource_logging:
                        _log_resource_snapshot(model, device, f"step={step}")

                if step % args.save_every == 0:
                    print(f"チェックポイント保存中 (step={step})...")
                    save_lora_checkpoint(
                        output_dir=output_dir, model=model,
                        optimizer=optimizer, scheduler=scheduler, step=step,
                        base_model_path=args.base_model,
                        base_model_cfg=base_model_cfg_dict,
                        lora_cfg_dict=lora_cfg_dict,
                        train_cfg=train_cfg, ema_model=ema_model,
                        save_full=args.save_full,
                    )
                    print(f"チェックポイント保存完了: step={step}")

                if has_validation and step % args.valid_every == 0:
                    valid_metrics = run_validation(
                        model=model, loader=valid_loader, train_cfg=train_cfg,
                        device=device, use_bf16=use_bf16, distributed=False,
                    )
                    v_loss = valid_metrics["loss"]
                    print(f"valid step={step} loss={v_loss:.6f}")
                    if wandb_run is not None:
                        wandb_run.log({"valid/loss": v_loss}, step=step)
                    if _metrics_log_file is not None:
                        _vmetrics = {"type": "valid", "step": step, "loss": v_loss, "rf_loss": valid_metrics.get("rf_loss", 0.0)}
                        _metrics_log_file.write(json.dumps(_vmetrics) + "\n")

                    # ベストval保存
                    best_dir = save_lora_best_val(output_dir, model, ema_model, step, v_loss)
                    print(f"best val checkpoint: {best_dir.name} (loss={v_loss:.6f})")

                    if early_stopper is not None:
                        if early_stopper.step(score=v_loss, current_step=step):
                            print(f"Early Stopping: best step={early_stopper.best_step} loss={early_stopper.best_score:.6f}")
                            break

                if step >= args.max_steps:
                    break
                if early_stopper is not None and early_stopper.should_stop:
                    break

        # 最終チェックポイント保存
        print("最終チェックポイントを保存中...")
        save_lora_final(
            output_dir=output_dir,
            model=model,
            ema_model=ema_model,
            save_full=args.save_full,
            optimizer=optimizer,
            scheduler=scheduler,
            base_model_path=args.base_model,
            base_model_cfg=base_model_cfg_dict,
            lora_cfg_dict=lora_cfg_dict,
            step=step,
        )
        _final_dirs = ["lora_checkpoint_final_ema"]
        if args.save_full:
            _final_dirs.append("lora_checkpoint_final_full")
        print(f"学習完了 (step={step}): " + ", ".join(_final_dirs))
        if args.resource_logging:
            _log_resource_snapshot(model, device, "final", include_params=True)

        if wandb_run is not None:
            wandb_run.summary["train/final_step"] = step

    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if _metrics_log_file is not None:
            _metrics_log_file.close()
            _metrics_log_file = None

        # DataLoaderワーカーを先にシャットダウン（SIGINTで中断した際のpickleエラー抑制）
        for _dl in [loader, valid_loader]:
            if _dl is None:
                continue
            try:
                _dl._iterator = None  # イテレータを解放
            except Exception:
                pass
            try:
                if hasattr(_dl, "_workers") and _dl._workers:
                    for _w in _dl._workers:
                        try:
                            _w.terminate()
                        except Exception:
                            pass
            except Exception:
                pass

        # VRAMアンロード（学習終了・中断いずれの場合も実行）
        print("モデルをVRAMからアンロード中...")
        try:
            model.cpu()
        except Exception:
            pass
        if ema_model is not None:
            try:
                # EMAのshadow重みもCPU上に残るだけなのでclearして解放
                ema_model.shadow.clear()
                ema_model.backup.clear()
            except Exception:
                pass
        del model
        if ema_model is not None:
            del ema_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("VRAMアンロード完了")


if __name__ == "__main__":
    main()
