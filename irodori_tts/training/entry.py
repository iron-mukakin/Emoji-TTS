"""v5 世代学習の入口（上流 ``train.py`` の本文をそのまま受け継いだ vendored モジュール）。

上流ではこのコードが ``train.py`` そのものだが、このフォークは v1〜v4 の実装を
``train.py`` に保持しているため同じファイルを共有できない（フォーク拡張）。
``train.py`` の入口がモデル世代を v5 と判定したとき、このモジュールの
:func:`main` へ委譲する。ここで呼ぶ処理手順は :mod:`irodori_tts.training` にある。
"""

from __future__ import annotations

import argparse
import contextlib
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist

from irodori_tts.config import ModelConfig, TrainConfig, dump_configs
from irodori_tts.progress import TrainProgress
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.checkpoints import CheckpointRetention
from irodori_tts.training.cli import load_run_config, parse_args
from irodori_tts.training.config_checks import (
    configure_tf32,
    resolve_mode_settings,
    resolve_precision,
    validate_run_config,
)
from irodori_tts.training.data import build_training_data
from irodori_tts.training.distributed import DistributedContext, setup_distributed
from irodori_tts.training.early_stopping import EarlyStopping
from irodori_tts.training.ema import EMAModel
from irodori_tts.training.loop import Trainer
from irodori_tts.training.model_setup import (
    ResumePosition,
    build_optimization,
    build_training_model,
    check_frozen_student_matches_teacher,
    restore_resume_state,
    write_initialization_audit,
)
from irodori_tts.training.text_assets import load_text_tokenizer


def set_seed(seed: int) -> None:
    """Seed the Python and torch generators of this process."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_wandb(model_cfg: ModelConfig, train_cfg: TrainConfig, output_dir: Path):
    """Start the Weights & Biases run of the main process."""
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging is enabled, but `wandb` is not installed. "
            "Install it with `pip install wandb`."
        ) from exc
    wandb_run = wandb.init(
        project=train_cfg.wandb_project,
        entity=train_cfg.wandb_entity,
        name=train_cfg.wandb_run_name,
        mode=train_cfg.wandb_mode,
        dir=str(output_dir),
        config={
            "model": asdict(model_cfg),
            "train": asdict(train_cfg),
            "script": "train.py",
        },
    )
    print(
        f"W&B enabled: project={train_cfg.wandb_project} mode={train_cfg.wandb_mode} run={wandb_run.name if wandb_run is not None else train_cfg.wandb_run_name}"
    )
    return wandb_run


def progress_description(train_cfg: TrainConfig) -> str:
    """Title of the progress bar."""
    if train_cfg.train_mode == "duration_only":
        return "Train Duration"
    if train_cfg.train_mode == "meanflow_distill":
        return "Train MeanFlow"
    return "Train RF"


def run_training(
    args: argparse.Namespace, dist_ctx: DistributedContext, cleanup: contextlib.ExitStack
) -> None:
    """Run the training that ``args`` describes on this process. What it opens (the W&B
    run, the progress bar) is registered with ``cleanup``."""
    is_main_process = dist_ctx.is_main_process
    device = dist_ctx.device

    # 1. Configuration: file, command line and resume checkpoint; then everything that
    #    can be checked before a model or a dataset exists, the base checkpoint included.
    run = load_run_config(args, is_main_process=is_main_process)
    set_seed(run.train_cfg.seed + dist_ctx.rank)
    run = resolve_mode_settings(run)
    for warning in validate_run_config(run):
        if is_main_process:
            print(warning)
    train_cfg = resolve_precision(run.train_cfg, device, is_main_process=is_main_process)
    run = replace(run, train_cfg=train_cfg)
    model_cfg = run.model_cfg
    configure_tf32(train_cfg, device, is_main_process=is_main_process)
    base = load_run_base(run)

    output_dir = Path(train_cfg.output_dir)
    if is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        dump_configs(output_dir / "config.json", model_cfg, train_cfg)
        print(f"Compute precision={train_cfg.precision} (weights/optimizer states kept in fp32).")
    if dist_ctx.distributed:
        dist.barrier()
    if is_main_process and dist_ctx.distributed:
        print(f"DDP enabled: world_size={dist_ctx.world_size} (local_rank={dist_ctx.local_rank})")
    wandb_run = None
    if train_cfg.wandb_enabled and is_main_process:
        wandb_run = init_wandb(model_cfg, train_cfg, output_dir)
        cleanup.callback(wandb_run.finish)

    # 2. Data.
    tokenizer = load_text_tokenizer(run, base, dist_ctx)
    data = build_training_data(model_cfg, train_cfg, tokenizer, dist_ctx)
    retention = CheckpointRetention(
        output_dir,
        train_cfg,
        has_validation=data.valid_loader is not None and train_cfg.valid_every > 0,
        is_main_process=is_main_process,
    )

    # 3. Model, optimizer and, with --resume, the state of the interrupted run.
    training_model = build_training_model(run, tokenizer, dist_ctx, base)
    # The model holds its own copy of the weights.
    del base
    optimizer, scheduler = build_optimization(training_model.raw_model, train_cfg, dist_ctx)
    start = ResumePosition()
    if run.resume is not None:
        start = restore_resume_state(
            run.resume,
            training_model=training_model,
            optimizer=optimizer,
            scheduler=scheduler,
            data=data,
            train_cfg=train_cfg,
            dist_ctx=dist_ctx,
        )
    if is_main_process:
        write_initialization_audit(training_model.raw_model, output_dir)
    if training_model.teacher is not None:
        check_frozen_student_matches_teacher(training_model.raw_model, training_model.teacher)

    # フォーク拡張 (v2.80): EMA・早期停止（レガシー train.py からの移植）。既定は無効。
    # EMA はメインプロセスのみが持つ（チェックポイント保存と同じ rank で動き、追加通信は
    # 不要）。--resume で前の実行の .pt に "ema" 状態があれば復元し、無いもの（レガシー
    # 由来の checkpoint など）は復元済み重みから shadow を初期化して step_count=0 から
    # 続ける。LoRA との併用は validate_run_config で拒否済み。
    ema_model = None
    if train_cfg.ema_decay is not None and is_main_process:
        ema_model = EMAModel(training_model.raw_model, decay=train_cfg.ema_decay)
        ema_state = run.resume.payload.get("ema") if run.resume is not None else None
        if ema_state is not None:
            ema_model.load_state_dict(ema_state)
            # shadow は保存時の device で読み込まれるため、現在のパラメータの device へ
            # 揃える（float32 のまま）。
            params = dict(training_model.raw_model.named_parameters())
            for name, tensor in list(ema_model.shadow.items()):
                param = params.get(name)
                if param is not None:
                    ema_model.shadow[name] = tensor.to(param.device)
        if is_main_process:
            print(f"EMA enabled: decay={train_cfg.ema_decay} (inference copies saved as *_ema.pt)")
    # 早期停止: 全 rank が同一設定で持つ。validation loss は reduce 済みで全 rank 共通の
    # ため、同じ判定に至る（valid_ratio/valid_every の必須条件は validate_run_config が検証）。
    early_stopper = (
        EarlyStopping(
            patience=train_cfg.early_stopping_patience,
            min_delta=train_cfg.early_stopping_min_delta,
        )
        if train_cfg.early_stopping
        else None
    )
    if is_main_process and early_stopper is not None:
        print(
            f"Early stopping enabled: patience={train_cfg.early_stopping_patience} "
            f"min_delta={train_cfg.early_stopping_min_delta}"
        )

    # 4. Training.
    progress = TrainProgress(
        max_steps=train_cfg.max_steps,
        start_step=start.step,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        enabled=train_cfg.progress,
        show_all_ranks=train_cfg.progress_all_ranks,
        description=progress_description(train_cfg),
    )
    cleanup.callback(progress.close)
    Trainer(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        training_model=training_model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        dist_ctx=dist_ctx,
        output_dir=output_dir,
        retention=retention,
        start=start,
        progress=progress,
        wandb_run=wandb_run,
        ema_model=ema_model,
        early_stopper=early_stopper,
    ).train()


def _destroy_process_group() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    dist_ctx: DistributedContext = setup_distributed(args.device)
    # Closes what the run opened, in reverse order, whether it finishes or fails, during
    # setup too: the progress bar, the W&B run, the DDP process group.
    with contextlib.ExitStack() as cleanup:
        if dist_ctx.distributed:
            cleanup.callback(_destroy_process_group)
        run_training(args, dist_ctx, cleanup)
