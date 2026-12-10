"""The training loop: micro-batches, optimizer steps, logging, checkpoints, validation."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.optim import current_lr, current_pretrained_text_encoder_lr
from irodori_tts.progress import TrainProgress
from irodori_tts.training import resource_logging
from irodori_tts.training.checkpoints import (
    CheckpointRetention,
    final_checkpoint_path,
    periodic_checkpoint_path,
    runtime_state_for_checkpoint,
    save_checkpoint,
)
from irodori_tts.training.condition_dropout import (
    CONDITION_USAGE_KEYS,
    condition_usage_metrics,
    condition_usage_totals,
)
from irodori_tts.training.data import CudaPrefetchLoader, TrainingData, collect_dataloader_state
from irodori_tts.training.distributed import DistributedContext, reduce_mean, reduce_sum
from irodori_tts.training.duration_metrics import (
    DURATION_CONDITION_GROUP_TOTAL_SIZE,
    DURATION_LENGTH_BUCKET_TOTAL_SIZE,
    duration_condition_group_metrics,
    duration_length_bucket_metrics,
)
from irodori_tts.training.model_setup import ResumePosition, TrainingModel
from irodori_tts.training.reporting import (
    WINDOW_SAMPLING_TOTAL_SIZE,
    StepReport,
    progress_bar_metrics,
    train_log_line,
    train_wandb_metrics,
    validation_log_line,
    validation_wandb_metrics,
    window_sampling_metrics,
    window_sampling_totals,
)
from irodori_tts.training.step import StepContext, StepOutput, training_step
from irodori_tts.training.validation import run_validation


@dataclass
class _StepValues:
    """Losses and metric sums of one optimizer step, on this rank."""

    loss: torch.Tensor
    rf_loss: torch.Tensor
    duration_loss: torch.Tensor
    duration_mae_frames: torch.Tensor
    duration_group_totals: torch.Tensor
    duration_length_totals: torch.Tensor

    @classmethod
    def zeros(cls, device: torch.device) -> _StepValues:
        def scalar() -> torch.Tensor:
            return torch.zeros((), device=device, dtype=torch.float32)

        return cls(
            loss=scalar(),
            rf_loss=scalar(),
            duration_loss=scalar(),
            duration_mae_frames=scalar(),
            duration_group_totals=torch.zeros(
                DURATION_CONDITION_GROUP_TOTAL_SIZE, device=device, dtype=torch.float64
            ),
            duration_length_totals=torch.zeros(
                DURATION_LENGTH_BUCKET_TOTAL_SIZE, device=device, dtype=torch.float64
            ),
        )

    def add(self, out: StepOutput) -> None:
        self.loss += out.loss.detach()
        self.rf_loss += out.rf_loss.detach()
        self.duration_loss += out.duration_loss.detach()
        self.duration_mae_frames += out.duration_mae_frames.detach()
        self.duration_group_totals += out.duration_group_totals
        self.duration_length_totals += out.duration_length_totals

    def take(self, micro_batches: int) -> _StepValues:
        """The values of the step that ``micro_batches`` additions make up: the mean of
        the losses and the sum of the metric totals. This object starts over at zero."""
        taken = _StepValues(
            loss=self.loss / float(micro_batches),
            rf_loss=self.rf_loss / float(micro_batches),
            duration_loss=self.duration_loss / float(micro_batches),
            duration_mae_frames=self.duration_mae_frames / float(micro_batches),
            duration_group_totals=self.duration_group_totals.clone(),
            duration_length_totals=self.duration_length_totals.clone(),
        )
        for value in vars(self).values():
            value.zero_()
        return taken


class Trainer:
    """Runs a prepared training run from its start position to ``max_steps``.

    One optimizer step consumes ``gradient_accumulation_steps`` micro-batches. After a
    step, in this order: the log (every ``log_every`` steps), the periodic checkpoint
    (``save_every``), the validation pass with its best-loss checkpoint (``valid_every``).
    Training ends with a validation pass, unless the last step just had one, and the final
    checkpoint.

    With DDP every rank runs the loop; only the main process logs and writes files.
    """

    def __init__(
        self,
        *,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        training_model: TrainingModel,
        optimizer,
        scheduler,
        data: TrainingData,
        dist_ctx: DistributedContext,
        output_dir: Path,
        retention: CheckpointRetention,
        start: ResumePosition,
        progress: TrainProgress,
        wandb_run=None,
        ema_model=None,
        early_stopper=None,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.raw_model = training_model.raw_model
        self.model = training_model.model
        self.teacher = training_model.teacher
        self.base_init = training_model.base_init
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.data = data
        self.dist_ctx = dist_ctx
        self.output_dir = output_dir
        self.retention = retention
        self.progress = progress
        self.wandb_run = wandb_run
        # フォーク拡張 (v2.80): EMA・早期停止（レガシー train.py からの移植）。既定 None は
        # 従来動作。ema_model はメインプロセスのみが持つ（チェックポイント保存と同じ条件で
        # 動くため追加通信は不要）。early_stopper は全 rank が同一設定で持つ: validation の
        # loss は reduce 済みで全 rank 共通のため、追加通信なしに同じ判定に至る。
        self.ema_model = ema_model
        self.early_stopper = early_stopper

        device = dist_ctx.device
        self.step_ctx = StepContext(
            train_cfg=train_cfg,
            device=device,
            use_bf16=train_cfg.precision == "bf16",
            use_duration_predictor=self.raw_model.cfg.use_duration_predictor,
            teacher=self.teacher,
        )
        self.accum_steps = int(train_cfg.gradient_accumulation_steps)
        self.global_batch_size = train_cfg.batch_size * dist_ctx.world_size * self.accum_steps
        # The prefetcher reads one batch ahead; it reports the position of the batch in
        # training, so checkpoints take the loader state from it.
        self.train_batches = (
            CudaPrefetchLoader(data.loader, device)
            if train_cfg.dataloader_cuda_prefetch and device.type == "cuda"
            else data.loader
        )

        self.step = start.step
        # Number of epochs started (the sampler epoch of the current one, plus one) and the
        # sampler epoch in progress. A resumed run that trains no further batch saves both
        # unchanged.
        self.epoch = start.epochs_started
        self.sampler_epoch = start.epoch
        # Position of the last trained batch within its epoch.
        self.epoch_step = start.epoch_step
        self._start = start
        self._micro_steps = 0
        self._accumulator = _StepValues.zeros(device)
        # Statistics since the last logged step, on this rank.
        self._condition_usage_totals = torch.zeros(
            len(CONDITION_USAGE_KEYS), device=device, dtype=torch.float64
        )
        self._window_sampling_totals = torch.zeros(
            WINDOW_SAMPLING_TOTAL_SIZE, device=device, dtype=torch.float64
        )
        self._cumulative_target_frames = torch.zeros((), device=device, dtype=torch.float64)
        self._cumulative_target_frames.fill_(start.cumulative_target_frames)
        # Step-time diagnostics (see irodori_tts.training.resource_logging). Loader
        # waiting is accumulated per optimizer step; the forward/backward/optimizer
        # split is sampled with a device sync only on the step that gets logged.
        self._diag_data_wait = 0.0
        self._diag_window_steps = 0
        self._diag_last_step_end: float | None = None
        self._diag_probe = False
        self._diag_fwd = 0.0
        self._diag_bwd = 0.0
        self._diag_opt = 0.0
        # ローカルメトリクスログ (フォーク拡張、train_cfg.metrics_log_enabled)。train.py
        # のレガシー形式と同じスキーマで追記し、GUI のメトリクス表示が読み取る。
        self._metrics_log_file = None

    @property
    def _validation_enabled(self) -> bool:
        return self.data.valid_loader is not None and self.train_cfg.valid_every > 0

    def train(self) -> None:
        """Train until ``max_steps`` (or until the early stopping triggers, fork
        extension v2.80), then validate once more if due and save the final
        checkpoint."""
        train_cfg = self.train_cfg
        self.model.train()
        if self.teacher is not None:
            self.teacher.eval()
        if self.scheduler is not None and self.step == 0:
            # Ensure the very first optimizer step uses warmup-scaled LR.
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._log_resources("start")
        self._open_metrics_log()

        try:
            # A restored loader continues its epoch: the sampler already holds that epoch's
            # order, and the batch count goes on from the stored position.
            mid_epoch_resume = self._start.loader_state_restored
            epoch_step_offset = self._start.epoch_step
            next_sampler_epoch = self._start.epoch
            # フォーク拡張 (v2.80): 早期停止の発火フラグ。valid loss は全 rank 共通なので
            # 各 rank が同一の判定に至り、ループ条件を揃えて同時に打ち切れる（追加通信なし）。
            # 停止時の最終保存は通常の checkpoint_final.pt が兼ねる（レガシーの
            # checkpoint_early_stop_*.pt に相当）。
            early_stop = False
            while self.step < train_cfg.max_steps and not early_stop:
                self.sampler_epoch = next_sampler_epoch
                self.data.train_dataset.epoch = self.sampler_epoch
                if self.data.train_sampler is not None and not mid_epoch_resume:
                    self.data.train_sampler.set_epoch(self.sampler_epoch)
                self.epoch = next_sampler_epoch = self.sampler_epoch + 1
                for raw_epoch_step, batch in enumerate(self.train_batches, start=1):
                    self.epoch_step = raw_epoch_step + epoch_step_offset
                    self._diag_before_batch()
                    if not self._micro_step(batch):
                        continue
                    step_values = self._optimizer_step()
                    if self.ema_model is not None:
                        # 更新はメインプロセスのみ（self.ema_model を持つのはそこだけ）。
                        # DDP ラッパーを避け生のモデルの named_parameters を使う。
                        self.ema_model.update(self.raw_model)
                    if self.step % train_cfg.log_every == 0:
                        self._log_step(step_values)
                    if train_cfg.save_every > 0 and self.step % train_cfg.save_every == 0:
                        self._save_periodic_checkpoint()
                    if self._validation_enabled and self.step % train_cfg.valid_every == 0:
                        early_stop = self._validate("valid step")
                    if self.step >= train_cfg.max_steps or early_stop:
                        break
                mid_epoch_resume = False
                epoch_step_offset = 0

            if self._validation_enabled and self.step % train_cfg.valid_every != 0:
                self._validate("valid final step")
            self._save_final_checkpoint()
            self._log_resources("final")
        finally:
            self._close_metrics_log()

    def _micro_step(self, batch: dict) -> bool:
        """Forward and backward of one micro-batch. Returns whether it completes the
        accumulation of an optimizer step."""
        self._micro_steps += 1
        should_step = (self._micro_steps % self.accum_steps) == 0
        # DDP synchronizes gradients in backward; only the last micro-batch of a step
        # needs to.
        sync_context = (
            self.model.no_sync() if self.dist_ctx.distributed and not should_step else nullcontext()
        )
        with sync_context:
            if self._diag_probe:
                self._sync_device()
                t_forward = perf_counter()
            out = training_step(self.model, batch, self.step_ctx)
            if self._diag_probe:
                self._sync_device()
                t_after_forward = perf_counter()
                self._diag_fwd += t_after_forward - t_forward
            (out.loss / float(self.accum_steps)).backward()
            if self._diag_probe:
                self._sync_device()
                self._diag_bwd += perf_counter() - t_after_forward
        self._accumulator.add(out)

        self._condition_usage_totals += condition_usage_totals(out.batch)
        if not self.step_ctx.duration_only:
            window_totals = window_sampling_totals(out.batch)
            self._window_sampling_totals += window_totals
            self._cumulative_target_frames += window_totals[1]
        return should_step

    def _optimizer_step(self) -> _StepValues:
        """Clip, step the optimizer and the scheduler, and count the step. Returns the
        accumulated values of the step."""
        step_values = self._accumulator.take(self.accum_steps)
        if self._diag_probe:
            self._sync_device()
            t_optimizer = perf_counter()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        if self._diag_probe:
            self._sync_device()
            self._diag_opt = perf_counter() - t_optimizer
        self.step += 1
        self._diag_window_steps += 1
        self.progress.update(self.step)
        self._diag_last_step_end = perf_counter()
        return step_values

    def _log_step(self, step_values: _StepValues) -> None:
        """Reduce the step's values over the ranks and report them. Every rank takes part
        in the reductions; the statistics collected since the last log start over."""
        ctx = self.step_ctx
        world_size = self.dist_ctx.world_size
        distributed = self.dist_ctx.distributed

        def mean_over_ranks(value: torch.Tensor) -> float:
            return reduce_mean(value, world_size, distributed).item()

        report = StepReport(
            step=self.step,
            loss=mean_over_ranks(step_values.loss),
            rf_loss=mean_over_ranks(step_values.rf_loss),
            duration_loss=mean_over_ranks(step_values.duration_loss),
            duration_mae_frames=mean_over_ranks(step_values.duration_mae_frames),
            lr=current_lr(self.optimizer),
            pretrained_lr=current_pretrained_text_encoder_lr(self.optimizer),
        )
        if ctx.predicts_duration:
            report.duration_length_metrics = duration_length_bucket_metrics(
                reduce_sum(step_values.duration_length_totals, distributed)
            )
        if ctx.duration_only:
            report.duration_group_metrics = duration_condition_group_metrics(
                reduce_sum(step_values.duration_group_totals, distributed)
            )
        self.progress.log(
            step=self.step,
            epoch=self.epoch,
            epoch_step=self.epoch_step,
            epoch_total=len(self.data.loader),
            metrics=progress_bar_metrics(report, ctx),
            global_batch_size=self.global_batch_size,
        )

        sampling_metrics = condition_usage_metrics(
            reduce_sum(self._condition_usage_totals.clone(), distributed)
        )
        self._condition_usage_totals.zero_()
        if not ctx.duration_only:
            totals = reduce_sum(self._window_sampling_totals.clone(), distributed)
            total_frames = reduce_sum(self._cumulative_target_frames.clone(), distributed)
            sampling_metrics.update(window_sampling_metrics(totals, total_frames))
            self._window_sampling_totals.zero_()
        if not self.dist_ctx.is_main_process:
            return
        self.progress.write(train_log_line(report, ctx))
        self.progress.write("sampling=" + json.dumps(sampling_metrics))
        record = {
            "type": "train",
            "step": self.step,
            "loss": report.loss,
            "rf_loss": report.rf_loss,
            "lr": report.lr,
        }
        if ctx.predicts_duration:
            record["duration_loss"] = report.duration_loss
        self._write_metrics_record(record)
        self._write_resource_diagnostics()
        if self.wandb_run is not None:
            self.wandb_run.log(train_wandb_metrics(report, sampling_metrics, ctx), step=self.step)

    def _sync_device(self) -> None:
        if self.step_ctx.device.type == "cuda":
            torch.cuda.synchronize(self.step_ctx.device)

    def _diag_before_batch(self) -> None:
        """Account for the time the loader kept this rank from starting the step, and
        arm the phase timing when the next optimizer step is the one being logged."""
        now = perf_counter()
        if self._diag_last_step_end is not None:
            self._diag_data_wait += now - self._diag_last_step_end
            self._diag_last_step_end = None
        self._diag_probe = (self.step + 1) % max(1, int(self.train_cfg.log_every)) == 0

    def _write_resource_diagnostics(self) -> None:
        """The log_every resources/timings pair (main process only). The resources line
        shows whole-device VRAM versus this process's footprint; the timings line gives
        the loader wait per step and, for the step just logged, the split between
        forward, backward and the optimizer."""
        if not self.train_cfg.resource_logging:
            return
        self.progress.write(
            resource_logging.resources_line(self.step_ctx.device, f"step={self.step}")
        )
        steps = max(1, self._diag_window_steps)
        self.progress.write(
            f"timings step={self.step}: wait_batch_avg={self._diag_data_wait / steps:.2f}s"
            f" over {steps} step(s)"
            f" | last_step forward={self._diag_fwd:.2f}s backward={self._diag_bwd:.2f}s"
            f" optimizer={self._diag_opt:.2f}s"
        )
        self._diag_data_wait = 0.0
        self._diag_window_steps = 0
        self._diag_fwd = 0.0
        self._diag_bwd = 0.0
        self._diag_opt = 0.0

    def _log_resources(self, phase: str) -> None:
        """Model size, effective batch and a resource snapshot, at the start and end of
        the run. ``device_used`` at ``start`` already includes everything else the
        machine holds on the GPU: on Windows a small ``device_free`` there predicts the
        system-memory fallback that makes every step slow."""
        if not self.train_cfg.resource_logging or not self.dist_ctx.is_main_process:
            return
        total, trainable = resource_logging.param_counts(self.model)
        self.progress.write(
            f"resources {phase}: params total={resource_logging.fmt_millions(total)}"
            f" trainable={resource_logging.fmt_millions(trainable)}"
            f" effective_batch={self.train_cfg.batch_size}x{self.accum_steps}"
            f"x{self.dist_ctx.world_size}"
            f" precision={self.train_cfg.precision}"
        )
        self.progress.write(resource_logging.resources_line(self.step_ctx.device, phase))

    def _open_metrics_log(self) -> None:
        """Open the local metrics log for appending (fork extension, main process only).
        ``train_cfg.metrics_log_dir`` overrides the location; the default matches the
        legacy train.py: ``<output_dir>/logs/metrics_log.jsonl``."""
        if not (self.train_cfg.metrics_log_enabled and self.dist_ctx.is_main_process):
            return
        if self.train_cfg.metrics_log_dir:
            log_dir = Path(self.train_cfg.metrics_log_dir)
        else:
            log_dir = self.output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_log_file = open(log_dir / "metrics_log.jsonl", "a", encoding="utf-8", buffering=1)

    def _close_metrics_log(self) -> None:
        if self._metrics_log_file is not None:
            self._metrics_log_file.close()
            self._metrics_log_file = None

    def _write_metrics_record(self, record: dict) -> None:
        """One JSONL record in the legacy metrics-log schema (the GUI reads that)."""
        if self._metrics_log_file is not None:
            self._metrics_log_file.write(json.dumps(record) + "\n")

    def _resume_state(self) -> tuple[dict, dict]:
        """Loader position and loop counters for a checkpoint. Collective with DDP: every
        rank must call it, whether or not it writes the checkpoint."""
        dataloader_state = collect_dataloader_state(
            self.train_batches,
            distributed=self.dist_ctx.distributed,
            rank=self.dist_ctx.rank,
            world_size=self.dist_ctx.world_size,
        )
        runtime_state = runtime_state_for_checkpoint(
            cumulative_target_frames=self._cumulative_target_frames,
            epoch=self.epoch,
            sampler_epoch=self.sampler_epoch,
            epoch_step=self.epoch_step,
        )
        return dataloader_state, runtime_state

    def _save_checkpoint(self, path: Path, dataloader_state, runtime_state) -> None:
        save_checkpoint(
            path,
            self.raw_model,
            self.optimizer,
            self.scheduler,
            self.step,
            self.model_cfg,
            self.train_cfg,
            base_init=self.base_init,
            dataloader_state=dataloader_state,
            runtime_state=runtime_state,
            ema_model=self.ema_model,
            save_full=self.train_cfg.save_full,
        )

    def _save_periodic_checkpoint(self) -> None:
        dataloader_state, runtime_state = self._resume_state()
        if self.dist_ctx.is_main_process:
            self._save_checkpoint(
                periodic_checkpoint_path(self.output_dir, self.step, self.train_cfg),
                dataloader_state,
                runtime_state,
            )
            self.retention.prune_periodic()

    def _validate(self, label: str) -> bool:
        """Run the validation pass, report it under ``label`` and save a checkpoint if its
        loss is among the best. Returns whether the early stopping (フォーク拡張 v2.80)
        asks the training loop to stop; every rank gets the same answer from the shared
        validation loss, so no extra synchronization is needed."""
        ctx = self.step_ctx
        valid_metrics = run_validation(
            self.model,
            self.data.valid_loader,
            ctx,
            distributed=self.dist_ctx.distributed,
        )
        dataloader_state = None
        runtime_state = None
        if self.retention.enabled:
            dataloader_state, runtime_state = self._resume_state()
        val_loss = float(valid_metrics["loss"])
        early_stop = False
        if self.early_stopper is not None:
            early_stop = self.early_stopper.step(val_loss, self.step)
            if early_stop and self.dist_ctx.is_main_process:
                self.progress.write(
                    f"early stopping triggered at step={self.step}: {self.early_stopper.status()}"
                )
        if not self.dist_ctx.is_main_process:
            return early_stop
        self.progress.write(validation_log_line(label, self.step, valid_metrics, ctx))
        record = {
            "type": "valid",
            "step": self.step,
            "loss": float(valid_metrics["loss"]),
            "rf_loss": float(valid_metrics["rf_loss"]),
        }
        if ctx.predicts_duration:
            record["duration_loss"] = float(valid_metrics["duration_loss"])
        self._write_metrics_record(record)
        if self.wandb_run is not None:
            self.wandb_run.log(validation_wandb_metrics(valid_metrics, ctx), step=self.step)
        best_path = self.retention.save_if_best(
            val_loss=val_loss,
            step=self.step,
            save=lambda path: self._save_checkpoint(path, dataloader_state, runtime_state),
        )
        if best_path is not None:
            self.progress.write(
                f"saved best val checkpoint: {best_path.name} (loss={val_loss:.6f})"
            )
        return early_stop

    def _save_final_checkpoint(self) -> None:
        dataloader_state, runtime_state = self._resume_state()
        if self.dist_ctx.is_main_process:
            self._save_checkpoint(
                final_checkpoint_path(self.output_dir, self.train_cfg),
                dataloader_state,
                runtime_state,
            )
            if self.wandb_run is not None:
                self.wandb_run.summary["train/final_step"] = self.step
            self.progress.write(f"Training finished at step={self.step}.")
