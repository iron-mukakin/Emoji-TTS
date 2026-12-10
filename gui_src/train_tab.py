"""train_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from pathlib import Path

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False
    pd = None  # type: ignore

import json
import os
import subprocess
import sys
import threading
from datetime import datetime

import yaml

from gui_src.paths import BASE_DIR, CONFIGS_DIR, LOGS_DIR
from gui_src.runtime import _default_base_checkpoint
from irodori_tts import model_version

_TRAIN_LOG_PATH: Path | None = None

_TRAIN_PROC: subprocess.Popen | None = None

_TRAIN_LOG_LOCK = threading.Lock()

# ETA推定用: {"speed": steps/sec, "eta_sec": float, "step": int, "max_steps": int}
_TRAIN_ETA_INFO: dict = {}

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
    from dataclasses import MISSING
    from dataclasses import fields as _dc_fields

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
    # フォーク拡張 (v2.80): --early-stopping* / --ema-decay / --save-full は v5 CLI にも
    # 同名的に移植済みなので、両世代へ同じフラグを渡す（早期停止は v5 では YAML の
    # valid_ratio/valid_every > 0 が必須。未設定なら学習開始時にエラーになる）。
    # --metrics-log-dir と --attention-backend はレガシー専用（v5 は metrics-log を上記で、
    # attention backend はモデル構成で決まる）。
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
    if use_early_stopping:
        cmd += ["--early-stopping",
                "--early-stopping-patience", str(es_patience),
                "--early-stopping-min-delta", str(es_min_delta)]
    if use_ema:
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

    if str(save_mode) in ("Fullのみ", "EMA + Full両方"):
        # v5 では受理されるが実効動作への影響なし（v5 の .pt は常にフル状態）。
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
        text = "... （先頭省略、末尾200行表示）\n" + "\n".join(lines[-200:])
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
