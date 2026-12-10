"""lora_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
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
from gui_src.runtime import _detect_model_version_from_runtime
from gui_src.train_tab import _lora_generation_mismatch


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

_LORA_TRAIN_PROC: subprocess.Popen | None = None

_LORA_TRAIN_LOG_PATH: Path | None = None

_LORA_TRAIN_LOG_LOCK = threading.Lock()

# ETA推定用: {"speed": steps/sec, "eta_sec": float, "step": int, "max_steps": int}
_LORA_ETA_INFO: dict = {}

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
