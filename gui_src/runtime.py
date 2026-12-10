"""runtime. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from gui_src.paths import CHECKPOINTS_DIR, DEFAULT_BASE_MODEL_CANDIDATES, DEFAULT_HF_REPO
from gui_src.scanners import _scan_checkpoints
from irodori_tts import model_version
from irodori_tts.inference_runtime import (
    RuntimeKey as V5RuntimeKey,
)
from irodori_tts.inference_runtime import (
    clear_cached_runtime as clear_v5_runtime,
)
from irodori_tts.inference_runtime import (
    get_cached_runtime as get_v5_cached_runtime,
)
from irodori_tts.legacy_v4.inference_runtime import (
    RuntimeKey,
    clear_cached_runtime,
    default_runtime_device,
    get_cached_runtime,
    list_available_runtime_precisions,
)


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

def _peek_meanflow_from_checkpoint(checkpoint_path: str) -> bool:
    """チェックポイント設定がMeanFlow形式（CFG焼き込み済み）ならTrue。判定不能ならFalse。
    （フォーク拡張: Phase A3のUIゲーティング用。エンジン側 request.resolve_guidance とは
    独立に、埋め込まれた flow_parameterization だけを軽量に読む。）"""
    cfg = _peek_checkpoint_config(checkpoint_path)
    if not cfg:
        return False
    return str(cfg.get("flow_parameterization", "")).strip().lower() == "meanflow"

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
                   split_rare_tokens=False, enable_watermark=True) -> tuple[str, str]:
    """v5チェックポイントを上流v5ランタイムでロードする。戻り値: (status_text, codec_repo)。

    フォーク拡張: 上流gradioは単一入口だが、フォークはv4以前と共存するため
    版数ディスパッチのv5側として使う。ウォーターマークは上流では無条件適用だが、
    フォークでは enable_watermark フラグでレガシーUIと同じ操作系にした（Phase A1）。"""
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
        enable_watermark=bool(enable_watermark),
    )
    _, reloaded = get_v5_cached_runtime(key)
    status = "モデルを読み込みました" if reloaded else "モデルは既にロード済みです（再利用）"
    watermark_note = (
        "SilentCipher（有効: 利用可能な場合に適用）" if enable_watermark
        else "SilentCipher（無効: 適用しません）"
    )
    status_text = (
        f"{status}\n"
        f"checkpoint: {key.checkpoint}"
        f"\nモデルバージョン: {info.label} (latent_dim={info.latent_dim})\n"
        f"model_device: {key.model_device} / {key.model_precision}\n"
        f"codec_device: {key.codec_device} / {key.codec_precision}\n"
        f"codec_repo: {key.codec_repo}"
        f"\nwatermark: {watermark_note}"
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
            enable_watermark=enable_watermark,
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
