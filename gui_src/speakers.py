"""speakers. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import json
from pathlib import Path

from gui_src.paths import SPEAKERS_DIR
from gui_src.runtime import (
    _build_runtime_key,
    _model_version_label,
    _peek_model_version_from_checkpoint,
    _resolve_checkpoint_path_infer,
)
from irodori_tts.inference_runtime import (
    RuntimeKey as V5RuntimeKey,
)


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
        )
        from irodori_tts.inference_runtime import (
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
            # v5 の RuntimeKey にもウォーターマークフィールドがあるが、照合するのは下記の
            # 共通フィールドのみ（このパネルにウォーターマーク指定は無いため既定値のまま）。
            # （組み立て自体は推論タブの _load_model_v5 と同じ。）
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
    msg += "  ref.wav / ref.pt / profile.json\n"
    msg += f"  潜在 shape: {tuple(latent.shape)}  ({duration_sec}秒)\n"
    msg += f"  使用モデル: {version_label} (latent_dim={ldim}, codec={_cached_key.codec_repo})"
    if trimmed:
        msg += "\n  （30秒にトリム済み）"
    return msg
