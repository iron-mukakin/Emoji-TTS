"""env_report. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import sys

from gui_src.paths import BASE_DIR
from irodori_tts import model_version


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
