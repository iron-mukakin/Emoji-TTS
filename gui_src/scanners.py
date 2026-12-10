"""scanners. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from gui_src.paths import (
    BASE_DIR,
    CHECKPOINTS_DIR,
    CONFIGS_DIR,
    LORA_DIR,
    OUTPUTS_DIR,
    SPEAKERS_DIR,
)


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
