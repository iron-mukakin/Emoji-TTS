"""Irodori-TTS package: text-conditioned RF diffusion over DACVAE latents."""

from .config import ModelConfig, TrainConfig
from .lora import LORA_TARGET_PRESETS
from .model import TextToLatentRFDiT
from .tokenizer import PretrainedTextTokenizer

# フォーク版の版数（単一定義源は model_version.py、台帳は docs/version_management.md）
from .model_version import FORK_VERSION

__version__ = FORK_VERSION

__all__ = [
    "LORA_TARGET_PRESETS",
    "ModelConfig",
    "PretrainedTextTokenizer",
    "TextToLatentRFDiT",
    "TrainConfig",
    "__version__",
]
