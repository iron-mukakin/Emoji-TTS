"""paths. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from pathlib import Path

import dataset_tools

BASE_DIR         = Path(__file__).resolve().parents[1]

CHECKPOINTS_DIR  = BASE_DIR / "checkpoints"

CONFIGS_DIR      = BASE_DIR / "configs"

LOGS_DIR         = BASE_DIR / "logs"

OUTPUTS_DIR      = BASE_DIR / "outputs_gradio"

LORA_DIR         = BASE_DIR / "lora"

DEFAULT_HF_REPO  = "Aratako/Irodori-TTS-v4.1-Small"

DEFAULT_CONFIG   = "train_v5_small_general.yaml"

DEFAULT_PREPARE_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"

PREPARE_CODEC_REPO_CHOICES = [
    "Aratako/Semantic-DACVAE-Japanese-32dim",  # v2/v3/v4 (dim32)
    "facebook/dacvae-watermarked",             # v1 (dim128)
]

# 追加学習・LoRA のデフォルトベースモデル探索順（新しい世代から）
DEFAULT_BASE_MODEL_CANDIDATES = [
    "Aratako_Irodori-TTS-v5-Small",
    "Aratako_Irodori-TTS-v4.1-Small",
    "Aratako_Irodori-TTS-v4-Small",
    "Aratako_Irodori-TTS-500M-v3",
]

FIXED_SECONDS    = 30.0

DATASET_TOOLS    = BASE_DIR / "dataset_tools.py"

DEFAULT_DATASET_DIR = BASE_DIR / "my_dataset"

SPEAKERS_DIR        = BASE_DIR / "speakers"

# GUI設定置き場（システムプロンプトの初期txtはリポジトリ同梱、一時設定ファイルはgit外）
GUI_SETTING_DIR           = BASE_DIR / "gui_setting"

GUI_SETTINGS_TEMP         = GUI_SETTING_DIR / "gui_settings_temp.json"

DEFAULT_EMOJI_PROMPT_FILE = dataset_tools.DEFAULT_EMOJI_PROMPT_FILE

DEFAULT_VOICE_PROMPT_FILE = dataset_tools.DEFAULT_VOICE_PROMPT_FILE

DEFAULT_TAG_PROMPT_FILE   = dataset_tools.DEFAULT_TAG_PROMPT_FILE
