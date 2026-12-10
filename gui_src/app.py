"""GUI 本体: build_ui / main（旧 gradio_app.py からの移行）。

タブのレイアウト自体は gui_src/ui/ 側のビルダー関数に相当。
ここには共通ヘッダ処理とタブ合成、サーバー起動だけを残す。
"""
from __future__ import annotations

import argparse

import gradio as gr

from gui_src import settings as _settings
from gui_src import tag_helpers as _tag_helpers
from gui_src import theme as _theme
from gui_src.paths import GUI_SETTINGS_TEMP
from gui_src.runtime import _ensure_default_model
from gui_src.ui import (
    convert as _ui_convert,
)
from gui_src.ui import (
    dataset as _ui_dataset,
)
from gui_src.ui import (
    inference as _ui_inference,
)
from gui_src.ui import (
    lora_merge as _ui_lora_merge,
)
from gui_src.ui import (
    lora_train as _ui_lora_train,
)
from gui_src.ui import (
    manifest as _ui_manifest,
)
from gui_src.ui import (
    merge as _ui_merge,
)
from gui_src.ui import (
    quantize as _ui_quantize,
)
from gui_src.ui import (
    settings_tab as _ui_settings_tab,
)
from gui_src.ui import (
    train as _ui_train,
)
from irodori_tts import model_version
from irodori_tts.legacy_v4.gradio_emoji_palette import EMOJI_PALETTE_CSS


def build_ui() -> gr.Blocks:
    _ensure_default_model()

    with gr.Blocks(title="Irodori-TTS GUI") as demo:
        gr.Markdown("# 🎙️ Irodori-TTS GUI")
        # フォーク版の版数表記（台帳: docs/version_management.md。モデル世代の自動判別と併記）
        gr.Markdown(
            f"**Irodori-TTS フォーク版 v{model_version.FORK_VERSION}** ｜ "
            f"ベース: 上流 {model_version.FORK_BASE_UPSTREAM} ｜ "
            "チェックポイントの世代（v1〜v5）は自動判別して対応ランタイムで実行します"
        )

        with gr.Tabs():
            # タブ1: 推論 / タブ2: Dataset作成 / タブ3: Prepare Manifest / タブ4: 学習
            # タブ5: LoRA学習 / タブ6: モデルマージ / タブ7: LoRAマージ
            # タブ8: チェックポイント変換 / タブ9: モデル量子化 / タブ10: 設定
            _ui_inference.build_inference_tab()
            _ui_dataset.build_dataset_tab()
            _ui_manifest.build_manifest_tab()
            _ui_train.build_train_tab()
            _ui_lora_train.build_lora_train_tab()
            _ui_merge.build_merge_tab()
            _ui_lora_merge.build_lora_merge_tab()
            _ui_convert.build_convert_tab()
            _ui_quantize.build_quantize_tab()
            _ui_settings_tab.build_settings_tab()

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS GUI")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="サーバー起動完了後にブラウザを自動的に開く",
    )
    args = parser.parse_args()

    # temp設定（gui_setting/gui_settings_temp.json）を読み込んでからUIを構築し、
    # 前回ユーザーが入力した値を復元した状態で起動する。
    _settings._load_gui_settings()

    # システム表記（フォーク版の版数。ブラウザUIのヘッダーにも表示される）
    for _line in model_version.fork_version_lines():
        print(f"[GUI] {_line}")

    demo = build_ui()
    restored = _settings._restore_component_values(demo)
    _settings._attach_value_persistence(demo)
    if restored:
        print(f"[GUI] {GUI_SETTINGS_TEMP} から {restored} 件の入力値を復元しました")
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
        inbrowser=bool(args.open_browser),
        theme=gr.themes.Soft(),
        css=EMOJI_PALETTE_CSS + "\n" + _tag_helpers.TAG_HELPER_CSS,
        js=_theme._theme_js() + "\n" + _tag_helpers._tag_autocomplete_js(),
    )
