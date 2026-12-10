"""設定タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

from pathlib import Path

import gradio as gr

import dataset_tools
from gui_src import settings
from gui_src.env_report import _environment_report_md
from gui_src.paths import (
    DEFAULT_EMOJI_PROMPT_FILE,
    DEFAULT_TAG_PROMPT_FILE,
    DEFAULT_VOICE_PROMPT_FILE,
)
from gui_src.settings import _remember_setting
from gui_src.theme import _THEME_MODE_CHOICES, _theme_mode_key


def build_settings_tab():
    with gr.Tab("⚙️ 設定"):
        gr.Markdown("### 環境情報・ライブラリチェック")
        gr.Markdown(
            "python / torch / CUDA / GPU のバージョンと、任意ライブラリ"
            "（flash_attn など）の導入状況を表示します。"
            "flash_attn が未導入の場合は attention が SDPA バックエンドで動作します。"
        )
        env_md = gr.Markdown(_environment_report_md())
        env_refresh_btn = gr.Button("🔄 環境情報を再収集")
        env_refresh_btn.click(fn=_environment_report_md, outputs=[env_md])

        gr.Markdown("### システムプロンプトファイル")
        gr.Markdown(
            "絵文字キャプション / 音声分析キャプション / v5音声スタイルcaptionのシステムプロンプトは"
            "外部テキストファイルから読み込みます。空欄の場合は `gui_setting/` 内の"
            "既定ファイルを使用します。指定パスは temp 設定ファイルに保存され、"
            "次回起動時も復元されます。🎙️ Dataset作成タブの絵文字キャプション実行時に使用されます。"
        )
        with gr.Row():
            emoji_prompt_file_tb = gr.Textbox(
                label="絵文字キャプション用システムプロンプトファイル (.txt)",
                value=settings._PROMPT_FILES.get("emoji", str(DEFAULT_EMOJI_PROMPT_FILE)),
            )
            voice_prompt_file_tb = gr.Textbox(
                label="音声分析キャプション用システムプロンプトファイル (.txt)",
                value=settings._PROMPT_FILES.get("voice", str(DEFAULT_VOICE_PROMPT_FILE)),
            )
            tag_prompt_file_tb = gr.Textbox(
                label="v5音声スタイルcaption用システムプロンプトファイル (.txt)",
                value=settings._PROMPT_FILES.get("tag", str(DEFAULT_TAG_PROMPT_FILE)),
            )
        prompt_check_btn = gr.Button("📄 指定ファイルの内容を確認")
        prompt_check_md = gr.Markdown()

        def _on_prompt_path(kind: str, default_file: Path, value: str) -> None:
            val = str(value).strip() or str(default_file)
            settings._PROMPT_FILES[kind] = val
            _remember_setting(f"{kind}_prompt_file", val)

        def _check_prompt_files(emoji_path: str, voice_path: str, tag_path: str) -> str:
            _on_prompt_path("emoji", DEFAULT_EMOJI_PROMPT_FILE, emoji_path)
            _on_prompt_path("voice", DEFAULT_VOICE_PROMPT_FILE, voice_path)
            _on_prompt_path("tag", DEFAULT_TAG_PROMPT_FILE, tag_path)
            out: list[str] = []
            for label, kind, default_file in (
                ("EMOJI_ANNOTATIONS", "emoji", DEFAULT_EMOJI_PROMPT_FILE),
                ("VOICE_ANALYSIS_CAPTION_RULES", "voice", DEFAULT_VOICE_PROMPT_FILE),
                ("TAG_CAPTION_RULES", "tag", DEFAULT_TAG_PROMPT_FILE),
            ):
                path = settings._PROMPT_FILES[kind]
                try:
                    text = dataset_tools.load_system_prompt_file(
                        path, Path(default_file), label,
                    )
                    preview = text[:300] + ("…" if len(text) > 300 else "")
                    out.append(
                        f"**{label}** ✅ `{path}`（{len(text)}文字）\n\n```\n{preview}\n```"
                    )
                except Exception as e:
                    out.append(f"**{label}** ❌ {e}")
            return "\n\n".join(out)

        prompt_check_btn.click(
            _check_prompt_files,
            inputs=[emoji_prompt_file_tb, voice_prompt_file_tb, tag_prompt_file_tb],
            outputs=[prompt_check_md],
        )
        emoji_prompt_file_tb.change(
            lambda v: _on_prompt_path("emoji", DEFAULT_EMOJI_PROMPT_FILE, v),
            inputs=[emoji_prompt_file_tb], outputs=None,
        )
        voice_prompt_file_tb.change(
            lambda v: _on_prompt_path("voice", DEFAULT_VOICE_PROMPT_FILE, v),
            inputs=[voice_prompt_file_tb], outputs=None,
        )
        tag_prompt_file_tb.change(
            lambda v: _on_prompt_path("tag", DEFAULT_TAG_PROMPT_FILE, v),
            inputs=[tag_prompt_file_tb], outputs=None,
        )

        gr.Markdown("### 外観")
        gr.Markdown(
            "*GUIの配色を選択します。選択その場で適用され、temp設定に保存されます"
            "（次回起動時も同じテーマが適用されます）。*"
        )
        theme_radio = gr.Radio(
            label="テーマ",
            choices=list(_THEME_MODE_CHOICES.keys()),
            value=next(
                (k for k, v in _THEME_MODE_CHOICES.items() if v == _theme_mode_key()),
                "システム準拠",
            ),
        )
        theme_status = gr.Markdown()

        def _on_theme_change(mode: str) -> str:
            _remember_setting("theme_mode", mode)
            return (
                f"✅ 「{mode}」を適用しました。"
                "設定は保存済みで、次回起動時にも自動適用されます。"
            )

        theme_radio.change(
            _on_theme_change,
            inputs=[theme_radio],
            outputs=[theme_status],
            js="(mode) => { try { window.__irodoriApplyTheme(window.__irodoriThemeMap[mode]); } catch (e) {} return [mode]; }",
        )
