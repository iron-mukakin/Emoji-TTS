"""チェックポイント変換タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import gradio as gr

from gui_src.lora_tab import _run_lora_convert
from gui_src.merge_tab import _run_convert
from gui_src.scanners import _scan_lora_full_adapters, _scan_train_checkpoints


def build_convert_tab():
    initial_train_ckpts      = _scan_train_checkpoints()
    with gr.Tab("🔄 チェックポイント変換"):
        with gr.Tab("📦 通常チェックポイント変換"):
            gr.Markdown(
                "## .pt → .safetensors 変換\n"
                "学習チェックポイント（`.pt`）を推論用の `.safetensors` 形式に変換します。\n"
                "変換後のファイルは元の `.pt` と同じフォルダに保存されます。"
            )

            with gr.Row():
                conv_input = gr.Dropdown(
                    label="変換対象の .pt ファイル",
                    choices=initial_train_ckpts,
                    value=initial_train_ckpts[-1] if initial_train_ckpts else None,
                    allow_custom_value=True, scale=4,
                )
                conv_refresh_btn = gr.Button("🔄 更新", scale=1)

            conv_btn    = gr.Button("⚙️ 変換実行", variant="primary", size="lg")
            conv_status = gr.Textbox(label="変換結果", interactive=False, lines=6)

            conv_refresh_btn.click(
                lambda: gr.Dropdown(choices=_scan_train_checkpoints(), value=(_scan_train_checkpoints() or [None])[-1]),
                outputs=[conv_input],
            )
            conv_btn.click(_run_convert, inputs=[conv_input], outputs=[conv_status])

        with gr.Tab("🚀 LoRA変換"):
            gr.Markdown(
                "## LoRA Full版 → EMA版 変換\n"
                "`_full` フォルダの EMA shadow 重みから、推論用の `_ema` フォルダを生成します。\n\n"
                "> **必要条件**: LoRA学習時に `--save-full` と `--ema-decay` を指定して保存したチェックポイント"
            )

            with gr.Row():
                lora_conv_input = gr.Dropdown(
                    label="変換対象の _full フォルダ",
                    choices=_scan_lora_full_adapters(),
                    value=(_scan_lora_full_adapters() or [None])[-1],
                    allow_custom_value=True, scale=4,
                )
                lora_conv_refresh_btn = gr.Button("🔄 更新", scale=1)

            lora_conv_force = gr.Checkbox(label="既存の出力を上書き (--force)", value=False)
            lora_conv_btn = gr.Button("⚙️ LoRA変換実行", variant="primary", size="lg")
            lora_conv_status = gr.Textbox(label="変換結果", interactive=False, lines=8)

            lora_conv_refresh_btn.click(
                lambda: gr.Dropdown(choices=_scan_lora_full_adapters(), value=(_scan_lora_full_adapters() or [None])[-1]),
                outputs=[lora_conv_input],
            )
            lora_conv_btn.click(
                _run_lora_convert,
                inputs=[lora_conv_input, lora_conv_force],
                outputs=[lora_conv_status],
            )
