"""モデル量子化タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import gradio as gr

from gui_src.quantize_tab import _quant_scan, _run_quantize_ui
from irodori_tts.quantization import (
    DEFAULT_INT4_GROUP_SIZE,
    INT4_GROUP_SIZES,
    QUANTIZATION_CLI_CHOICES,
    QUANTIZATION_PROFILES,
)


def build_quantize_tab():
    with gr.Tab("⚖️ モデル量子化"):
        gr.Markdown(
            "## モデル量子化\n"
            "推論用 `.safetensors` チェックポイントを torchao 量子化チェックポイント（int8 / int4 / float8）へ変換します。\n"
            "出力ファイルはそのまま推論タブ・推論CLIで読み込めます。\n"
            "v5 チェックポイントと v1〜v4 チェックポイントの両方に対応しています（世代はファイルから自動判別し、v1〜v4 は旧量子化経路で処理します）。\n\n"
            "> **前提**: torchao のインストールが必要です（`uv sync --extra quantization`）\n"
            "> **注意**: 量子化済みチェックポイントは推論専用です。学習再開や再量子化には使用できません。\n"
            "> 学習チェックポイント（`.pt`）が対象の場合は、先にチェックポイント変換タブで `.safetensors` へ変換してください。"
        )

        initial_quant_ckpts = _quant_scan()

        with gr.Row():
            quant_input = gr.Dropdown(
                label="量子化対象の .safetensors ファイル",
                choices=initial_quant_ckpts,
                value=initial_quant_ckpts[-1] if initial_quant_ckpts else None,
                allow_custom_value=True, scale=4,
            )
            quant_refresh_btn = gr.Button("🔄 更新", scale=1)

        with gr.Row():
            quant_method = gr.Dropdown(
                label="量子化方式",
                choices=list(QUANTIZATION_CLI_CHOICES),
                value="int8-weight-only",
                info="int8-weight-only: 推奨・品質維持 / int8-dynamic: 追加削減 / int4: 最小サイズ / float8: 学習済み大型向け",
                scale=3,
            )
            quant_profile = gr.Dropdown(
                label="量子化範囲",
                choices=list(QUANTIZATION_PROFILES),
                value="core",
                info="core: トランスフォーマ本体のみ（推奨）/ all-linear: 全Linear層",
                scale=2,
            )

        quant_int4_group = gr.Dropdown(
            label="INT4グループサイズ",
            choices=[str(g) for g in INT4_GROUP_SIZES],
            value=str(DEFAULT_INT4_GROUP_SIZE),
            visible=False,
            info="int4-weight-only 選択時のみ使用",
        )

        with gr.Row():
            quant_device = gr.Dropdown(
                label="変換デバイス",
                choices=["auto", "cpu", "cuda", "xpu"],
                value="auto",
                info="変換中の一時デバイス",
                scale=2,
            )
            quant_force = gr.Checkbox(
                label="既存の出力を上書き (--force)",
                value=False,
                scale=1,
            )

        quant_output_dir = gr.Textbox(
            label="保存先フォルダ（空欄=元ファイルと同じフォルダ・ファイル名は量子化方式を付与して自動生成）",
            value="",
            placeholder="(自動) 元ファイルと同じフォルダ",
        )

        quant_run_btn = gr.Button("⚖️ 量子化実行", variant="primary", size="lg")
        quant_status  = gr.Textbox(label="実行結果", interactive=False, lines=10)

        def _quant_rescan():
            ckpts = _quant_scan()
            return gr.Dropdown(choices=ckpts, value=ckpts[-1] if ckpts else None)

        def _quant_method_change(method):
            return gr.update(visible=(str(method) == "int4-weight-only"))

        quant_refresh_btn.click(_quant_rescan, outputs=[quant_input])
        quant_method.change(_quant_method_change, inputs=[quant_method], outputs=[quant_int4_group])

        quant_run_btn.click(
            _run_quantize_ui,
            inputs=[
                quant_input, quant_method, quant_profile, quant_int4_group,
                quant_device, quant_output_dir, quant_force,
            ],
            outputs=[quant_status],
        )
