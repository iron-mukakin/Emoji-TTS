"""Prepare Manifestタブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import gradio as gr

from gui_src.manifest_tab import (
    _manifest_cmd_preview,
    _read_csv_headers,
    _read_manifest_log,
    _run_manifest,
    _stop_process,
)
from gui_src.paths import (
    BASE_DIR,
    DEFAULT_DATASET_DIR,
    DEFAULT_PREPARE_CODEC_REPO,
    PREPARE_CODEC_REPO_CHOICES,
)
from gui_src.runtime import _default_model_device
from irodori_tts.legacy_v4.inference_runtime import (
    list_available_runtime_devices,
)


def build_manifest_tab():
    default_model_device     = _default_model_device()
    device_choices           = list_available_runtime_devices()
    with gr.Tab("📂 Prepare Manifest"):
        gr.Markdown(
            "## データセット前処理\n"
            "音声データセットをDACVAEラテントに変換し、学習用マニフェスト（JSONL）を生成します。\n\n"
            "> **ローカルCSV/JSONLを使う場合**：Dataset作成タブで生成した `metadata.csv` または `metadata.jsonl` を直接指定できます。"
        )

        pm_data_source = gr.Radio(
            label="データソース",
            choices=["ローカルCSV", "ローカルJSONL", "HuggingFaceデータセット"],
            value="ローカルCSV",
        )
        pm_prepare_mode = gr.Dropdown(
            label="モード",
            choices=["model_v5", "model_v4", "model_v3", "model_v2", "model_v1", "voice_design"],
            value="model_v4",
            info="model_v5=v5/v5.1用 dim32 + voice/style caption列, model_v4=v4/v4.1用 dim32 + caption列, "
                 "model_v3=dim32, model_v2=dim32, model_v1=dim128, voice_design=dim32 + caption列",
        )

        with gr.Group() as pm_local_group:
            pm_dataset = gr.Textbox(
                label="ファイルパス（CSV または JSONL）",
                value=str(DEFAULT_DATASET_DIR / "metadata.csv"),
                placeholder=str(DEFAULT_DATASET_DIR / "metadata.csv"),
                info="Dataset作成タブで生成したmetadata.csv / metadata.jsonlを指定",
            )

        with gr.Group() as pm_hf_group:
            with gr.Row():
                pm_hf_name = gr.Textbox(
                    label="HuggingFaceデータセット名",
                    placeholder="例: myorg/my_dataset",
                    visible=False,
                )
                pm_split = gr.Textbox(
                    label="スプリット名",
                    value="train",
                    visible=False,
                )

        with gr.Accordion("📋 列名設定", open=True):
            gr.Markdown(
                "**ローカルCSV / JSONL（audiofolder形式）の列名**\n"
                "- 音声列: `audio` 固定（CSV・JSONL の `file_name` 列を audiofolder が読み込み時に `audio` へ自動置換）\n"
                "- テキスト列・話者ID列: ファイルパス入力後にヘッダーを自動取得してドロップダウンに反映します。\n\n"
                "HuggingFace データセットの場合はそれぞれの列名を手動で入力してください。"
            )
            with gr.Row():
                pm_audio_col   = gr.Dropdown(label="音声列名", value="audio",
                                             choices=["audio"], allow_custom_value=True)
                pm_text_col    = gr.Dropdown(label="テキスト列名", value="text",
                                             choices=["text"], allow_custom_value=True)
                pm_speaker_col = gr.Dropdown(label="話者ID列名（省略可）", value="",
                                             choices=[""], allow_custom_value=True)
                # 初期値は空にする（v4/voice_design で未設定なら caption 列は渡さない）。
                # "caption" を初期値にすると、列名自動取得が走る前に実行すると
                # caption 列の無い metadata.csv で prepare_manifest.py が ValueError になる。
                pm_caption_col = gr.Dropdown(label="Caption列名（Voice Design/v4・省略可）", value="",
                                             choices=[""], allow_custom_value=True, visible=False)
            pm_col_status = gr.Textbox(label="列名取得状況", interactive=False, lines=1)

        with gr.Row():
            pm_output_manifest = gr.Textbox(
                label="出力マニフェストパス（.jsonl）",
                value=str(BASE_DIR / "my_manifest" / "train_manifest.jsonl"),
            )
            pm_latent_dir = gr.Textbox(
                label="ラテント保存フォルダ",
                value=str(BASE_DIR / "my_manifest" / "latents"),
            )
            pm_device = gr.Dropdown(
                label="使用デバイス", choices=device_choices, value=default_model_device,
            )

        pm_codec_repo = gr.Dropdown(
            label="DACVAE codec",
            choices=PREPARE_CODEC_REPO_CHOICES,
            value=DEFAULT_PREPARE_CODEC_REPO,
            allow_custom_value=True,
            info="v2(dim32) default / switch to v1(dim128) as needed.",
        )

        def _on_pm_source_change(mode):
            is_hf = mode == "HuggingFaceデータセット"
            return (
                gr.update(visible=not is_hf),
                gr.update(visible=is_hf),
                gr.update(visible=is_hf),
                gr.update(value="audio"),
            )
        pm_data_source.change(
            _on_pm_source_change, inputs=[pm_data_source],
            outputs=[pm_dataset, pm_hf_name, pm_split, pm_audio_col],
        )

        def _on_pm_prepare_mode_change(mode: str):
            mode_key = str(mode).strip().lower()
            is_voice = mode_key == "voice_design"
            is_v4 = mode_key == "model_v4"
            is_v5 = mode_key == "model_v5"
            codec_repo = (
                "facebook/dacvae-watermarked"
                if mode_key == "model_v1"
                else "Aratako/Semantic-DACVAE-Japanese-32dim"
            )
            if is_v5:
                status = (
                    "model_v5: speaker列は任意 / v5 caption列は標準列名 voice_captions,style_captions を自動使用 "
                    "（列が無い場合はcaption無し（条件無し）で学習します） / codec dim32 (v5/v5.1)"
                )
            elif is_v4:
                status = "model_v4: speaker/caption列は任意（メタデータにある列は自動補完） / codec dim32 (v4/v4.1推奨)"
            elif is_voice:
                status = "voice_design: caption列を使用 / codec dim32"
            elif mode_key == "model_v1":
                status = "model_v1: speaker_id列を使用 / codec dim128"
            elif mode_key == "model_v3":
                status = "model_v3: speaker_id列を使用 / codec dim32"
            else:
                status = "model_v2: speaker_id列を使用 / codec dim32"
            return (
                gr.update(
                    visible=(not is_voice), interactive=(not is_voice),
                    value="" if is_voice else None,
                ),
                # v5 に単一 caption 列は無いため欄自体を表示しない（値も空にする）。
                gr.update(
                    visible=(is_voice or is_v4),
                    value="" if is_v5 else None,
                ),
                gr.update(value=codec_repo),
                status,
            )

        pm_prepare_mode.change(
            _on_pm_prepare_mode_change,
            inputs=[pm_prepare_mode],
            outputs=[pm_speaker_col, pm_caption_col, pm_codec_repo, pm_col_status],
        )

        def _auto_fill_columns(file_path: str, mode: str, prepare_mode: str = ""):
            if mode == "HuggingFaceデータセット":
                return gr.update(), gr.update(), gr.update(), gr.update(), "HFデータセット: 列名を手動で入力してください。"
            headers = _read_csv_headers(file_path)
            if not headers:
                return gr.update(), gr.update(), gr.update(), gr.update(), "⚠️ 列名を取得できませんでした。ファイルパスを確認してください。"
            audio_choices = ["audio"] + [h for h in headers if h not in {"audio", "file_name"}]
            exclude = {"file_name", "audio", "speaker_id", "speaker"}
            text_choices = [h for h in headers if h not in {"file_name", "audio"}]
            text_guess = next((h for h in headers if h not in exclude), text_choices[0] if text_choices else "text")
            spk_choices = [""] + [h for h in headers if h not in {"file_name", "audio", text_guess}]
            cap_choices = [""] + [h for h in headers if h not in {"file_name", "audio", text_guess}]
            # このアプリの Dataset作成タブは speaker 列を出力するため、
            # speaker_id / speaker の両方に対応して既定値を選ぶ
            spk_default = next((h for h in ("speaker_id", "speaker") if h in headers), "")
            cap_default = "caption" if "caption" in headers else ""
            status = f"✅ 列名を取得しました: {headers}"
            # model_v5: caption列（標準列名）の有無を警告だけ出す。列は任意（無し=条件無し学習）で、
            # 実行は止めない（prepare_manifest 側でも同じ警告が出る）。
            if str(prepare_mode or "").strip().lower() == "model_v5" \
                    and not ({"voice_captions", "style_captions"} & set(headers)):
                status += ("\n⚠️ v5 caption列（voice_captions/style_captions）がメタデータにありません。"
                           "caption無し（条件無し）で学習する場合はこのまま実行して構いません。")
            return (
                gr.update(choices=audio_choices, value="audio"),
                gr.update(choices=text_choices, value=text_guess),
                gr.update(choices=spk_choices, value=spk_default),
                gr.update(choices=cap_choices, value=cap_default),
                status,
            )

        pm_dataset.change(
            _auto_fill_columns, inputs=[pm_dataset, pm_data_source, pm_prepare_mode],
            outputs=[pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col, pm_col_status],
        )
        pm_data_source.change(
            _auto_fill_columns, inputs=[pm_dataset, pm_data_source, pm_prepare_mode],
            outputs=[pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col, pm_col_status],
        )

        pm_cmd_preview = gr.Textbox(label="📋 実行コマンドプレビュー", interactive=False, lines=3)

        def _get_pm_inputs_values(mode, local_path, hf_name, split,
                                  prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                  output_manifest, latent_dir, device, codec_repo):
            src_mode = {"ローカルCSV": "local_csv",
                        "ローカルJSONL": "local_jsonl",
                        "HuggingFaceデータセット": "hf_dataset"}.get(mode, "local_csv")
            dataset = hf_name if mode == "HuggingFaceデータセット" else local_path
            return (
                src_mode, dataset, split, prepare_mode,
                audio_col, text_col, speaker_col, caption_col,
                output_manifest, latent_dir, device, codec_repo,
            )

        _pm_all_inputs = [pm_data_source, pm_dataset, pm_hf_name, pm_split,
                          pm_prepare_mode, pm_audio_col, pm_text_col, pm_speaker_col, pm_caption_col,
                          pm_output_manifest, pm_latent_dir, pm_device, pm_codec_repo]

        def _update_pm_cmd(mode, local_path, hf_name, split,
                           prepare_mode, audio_col, text_col, speaker_col, caption_col,
                           output_manifest, latent_dir, device, codec_repo):
            args = _get_pm_inputs_values(mode, local_path, hf_name, split,
                                         prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                         output_manifest, latent_dir, device, codec_repo)
            return _manifest_cmd_preview(*args)

        for comp in _pm_all_inputs:
            comp.change(_update_pm_cmd, inputs=_pm_all_inputs, outputs=[pm_cmd_preview])

        with gr.Row():
            pm_run_btn  = gr.Button("▶️ 実行", variant="primary")
            pm_stop_btn = gr.Button("⏹️ 停止", variant="stop")
            pm_log_btn  = gr.Button("🔄 ログ更新")

        pm_status = gr.Textbox(label="実行状況", interactive=False, lines=2)
        pm_log    = gr.Textbox(label="ログ出力", interactive=False, lines=20, max_lines=20)

        def _run_manifest_ui(mode, local_path, hf_name, split,
                             prepare_mode, audio_col, text_col, speaker_col, caption_col,
                             output_manifest, latent_dir, device, codec_repo):
            args = _get_pm_inputs_values(mode, local_path, hf_name, split,
                                         prepare_mode, audio_col, text_col, speaker_col, caption_col,
                                         output_manifest, latent_dir, device, codec_repo)
            return _run_manifest(*args)

        pm_run_btn.click(_run_manifest_ui, inputs=_pm_all_inputs,
                         outputs=[pm_status, pm_cmd_preview])
        pm_stop_btn.click(_stop_process, outputs=[pm_status])
        pm_log_btn.click(_read_manifest_log, outputs=[pm_log])
