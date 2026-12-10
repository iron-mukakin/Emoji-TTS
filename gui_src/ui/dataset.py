"""Dataset作成タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import threading
import time

import gradio as gr

from gui_src import dataset_tab
from gui_src.dataset_tab import (
    _DS_ARG_NAMES,
    _DS_CAPTION_SPEC_CHOICES,
    _DS_LOG_LOCK,
    _DS_VERSION_CHOICES,
    _build_dataset_command,
    _ds_manifest_path,
    _ds_version_info_text,
    _ds_version_ui_updates,
    _ds_wanted_columns,
    _memory_status_text,
    _read_dataset_log,
    _run_emoji_caption_inline,
    _start_dataset_job,
    _stop_dataset_job,
)
from gui_src.paths import BASE_DIR, CHECKPOINTS_DIR, DEFAULT_DATASET_DIR


def build_dataset_tab():
    with gr.Tab("🎙️ Dataset作成"):
        gr.Markdown(
            "## データセット作成\n"
            "長尺音声の**無音区間スライス**と**Whisperキャプション**を行い、"
            "学習用 manifest（CSV / JSONL）を生成します。\n\n"
            "**対象モデルバージョン（v1〜v5）を選択すると、出力manifestの列構成が各バージョン仕様に自動追従します。**"
            "v4/v4.1では話者ID列とcaption列を同時に出力でき、話者+captionの同時学習にそのまま使えます。\n"
            "v5/v5.1ではvoice_captions / style_captions列（各2〜4候補・日英）をLLMが音声特徴から生成し、"
            "text列へは根拠のあるインラインタグ（`[sigh]`、`<whisper>…</whisper>`）を挿入します。\n\n"
            "> 必要ライブラリ: `pip install librosa soundfile faster-whisper`"
        )

        ds_mode = gr.Radio(
            label="実行モード",
            choices=["スライスのみ", "キャプションのみ", "パイプライン（スライス→キャプション）"],
            value="パイプライン（スライス→キャプション）",
        )

        with gr.Accordion("✂️ スライス設定", open=True) as slice_accordion:
            gr.Markdown("*Silero VAD（ニューラルネット音声活動検出）で発話区間を検出してスライスします。連続発話・キャラクター音声に対応。*")
            with gr.Row():
                ds_input = gr.Textbox(
                    label="入力パス（ファイルまたはフォルダ）",
                    value=str(BASE_DIR / "input"),
                    placeholder="/path/to/audio_or_folder",
                    scale=3,
                )
                ds_recursive_slice = gr.Checkbox(label="サブフォルダも検索", value=False, scale=1)
            ds_slice_output = gr.Textbox(
                label="スライス済み音声の保存先フォルダ",
                value=str(DEFAULT_DATASET_DIR),
                placeholder=str(DEFAULT_DATASET_DIR),
            )
            with gr.Row():
                ds_min_sec      = gr.Number(label="最小セグメント長（秒）", value=2.0,
                                            info="これより短いセグメントは破棄")
                ds_max_sec      = gr.Number(label="最大セグメント長（秒）", value=30.0,
                                            info="超えた場合は最近傍の無音点で分割")
                ds_top_db       = gr.Slider(label="VAD 発話判定閾値（threshold）",
                                            minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                                            info="大きいほど厳しく検出（0.5推奨）")
            with gr.Row():
                ds_frame_length = gr.Number(label="無音最短継続時間（ms）", value=300, precision=0,
                                            info="この時間以上の無音でないと区切らない")
                ds_hop_length   = gr.Number(label="発話前後パディング（ms）", value=30, precision=0,
                                            info="発話区間の前後に追加する余白")
            with gr.Row():
                ds_target_sr_enabled = gr.Checkbox(label="リサンプルを有効化", value=False)
                ds_target_sr         = gr.Number(label="リサンプル先サンプリングレート（Hz）", value=44100, precision=0)

        with gr.Accordion("🗣️ キャプション設定", open=True) as caption_accordion:
            gr.Markdown("*faster-whisper で音声を文字起こしします。精度重視設定（large-v3 + beam=5）がデフォルトです。*")
            ds_caption_input = gr.Textbox(
                label="キャプション対象フォルダ（キャプションのみモード時に使用）",
                value=str(DEFAULT_DATASET_DIR),
                placeholder=str(DEFAULT_DATASET_DIR),
                info="パイプラインモード時はスライス出力先が自動的に使われます。",
            )
            with gr.Row():
                ds_whisper_model = gr.Dropdown(
                    label="Whisperモデル",
                    choices=["large-v3", "large-v2", "large", "medium", "small", "base", "tiny"],
                    value="medium",
                    info="精度: large-v3 > large-v2 > medium > small（VRAMも同順で多く必要）",
                )
                ds_language = gr.Dropdown(
                    label="言語",
                    choices=["ja", "en", "zh", "ko", "自動検出"],
                    value="ja",
                )
                ds_device = gr.Dropdown(
                    label="使用デバイス",
                    choices=["自動", "cuda", "cpu"],
                    value="自動",
                )
            with gr.Row():
                ds_memory_status = gr.Textbox(
                    label="メモリ状態（ガードレール監視）",
                    value=_memory_status_text(),
                    interactive=False,
                    scale=3,
                )
                ds_memory_refresh = gr.Button("🔄 再計測", scale=1)
            with gr.Row():
                ds_model_version = gr.Dropdown(
                    label="対象モデルバージョン（manifest列仕様）",
                    choices=_DS_VERSION_CHOICES,
                    value="v4",
                    info="出力manifestの列構成がバージョン仕様に合わせて自動設定されます（Prepare Manifestタブのモードと対応）",
                    scale=3,
                )
                ds_recursive_caption = gr.Checkbox(label="サブフォルダも検索", value=False, scale=1)
            ds_version_info = gr.Textbox(
                label="選択中の列仕様",
                value=_ds_version_info_text("v4"),
                interactive=False,
            )
            with gr.Row() as ds_speaker_row:
                ds_speaker_id = gr.Textbox(
                    label="話者ID（speaker列へ付与・v3/v4用）",
                    value="",
                    placeholder="例: SPEAKER_A",
                    scale=2,
                )
            with gr.Row() as ds_caption_row:
                ds_caption_spec = gr.Dropdown(
                    label="caption列の仕様（v3-VoiceDesign / v4で使用）",
                    choices=_DS_CAPTION_SPEC_CHOICES,
                    # 既定は音声分析生成（v4推奨）。transcript/fixed を選ぶとcaption列に
                    # 読み上げテキスト・固定テキストが入り、音声分析キャプションは実行されない。
                    value="acoustic",
                    info="acoustic=後段の絵文字キャプション工程（音声分析）で生成 / fixed=下の固定テキストを使用 / transcript=文字起こしテキストをそのまま使用",
                    scale=2,
                )
            ds_caption_text = gr.Textbox(
                label="固定captionテキスト（全ファイルへ同一のcaptionを付与）",
                value="",
                placeholder="例: 明るくやや高めの女性声。ゆっくりした語り口で、語間に間がある。",
                visible=False,
            )
            ds_model_cache_dir = gr.Textbox(
                label="Whisperモデルキャッシュフォルダ",
                value=str(CHECKPOINTS_DIR / "whisper"),
                info="モデルが存在しない場合は自動ダウンロードされます。空欄にするとHFデフォルト (~/.cache/huggingface/hub) に保存されます。",
            )

        with gr.Accordion("🎭 絵文字キャプション設定（オプション）", open=False) as ec_accordion:
            gr.Markdown(
                "Whisperキャプション完了後に音響特徴量とLLMを使って自動処理します。\n\n"
                "- **text列 （全モード）**: 絵文字キャプション（`EMOJI_ANNOTATIONS` ルール）\n"
                "- **caption列 （音声分析caption生成が有効な場合のみ）**: 音声分析キャプション（`VOICE_ANALYSIS_CAPTION_RULES`・音響パラメーターのみ・読み上げ内容含まず）\n"
                "  caption列の仕様で「音声分析で自動生成」を選ぶと自動的に有効化されます。他の仕様ではcaption列の既存値は維持されます。\n\n"
                "> 必要ライブラリ: `pip install librosa openai`  \n"
                "> Manifest出力設定が **CSV形式** の場合のみ動作します。"
            )
            with gr.Row():
                ec_enabled = gr.Checkbox(
                    label="🎭 絵文字キャプションを有効にする",
                    value=False,
                    scale=1,
                    info="チェックを入れるとWhisperキャプション完了後に続けて実行します。",
                )
                ec_api = gr.Dropdown(
                    label="APIプロバイダー",
                    choices=[
                        "LM Studio（ローカル）",
                        "Groq",
                        "OpenAI（ChatGPT）",
                        "Together AI",
                    ],
                    value="LM Studio（ローカル）",
                    scale=2,
                    interactive=False,
                    info="LM StudioはAPIキー不要。起動してモデルをロードしておいてください。",
                )

            ec_api_key = gr.Textbox(
                label="APIキー（Groq / OpenAI / Together AI）",
                value="",
                placeholder="sk-... または gsk_...",
                type="password",
                visible=False,
                info="LM Studio以外を選択した場合に必要です。",
            )

            def _ec_on_enabled(checked):
                return gr.update(interactive=checked)

            def _ec_on_api_change(api_label):
                need_key = api_label not in ("LM Studio（ローカル）",)
                return gr.update(visible=need_key)

            ec_enabled.change(_ec_on_enabled, inputs=[ec_enabled], outputs=[ec_api])
            ec_api.change(_ec_on_api_change, inputs=[ec_api], outputs=[ec_api_key])

        # v5用: 絵文字captionは使わないため、タグcaption（voice/style列）専用の設定枠を出す。
        # 表示・非表示は対象モデルバージョンの連動（_on_ds_version_spec_change）で切り替える。
        with gr.Accordion("🎼 タグキャプション設定（v5音声スタイルcaption）", open=False, visible=False) as tc_accordion:
            gr.Markdown(
                "対象モデルバージョン=v5 のときのみ使用します。Whisperキャプション完了後、"
                "文字起こしテキストと音響特徴量からLLMで\n"
                "- **voice_captions / style_captions列**: 声質・話し方のcaptionを各2〜4候補（日本語・英語を含む）で生成\n"
                "- **text列**: 音声特徴に裏付けがある場合だけインラインタグ（`[sigh]`、`<whisper>…</whisper>`）を挿入\n\n"
                "システムプロンプトは `gui_setting/system_prompt_tag.txt`（⚙️設定タブで差し替え可）。\n\n"
                "> 必要ライブラリ: `pip install librosa openai`  \n"
                "> Manifest出力設定が **CSV形式** の場合のみ動作します。"
            )
            with gr.Row():
                tc_enabled = gr.Checkbox(
                    label="🎼 v5音声スタイルcaptionを生成する",
                    value=False,
                    scale=1,
                    info="v5選択時に自動で有効になります。外すとcaption列は既存値のままです。",
                )
                tc_api = gr.Dropdown(
                    label="APIプロバイダー",
                    choices=[
                        "LM Studio（ローカル）",
                        "Groq",
                        "OpenAI（ChatGPT）",
                        "Together AI",
                    ],
                    value="LM Studio（ローカル）",
                    scale=2,
                    interactive=False,
                    info="LM StudioはAPIキー不要。起動してモデルをロードしておいてください。",
                )

            tc_api_key = gr.Textbox(
                label="APIキー（Groq / OpenAI / Together AI）",
                value="",
                placeholder="sk-... または gsk_...",
                type="password",
                visible=False,
                info="LM Studio以外を選択した場合に必要です。",
            )

            def _tc_on_enabled(checked):
                return gr.update(interactive=checked)

            def _tc_on_api_change(api_label):
                need_key = api_label not in ("LM Studio（ローカル）",)
                return gr.update(visible=need_key)

            tc_enabled.change(_tc_on_enabled, inputs=[tc_enabled], outputs=[tc_api])
            tc_api.change(_tc_on_api_change, inputs=[tc_api], outputs=[tc_api_key])

        with gr.Accordion("📄 Manifest出力設定", open=True):
            with gr.Row():
                ds_manifest_output_dir = gr.Textbox(
                    label="manifest保存先フォルダ",
                    value=str(DEFAULT_DATASET_DIR),
                    placeholder=str(DEFAULT_DATASET_DIR),
                    scale=3,
                )
                ds_manifest_filename = gr.Textbox(
                    label="ファイル名（拡張子なし）",
                    value="metadata",
                    scale=2,
                )
                ds_output_format = gr.Dropdown(
                    label="出力フォーマット",
                    choices=["CSV", "JSONL"],
                    value="CSV",
                    scale=1,
                )
            ds_overwrite = gr.Checkbox(
                label="既存manifestを上書き許可",
                value=False,
                info="ガードレール: オフのあいだ出力ファイルが既に存在する場合は実行を拒否します（意図しない上書き事故の防止）",
            )
            gr.Markdown(
                "📌 **出力列（対象モデルバージョンに追従）**\n"
                "- **v1/v2**: `file_name,text`\n"
                "- **v3**: `file_name,text,speaker`\n"
                "- **v3-VoiceDesign**: `file_name,text,caption`\n"
                "- **v4/v4.1**: `file_name,text,speaker,caption`（話者+captionの同時学習用）\n"
                "- **v5/v5.1**: `file_name,text,speaker,voice_captions,style_captions`（caption列は複数候補のJSON配列。Prepare Manifestタブのモード=`model_v5`で学習用マニフェストに）\n"
                "- **JSONL**: `{\"text\":\"...\",\"audio_path\":\"...\"}` + バージョンに応じた `speaker`/`caption` キー — `prepare_manifest.py` への入力前段として使用可能"
            )

        gr.Markdown("### 📋 実行コマンドプレビュー")
        ds_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

        with gr.Row():
            ds_start_btn = gr.Button("▶️ 実行", variant="primary", size="lg")
            ds_stop_btn  = gr.Button("⏹️ 停止", variant="stop")
        ds_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

        gr.Markdown("### 📋 実行ログ")
        with gr.Row():
            ds_log_interval = gr.Slider(
                label="自動更新間隔（秒）", minimum=2, maximum=30, value=3, step=1, scale=3,
            )
            ds_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)
        ds_log_text = gr.Textbox(
            label="ログ出力", interactive=False, lines=20, max_lines=20,
            elem_id="ds_log_text",
        )
        gr.HTML("""
    <script>
    (function() {
        function attachDsLogScroll() {
            var el = document.getElementById('ds_log_text');
            if (!el) { setTimeout(attachDsLogScroll, 500); return; }
            var ta = el.querySelector('textarea');
            if (!ta) { setTimeout(attachDsLogScroll, 500); return; }
            var lastVal = ta.value;
            setInterval(function() {
                if (ta.value !== lastVal) { lastVal = ta.value; ta.scrollTop = ta.scrollHeight; }
            }, 300);
        }
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', attachDsLogScroll);
        } else { attachDsLogScroll(); }
    })();
    </script>
    """)

        def _on_mode_change(mode):
            show_slice   = mode in ("スライスのみ", "パイプライン（スライス→キャプション）")
            show_caption = mode in ("キャプションのみ", "パイプライン（スライス→キャプション）")
            return (
                gr.update(visible=show_slice, open=show_slice),
                gr.update(visible=show_caption, open=show_caption),
            )

        ds_mode.change(
            _on_mode_change, inputs=[ds_mode],
            outputs=[slice_accordion, caption_accordion],
        )

        _ds_all_inputs = [
            ds_mode, ds_input, ds_slice_output,
            ds_min_sec, ds_max_sec, ds_top_db, ds_frame_length, ds_hop_length,
            ds_target_sr_enabled, ds_target_sr, ds_recursive_slice,
            ds_caption_input, ds_manifest_output_dir, ds_manifest_filename,
            ds_output_format, ds_whisper_model, ds_language,
            ds_model_version, ds_speaker_id, ds_caption_spec, ds_caption_text,
            ds_recursive_caption, ds_device, ds_model_cache_dir, ds_overwrite,
        ]

        # モデルバージョン・caption仕様の切り替えに合わせ、入力欄の表示と
        # 音声分析caption（acoustic）時の絵文字キャプション有効化を連動させる。
        # v5は絵文字caption不使用: 絵文字設定アコーディオンを隠し、タグcaption設定へ切り替える。
        def _on_ds_version_spec_change(model_ver, caption_spec):
            return _ds_version_ui_updates(model_ver, caption_spec) + (
                _ds_version_info_text(str(model_ver or "").strip()),
            )

        _ds_version_outputs = [
            ds_speaker_row, ds_caption_row, ds_caption_text,
            ec_accordion, ec_enabled,
            tc_accordion, tc_enabled,
            ds_version_info,
        ]
        ds_model_version.change(
            _on_ds_version_spec_change,
            inputs=[ds_model_version, ds_caption_spec],
            outputs=_ds_version_outputs,
        )
        ds_caption_spec.change(
            _on_ds_version_spec_change,
            inputs=[ds_model_version, ds_caption_spec],
            outputs=_ds_version_outputs,
        )

        ds_memory_refresh.click(lambda: _memory_status_text(), outputs=[ds_memory_status])
        ds_whisper_model.change(lambda: _memory_status_text(), outputs=[ds_memory_status])

        def _update_ds_cmd(*args):
            try:
                return " ".join(_build_dataset_command(*args))
            except Exception as e:
                return f"(プレビュー生成エラー: {e})"

        for comp in _ds_all_inputs:
            comp.change(_update_ds_cmd, inputs=_ds_all_inputs, outputs=[ds_cmd_preview])

        _ds_exec_inputs = (
            _ds_all_inputs
            + [ec_enabled, ec_api, ec_api_key]
            + [tc_enabled, tc_api, tc_api_key]
        )

        def _start_dataset_job_with_emoji(*args):
            base_args   = args[:-6]
            ec_enabled_ = bool(args[-6])
            ec_api_     = str(args[-5])
            ec_api_key_ = str(args[-4]).strip()
            tc_enabled_ = bool(args[-3])
            tc_api_     = str(args[-2])
            tc_api_key_ = str(args[-1]).strip()

            kw = dict(zip(_DS_ARG_NAMES, base_args))
            mv = str(kw.get("model_version") or "").strip()
            want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(mv)
            caption_spec_ = str(kw.get("caption_spec") or "").strip()
            if want_caption_pair:
                # v5: 絵文字captionは行わない。voice/style caption列はタグcaption工程で生成する
                # （text列には根拠のあるインラインタグのみ挿入）。未チェックならcaption列は既存値維持。
                need_voice_caption = False
                need_tag_caption = tc_enabled_
                llm_api, llm_api_key = tc_api_, tc_api_key_
                llm_enabled = need_tag_caption
            else:
                # caption仕様が音声分析なら絵文字キャプション工程が必須（ガードレールで自動有効化）
                need_voice_caption = want_caption and caption_spec_ == "acoustic"
                need_tag_caption = False
                llm_api, llm_api_key = ec_api_, ec_api_key_
                if need_voice_caption and not ec_enabled_:
                    ec_enabled_ = True
                llm_enabled = ec_enabled_

            status, cmd = _start_dataset_job(*base_args)
            if "⛔" in status:
                return status, cmd

            if llm_enabled:
                # 絵文字キャプション（text列）はv1〜v4で実行。v5はタグcaption工程のみ。
                # 音声分析キャプション（caption列）はcaption列を持ち
                # 仕様がacousticのバージョンでのみ実行（他の仕様ではcaption列の値を維持）
                output_fmt = str(kw["output_format"]).strip()
                if output_fmt != "CSV":
                    status += "\n⚠️ 音声分析caption生成はCSV形式のみ対応です。出力形式をCSVに変更してください。"
                else:
                    csv_path = str(_ds_manifest_path(kw))
                    mode_    = str(kw["mode"]).strip()
                    wav_dir_ = str(kw["caption_input"]).strip() if mode_ == "キャプションのみ" else str(kw["slice_output"]).strip()

                    def _wait_and_emoji(csv_path=csv_path, wav_dir_=wav_dir_,
                                        api_label=llm_api, api_key=llm_api_key,
                                        mv_=mv, voice_cap=need_voice_caption,
                                        tag_cap=need_tag_caption):
                        while True:
                            with _DS_LOG_LOCK:
                                proc = dataset_tab._DS_PROC
                            if proc is None or proc.poll() is not None:
                                break
                            time.sleep(1)
                        with _DS_LOG_LOCK:
                            rc = dataset_tab._DS_PROC.returncode if dataset_tab._DS_PROC else -1
                        if rc == 0:
                            _run_emoji_caption_inline(
                                csv_path, wav_dir_, api_label, api_key,
                                model_version_value=mv_, voice_caption=voice_cap,
                                tag_caption=tag_cap,
                            )

                    threading.Thread(target=_wait_and_emoji, daemon=True).start()
                    if need_tag_caption:
                        status += f"\n🎼 v5音声スタイルcaption生成（voice/style列・text列へインラインタグ挿入）: 完了後に自動実行します（API: {llm_api}）"
                    elif need_voice_caption:
                        status += f"\n🎭 絵文字キャプション（text列）＋音声分析キャプション（caption列）: 完了後に自動実行します（API: {llm_api}）"
                    else:
                        kept = "speaker/caption列" if (want_speaker and want_caption) else \
                               ("caption列" if want_caption else "speaker列")
                        status += f"\n🎭 絵文字キャプション（text列のみ）: 完了後に自動実行します（API: {llm_api}）\n   ※ {kept}はそのまま維持されます。"
            elif want_caption_pair:
                status += "\n⚠️ タグcaption生成が無効です。voice_captions/style_captions列は既存値（空）のまま出力されます。"

            return status, cmd

        ds_start_btn.click(
            _start_dataset_job_with_emoji, inputs=_ds_exec_inputs,
            outputs=[ds_status, ds_cmd_preview],
        )
        ds_stop_btn.click(_stop_dataset_job, outputs=[ds_status])

        def _ds_refresh():
            return _read_dataset_log()

        ds_log_refresh_btn.click(_ds_refresh, outputs=[ds_log_text])

        _ds_timer = gr.Timer(value=3, active=True)
        _ds_timer.tick(_ds_refresh, outputs=[ds_log_text])
        ds_log_interval.change(
            lambda v: float(v),
            inputs=[ds_log_interval], outputs=[_ds_timer],
        )
