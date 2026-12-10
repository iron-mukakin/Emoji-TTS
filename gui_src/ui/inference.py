"""推論タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from gui_src.generation import _run_generation
from gui_src.lora_tab import _validate_lora_compat_ui
from gui_src.paths import DEFAULT_HF_REPO, PREPARE_CODEC_REPO_CHOICES, SPEAKERS_DIR
from gui_src.runtime import (
    _clear_runtime_cache_ui,
    _default_model_device,
    _download_from_hf,
    _load_model,
    _on_codec_device_change,
    _on_model_device_change,
    _peek_meanflow_from_checkpoint,
    _peek_model_version_from_checkpoint,
    _precision_choices_for_device,
    _resolve_checkpoint_path_infer,
)
from gui_src.scanners import (
    _scan_checkpoints,
    _scan_lora_adapters,
    _scan_speaker_inversion_embeds,
    _scan_speakers,
)
from gui_src.speakers import _run_create_speaker
from gui_src.tag_helpers import SCOPED_TAGS, insert_tag_js
from irodori_tts.legacy_v4.gradio_emoji_palette import build_emoji_palette
from irodori_tts.legacy_v4.inference_runtime import (
    list_available_runtime_devices,
)


def build_inference_tab():
    initial_checkpoints      = _scan_checkpoints()
    default_checkpoint       = initial_checkpoints[-1] if initial_checkpoints else ""
    default_model_device     = _default_model_device()
    default_codec_device     = _default_model_device()
    device_choices           = list_available_runtime_devices()
    model_precision_choices  = _precision_choices_for_device(default_model_device)
    codec_precision_choices  = _precision_choices_for_device(default_codec_device)
    with gr.Tab("🔊 推論"):
        gr.Markdown("## モデル設定")

        with gr.Accordion("⬇️ HuggingFace からモデルをダウンロード", open=not bool(initial_checkpoints)):
            with gr.Row():
                hf_repo_id = gr.Textbox(
                    label="HuggingFace repo id", value=DEFAULT_HF_REPO,
                    placeholder="org/model-name", scale=4,
                )
                hf_dl_btn = gr.Button("ダウンロード", scale=1)
            hf_dl_status = gr.Textbox(label="ダウンロード状況", interactive=False, lines=2)

        with gr.Row():
            infer_checkpoint = gr.Dropdown(
                label="チェックポイント (.pt / .safetensors)",
                choices=initial_checkpoints,
                value=default_checkpoint or None,
                scale=4, allow_custom_value=False,
            )
            infer_refresh_btn = gr.Button("🔄 更新", scale=1)

        with gr.Row():
            infer_lora_adapter = gr.Dropdown(
                label="LoRAアダプタ（なし=ベースモデルのみ）",
                choices=["（なし）"] + _scan_lora_adapters(),
                value="（なし）",
                scale=4, allow_custom_value=False,
            )
            infer_lora_refresh_btn = gr.Button("🔄", scale=1)
        infer_lora_compat_status = gr.Textbox(
            label="LoRA互換性チェック",
            value="",
            interactive=False,
            lines=1,
            visible=False,
        )
        infer_lora_scale = gr.Slider(
            label="LoRAスケール（0.0=LoRA無効 / 1.0=通常 / >1.0=強調）",
            minimum=0.0, maximum=2.0, value=1.0, step=0.05, visible=False,
        )
        infer_lora_disabled_modules = gr.Textbox(
            label="LoRA無効モジュール（カンマ区切り、空=全て有効）",
            value="",
            placeholder="例: blocks.0.attention, blocks.1.attention",
            visible=False,
            info="指定したモジュールのLoRAをスケール0で無効化します。",
        )

        with gr.Row():
            model_device = gr.Dropdown(label="モデルデバイス", choices=device_choices, value=default_model_device, scale=1)
            model_precision = gr.Dropdown(label="モデル精度", choices=model_precision_choices, value=model_precision_choices[0], scale=1)
            codec_device = gr.Dropdown(label="コーデックデバイス", choices=device_choices, value=default_codec_device, scale=1)
            codec_precision = gr.Dropdown(label="コーデック精度", choices=codec_precision_choices, value=codec_precision_choices[0], scale=1)
            enable_watermark = gr.Checkbox(label="ウォーターマーク", value=False, scale=1)

        # codec_repo 選択（モデルロード後に自動更新）
        infer_codec_repo = gr.Dropdown(
            label="コーデックリポジトリ（モデル読み込み時に自動設定）",
            choices=PREPARE_CODEC_REPO_CHOICES,
            value="Aratako/Semantic-DACVAE-Japanese-32dim",
            info="v2(dim32) / v1(dim128) — モデル読み込み後に自動切替されます。",
            interactive=True,
        )

        with gr.Row():
            load_model_btn  = gr.Button("📥 モデル読み込み", variant="secondary")
            unload_model_btn= gr.Button("🗑️ メモリ解放",    variant="secondary")
        model_status = gr.Textbox(label="モデルステータス", interactive=False, lines=4)

        gr.Markdown("## 音声生成")

        with gr.Accordion("🎤 参照音声（省略するとno-referenceモードで生成）", open=False) as infer_ref_accordion:
            # スピーカーライブラリ選択時のref_latentパスを保持する隠しフィールド
            spk_ref_latent_path = gr.Textbox(visible=False, value="")
            # Speaker Inversion embedding選択時のref_embedパスを保持する隠しフィールド
            spk_ref_embed_path = gr.Textbox(visible=False, value="")

            with gr.Tabs():
                # ── タブ1: 直接アップロード ──────────────────────
                with gr.Tab("🎙️ 直接アップロード"):
                    # 複数参照音声: 表示順で連結・ドラッグで並び替え可（上流の移植）
                    infer_audio = gr.File(
                        label="参照音声アップロード（複数可・表示順で連結）",
                        type="filepath",
                        file_count="multiple",
                        file_types=["audio"],
                        allow_reordering=True,
                    )
                    # アップロード時はスピーカーライブラリの選択をクリア
                    infer_audio.change(
                        lambda v: ("", ""),
                        inputs=[infer_audio],
                        outputs=[spk_ref_latent_path, spk_ref_embed_path],
                    )

                # ── タブ2: スピーカーライブラリ ──────────────────
                with gr.Tab("🎭 スピーカーライブラリ"):
                    with gr.Row():
                        spk_select = gr.Dropdown(
                            label="キャラクター",
                            choices=_scan_speakers(),
                            value="（使用しない）",
                            scale=4,
                        )
                        spk_lib_refresh = gr.Button("🔄", scale=1)
                    spk_info = gr.Textbox(
                        label="登録情報", interactive=False, lines=2
                    )

                    def _on_spk_select(name):
                        if not name or name == "（使用しない）":
                            return "", "", ""
                        pt = SPEAKERS_DIR / name / "ref.pt"
                        profile_p = SPEAKERS_DIR / name / "profile.json"
                        pt_str = str(pt) if pt.exists() else ""
                        info = ""
                        if profile_p.exists():
                            try:
                                p = json.loads(profile_p.read_text(encoding="utf-8"))
                                info = (
                                    f"duration: {p.get('duration_sec', '?')}秒  "
                                    f"latent: {p.get('latent_shape', '?')}"
                                )
                            except Exception:
                                pass
                        return pt_str, info, ""

                    spk_select.change(
                        _on_spk_select,
                        inputs=[spk_select],
                        outputs=[spk_ref_latent_path, spk_info, spk_ref_embed_path],
                    )
                    spk_lib_refresh.click(
                        lambda: gr.Dropdown(choices=_scan_speakers()),
                        outputs=[spk_select],
                    )

                # ── タブ3: スピーカー登録 ─────────────────────────
                with gr.Tab("➕ スピーカー登録"):
                    gr.Markdown(
                        "参照WAVをDACVAEエンコードして `speakers/{名前}/` に\n"
                        "`ref.wav` / `ref.pt` / `profile.json` の3ファイルを生成します。\n\n"
                        "> **事前条件**: 上部の「📥 モデル読み込み」を完了してから実行してください。"
                    )
                    spk_reg_name = gr.Textbox(
                        label="キャラクター名",
                        placeholder="alice",
                    )
                    spk_reg_wav = gr.Audio(
                        label="参照WAV（5〜30秒推奨、雑音なし）",
                        type="filepath",
                    )
                    spk_reg_btn = gr.Button(
                        "💾 登録", variant="primary"
                    )
                    spk_reg_status = gr.Textbox(
                        label="結果", interactive=False, lines=4
                    )

                    spk_reg_btn.click(
                        _run_create_speaker,
                        inputs=[
                            spk_reg_name, spk_reg_wav,
                            infer_checkpoint,
                            model_device, model_precision,
                            codec_device, codec_precision,
                        ],
                        outputs=[spk_reg_status],
                    )
                    # 登録完了後にライブラリDropdownを自動更新
                    spk_reg_btn.click(
                        lambda: gr.Dropdown(choices=_scan_speakers()),
                        outputs=[spk_select],
                    )

                # ── タブ4: Speaker Inversion embedding ─────────────
                with gr.Tab("🧬 Speaker Inversion"):
                    gr.Markdown(
                        "`--speaker-inversion` 学習で生成された `*.speaker.safetensors` を\n"
                        "話者条件として直接使用します（参照音声のエンコード不要）。\n\n"
                        "> v4系・v5の学習済みモデルで利用できます（ファイル形式は世代共通）。選択時は他の参照音声指定と排他です。"
                    )
                    with gr.Row():
                        si_embed_select = gr.Dropdown(
                            label="embeddingファイル",
                            choices=["（使用しない）"] + _scan_speaker_inversion_embeds(),
                            value="（使用しない）",
                            scale=4, allow_custom_value=True,
                        )
                        si_embed_refresh = gr.Button("🔄", scale=1)

                    def _on_si_embed_select(path):
                        if not path or path == "（使用しない）":
                            return "", gr.update()
                        p = Path(str(path).strip())
                        if not p.is_file():
                            return "", gr.update()
                        # embedding選択時は他の参照指定をクリア
                        return str(p), None

                    si_embed_select.change(
                        _on_si_embed_select,
                        inputs=[si_embed_select],
                        outputs=[spk_ref_embed_path, infer_audio],
                    )
                    si_embed_refresh.click(
                        lambda: gr.Dropdown(
                            choices=["（使用しない）"] + _scan_speaker_inversion_embeds(),
                            value="（使用しない）",
                        ),
                        outputs=[si_embed_select],
                    )

        # ── 感情スタイルプリセット ──────────────────────────────
        with gr.Accordion("🎭 感情スタイル", open=False):
            gr.Markdown(
                "プリセットボタンを押すと、下の各パラメータが自動設定されます。"
                "その後スライダーを手動調整することも可能です。"
            )
            with gr.Row():
                preset_normal  = gr.Button("😐 ノーマル",   variant="secondary", scale=1)
                preset_strong  = gr.Button("😤 力強く",     variant="secondary", scale=1)
                preset_calm    = gr.Button("😌 おとなしく", variant="secondary", scale=1)
                preset_bright  = gr.Button("😊 明るく",     variant="secondary", scale=1)
                preset_whisper = gr.Button("🤫 ひそやかに", variant="secondary", scale=1)

            gr.Markdown("##### スタイル調整パラメータ")
            with gr.Row():
                style_cfg_text = gr.Slider(
                    label="テキスト表現力（低：棒読み ↔ 高：抑揚強調）",
                    minimum=0.0, maximum=10.0, value=3.0, step=0.1, scale=2,
                )
                style_cfg_speaker = gr.Slider(
                    label="感情の強さ（低：ニュートラル ↔ 高：スタイル強調）",
                    minimum=0.0, maximum=10.0, value=5.0, step=0.1, scale=2,
                )
            with gr.Row():
                style_kv_scale = gr.Slider(
                    label="話者密着度（1.0=標準、高いほど参照音声の特徴を強く反映）",
                    minimum=1.0, maximum=4.0, value=1.0, step=0.1, scale=2,
                )
                style_trunc = gr.Slider(
                    label="表現の振れ幅（低：安定・平坦 ↔ 高：ダイナミック・不安定）",
                    minimum=0.7, maximum=1.0, value=1.0, step=0.01, scale=2,
                )

        # ── サンプリング設定 ────────────────────────────────────
        with gr.Accordion("🎛️ サンプリング設定", open=True):
            with gr.Row():
                num_steps = gr.Slider(
                    label="ステップ数（0=自動: MeanFlow=4 / RF=40。多いほど品質向上・低速）",
                    minimum=0, maximum=120, value=0, step=1,
                )
                seed_raw = gr.Textbox(label="シード（空白=ランダム）", value="")

            # ── タイムスケジュール（上流の t_schedule_mode / sway_coeff 移植）──
            with gr.Row():
                t_schedule_mode = gr.Dropdown(
                    label="タイムスケジュール",
                    choices=["linear", "sway"],
                    value="linear",
                    info="sway=低t側（初期）にステップを密配置。発話の安定性が向上しやすい。RFモデルに適用（MeanFlowでは無視）",
                )
                sway_coeff = gr.Slider(
                    label="Sway係数（負ほど低t側へ集中）",
                    minimum=-1.0, maximum=1.5, value=-1.0, step=0.1,
                    interactive=False,
                )

            def _on_t_schedule_mode_change(mode: str):
                return gr.Slider(interactive=str(mode).strip().lower() == "sway")

            t_schedule_mode.change(
                _on_t_schedule_mode_change,
                inputs=[t_schedule_mode],
                outputs=[sway_coeff],
            )

        # ── CFG設定 ─────────────────────────────────────────────
        with gr.Accordion("⚙️ CFG設定", open=False):
            # MeanFlowckpt選択時に表示される説明（Phase A3: 焼き込みCFGのため無効化）。
            meanflow_note = gr.Markdown(
                "> ⚠️ 選択中のチェックポイントは **MeanFlow** 形式で、CFGは学習時に"
                "焼き込まれています。このパネルのCFG・感情スタイル調整・タイムスケジュール・"
                "truncation / rescale / 話者KV指定はランタイム引数としては**無効**です"
                "（エンジン側でも無視されます）。通常どおり生成できます。",
                visible=False,
            )
            gr.Markdown(
                "**CFG（Classifier-Free Guidance）** はモデルが条件（テキスト・話者）をどれだけ"
                "強く守るかを制御します。値が大きいほど条件に忠実になりますが、高すぎると"
                "不自然になる場合があります。"
            )
            with gr.Row():
                cfg_guidance_mode = gr.Dropdown(
                    label="ガイダンスモード",
                    choices=["independent", "joint", "alternating"],
                    value="independent",
                    info="independent=高品質・低速（推奨） / joint=バランス / alternating=高速",
                )
                cfg_scale_text = gr.Slider(
                    label="テキストCFG強度",
                    minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                    info="テキスト内容への忠実度。感情スタイルと連動します。",
                )
                cfg_scale_speaker = gr.Slider(
                    label="話者CFG強度",
                    minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                    info="参照音声の声質への忠実度。感情スタイルと連動します。",
                )
        # ── 詳細設定 ────────────────────────────────────────────
        with gr.Accordion("🔬 詳細設定（上級者向け）", open=False):
            gr.Markdown(
                "通常は変更不要です。動作確認・実験用途向けの項目です。"
            )
            cfg_scale_raw = gr.Textbox(
                label="CFGスケール一括上書き（テキスト・話者を同値に設定。空=無効）",
                value="",
            )
            with gr.Row():
                cfg_min_t = gr.Number(
                    label="CFG適用開始タイムステップ",
                    value=0.5,
                    info="拡散過程のどの時点からCFGを適用するか（0.0〜1.0）",
                )
                cfg_max_t = gr.Number(
                    label="CFG適用終了タイムステップ",
                    value=1.0,
                    info="拡散過程のどの時点までCFGを適用するか（0.0〜1.0）",
                )
                context_kv_cache = gr.Checkbox(
                    label="コンテキストKVキャッシュ（推論高速化）",
                    value=True,
                    info="テキスト・話者のKV射影を事前計算してステップ間で再利用します",
                )
            with gr.Row():
                rescale_k_raw = gr.Textbox(
                    label="スコア再スケールk（空=無効）",
                    value="",
                    info="Xu et al. 2025 の時間的スコアリスケール係数k",
                )
                rescale_sigma_raw = gr.Textbox(
                    label="スコア再スケールsigma（空=無効）",
                    value="",
                    info="rescale_k と合わせて設定します",
                )
            with gr.Row():
                speaker_kv_min_t_raw = gr.Textbox(
                    label="話者KVスケール適用閾値（デフォルト0.9）",
                    value="0.9",
                    info="この値以上のタイムステップでのみ話者KV強調を適用します",
                )
                speaker_kv_max_layers_raw = gr.Textbox(
                    label="話者KVスケール適用レイヤー数上限（空=全レイヤー）",
                    value="",
                    info="拡散ブロックの先頭N層にのみ話者KV強調を適用します",
                )

            # 感情スタイルパネルと詳細設定の内部変数をつなぐ隠しフィールド
            # truncation_factor と speaker_kv_scale はスタイルパネルから制御するため
            # 詳細設定には表示しない（テキストボックスは後処理用に内部保持）
            truncation_factor_raw = gr.Textbox(visible=False, value="")
            speaker_kv_scale_raw  = gr.Textbox(visible=False, value="")

        # ── 改行分割生成オプション ───────────────────────────────
        with gr.Accordion("📝 改行分割生成オプション", open=False):
            gr.Markdown(
                "プロンプトの改行ごとに生成を区切り、連続生成・連結するオプションです。\n"
                "- **デフォルト**: テキスト全体を1回で生成します（従来の動作）\n"
                "- **改行ごとに連続生成で終了**: 改行ごとに個別ファイルをギャラリーに出力します\n"
                "- **改行ごとに連続生成後に連結**: 改行ごとに生成後、無音区間を挟んで1ファイルに連結します\n\n"
                "> 改行分割モード選択時は「生成候補数」が自動的に1に固定されます。"
            )
            multiline_mode = gr.Dropdown(
                label="改行分割生成モード",
                choices=[
                    "デフォルト",
                    "改行ごとに連続生成で終了",
                    "改行ごとに連続生成後に連結",
                ],
                value="デフォルト",
                info="デフォルト=通常生成 / 連続生成=行ごとに個別出力 / 連結=無音区間を挟んで1ファイルに結合",
            )
            silence_sec = gr.Slider(
                label="無音区間（秒）",
                minimum=0.1, maximum=3.0, value=0.1, step=0.1,
                interactive=False,
                info="連結モード時に行間に挿入する無音の長さ（連結モード以外では無効）",
            )

            def _on_multiline_mode_change(mode: str):
                is_concat = mode == "改行ごとに連続生成後に連結"
                return gr.Slider(interactive=is_concat)

            multiline_mode.change(
                _on_multiline_mode_change,
                inputs=[multiline_mode],
                outputs=[silence_sec],
            )

        # ── 候補数設定 ──────────────────────────────────────────
        num_candidates = gr.Slider(
            label="生成候補数 (Num Candidates)",
            minimum=1, maximum=8, value=1, step=1,
            info="1回の生成で作成する候補音声の数。シード指定時は seed, seed+1, seed+2... が使われます。改行分割モード時は1固定。",
        )

        # ── テキスト入力（生成ボタン直上） ─────────────────────
        infer_text = gr.Textbox(
            label="テキスト（合成したい文章）", lines=4, elem_id="irodori-text-input"
        )
        # 絵文字スタイル制御（v4.1）: 入力欄のカーソル位置に絵文字注釈を
        # 挿入するパレット。上流 gradio_app.py のピンポイント移植。
        # v5チェックポイントでは絵文字機構は存在せず、v5パネルのインラインタグ補助が
        # 同等機能のため、ckpt選択に応じてパレットと説明表示を切り替える（Phase A3）。
        emoji_palette = build_emoji_palette(infer_text, open=False)
        v5_tag_palette_note = gr.Markdown(
            "🏷️ v5チェックポイントでは絵文字パレットの代わりに、下の "
            "「🗣️ v5キャプション / continuation / インラインタグ」パネルの "
            "インラインタグ挿入（`<whisper>…</whisper>` 形式のスコップタグ・`[…]` 形式の"
            "説明タグ）が同等の機能です。",
            visible=False,
        )
        with gr.Accordion("🎨 Caption (Voice Design)", open=False, visible=False) as caption_vd_accordion:
            caption_input_vd = gr.Textbox(
                label="Caption (Voice Design)",
                value="",
                lines=2,
                placeholder="e.g. calm, bright, energetic, whispering",
                info="キャプション条件を持つモデル（v4系/VoiceDesign）読み込み時のみ表示されます。v4系ではスタイル制御の任意指定（未入力=条件なし）。",
            )
            with gr.Row():
                cfg_scale_caption = gr.Slider(
                    label="Caption CFG Scale",
                    minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                )
                max_caption_len_raw = gr.Textbox(
                    label="Max Caption Len (optional)",
                    value="",
                )

        # ── v5専用項目（v5チェックポイント選択時のみ表示。フォーク拡張）──
        # 上流v5の voice/style 分割caption・continuation・60秒上限と、
        # インラインタグ補助。ckpt設定の版数で表示を切り替える。
        with gr.Accordion(
            "🗣️ v5キャプション / continuation / インラインタグ",
            open=True, visible=False,
        ) as v5_accordion:
            gr.Markdown(
                "**v5-Small** チェックポイント読み込み時に表示されます。テキスト欄では "
                "`<whisper>…</whisper>` 形式のスコップタグと `[…]` 形式の説明タグが "
                "入力補完・ボタンで挿入できます。continuation は続け元テキストと続け元音声の "
                "両方を指定してください（voice_caption は参照音声・スピーカー埋め込みと排他）。"
            )
            v5_voice_caption = gr.Textbox(
                label="話者キャプション (voice_caption)",
                lines=2, value="",
                placeholder="e.g. young female voice, bright and gentle",
                info="参照音声・スピーカー指定と同時に使うことはできません。",
            )
            v5_style_caption = gr.Textbox(
                label="スタイルキャプション (style_caption、任意)",
                lines=2, value="",
                placeholder="e.g. cheerful, speaking quickly, strong emphasis",
            )
            with gr.Row():
                v5_original_text = gr.Textbox(
                    label="continuation元テキスト（続け元音声で読まれた文章）",
                    lines=2, value="", scale=3,
                    info="ここに入力した文章の続きとして「テキスト」を読み上げます。",
                )
                v5_continuation_wav = gr.Audio(
                    label="continuation元音声",
                    type="filepath",
                    scale=2,
                )
            with gr.Row():
                v5_max_seconds_raw = gr.Textbox(
                    label="最大生成長（秒、空=モデル上限）",
                    value="", scale=2,
                    info="v5-Smallの上限は60秒です。",
                )
                v5_split_rare_tokens = gr.Checkbox(
                    label="稀な長トークンの分割読み上げ (split_rare_tokens)",
                    value=False, scale=1,
                    info="v4.1で調整された規則で、v5では未評価です。",
                )
            with gr.Row():
                v5_cfg_scale_voice = gr.Slider(
                    label="voice caption CFG強度",
                    minimum=0.0, maximum=10.0, value=3.0, step=0.1,
                )
                v5_cfg_scale_style = gr.Slider(
                    label="style caption CFG強度",
                    minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                )
                v5_cfg_scale_tag = gr.Slider(
                    label="インラインタグ CFG強度",
                    minimum=0.0, maximum=10.0, value=5.0, step=0.1,
                )
            # インラインタグ挿入ボタン（選択範囲をタグで囲む。JSは上流移植）
            gr.Markdown("##### インラインタグ挿入")
            with gr.Row(elem_classes=["tag-helper"]):
                _v5_tag_buttons: list[tuple[str, gr.Button]] = [
                    (name, gr.Button(f"<{name}>", size="sm")) for name in SCOPED_TAGS
                ]
                _v5_tag_bracket_btn = gr.Button("[", size="sm")

        def _wire_tag_button(btn: gr.Button, open_tag: str, close_tag: str) -> None:
            btn.click(
                None,
                inputs=[infer_text], outputs=[infer_text],
                js=insert_tag_js(open_tag, close_tag),
            )

        for _tag_name, _tag_btn in _v5_tag_buttons:
            _wire_tag_button(_tag_btn, f"<{_tag_name}>", f"</{_tag_name}>")
        _wire_tag_button(_v5_tag_bracket_btn, "[", "]")

        generate_btn = gr.Button("🎵 生成", variant="primary", size="lg")

        # ── 候補リスト（最大8候補）──────────────────────────
        _MAX_CANDIDATES = 8
        gr.Markdown("### 生成結果")
        gr.Markdown(
            "各候補の再生ボタンで試聴できます。"
            "ファイルは `gradio_outputs/` フォルダに保存されています。"
        )

        # 候補ごとに (ラベルTextbox + Audioプレイヤー) を最大8セット用意し
        # 生成数に応じて visible を切り替える
        _cand_labels = []
        _cand_audios = []
        for _ci in range(_MAX_CANDIDATES):
            with gr.Row(visible=False) as _row:
                pass
            _lbl = gr.Textbox(
                value="",
                label=f"候補 {_ci + 1}",
                interactive=False,
                visible=False,
                max_lines=1,
                show_label=True,
                scale=1,
            )
            _aud = gr.Audio(
                value=None,
                label=f"候補 {_ci + 1} の音声",
                type="filepath",
                interactive=False,
                visible=False,
                scale=3,
            )
            _cand_labels.append(_lbl)
            _cand_audios.append(_aud)

        out_log    = gr.Textbox(label="実行ログ", lines=6)
        out_timing = gr.Textbox(label="タイミング情報", lines=6)

        # _run_generation の戻り値 (gallery_items, detail, timing) を
        # 候補ラベル×8 + 候補Audio×8 + log + timing に展開するラッパー
        def _run_generation_ui(*args):
            gallery_items, detail_text, timing_text = _run_generation(*args)
            label_updates = []
            audio_updates = []
            for i in range(_MAX_CANDIDATES):
                if i < len(gallery_items):
                    path, caption = gallery_items[i]
                    label_updates.append(gr.update(value=caption, visible=True))
                    audio_updates.append(gr.update(value=path, visible=True))
                else:
                    label_updates.append(gr.update(value="", visible=False))
                    audio_updates.append(gr.update(value=None, visible=False))
            return label_updates + audio_updates + [detail_text, timing_text]

        # ── プリセット定義 ──────────────────────────────────────
        # (cfg_text, cfg_speaker, kv_scale, trunc)
        _PRESETS = {
            "normal":  (3.0, 5.0, 1.0, 1.0),
            "strong":  (5.0, 7.0, 1.8, 1.0),
            "calm":    (2.0, 3.0, 1.0, 0.80),
            "bright":  (4.5, 6.0, 1.5, 0.95),
            "whisper": (2.0, 2.0, 1.0, 0.75),
        }

        def _apply_preset(name):
            ct, cs, kv, tr = _PRESETS[name]
            # kv_scale: 1.0のときは空文字（無効）、それ以外は文字列で返す
            kv_str = "" if kv == 1.0 else str(kv)
            # trunc: 1.0のときは空文字（無効）、それ以外は文字列で返す
            tr_str = "" if tr == 1.0 else str(tr)
            return ct, cs, ct, cs, kv, tr, kv_str, tr_str

        # プリセットが更新するコンポーネントのリスト
        _preset_outputs = [
            style_cfg_text, style_cfg_speaker,
            cfg_scale_text, cfg_scale_speaker,
            style_kv_scale, style_trunc,
            speaker_kv_scale_raw, truncation_factor_raw,
        ]

        preset_normal.click(
            lambda: _apply_preset("normal"), outputs=_preset_outputs,
        )
        preset_strong.click(
            lambda: _apply_preset("strong"), outputs=_preset_outputs,
        )
        preset_calm.click(
            lambda: _apply_preset("calm"), outputs=_preset_outputs,
        )
        preset_bright.click(
            lambda: _apply_preset("bright"), outputs=_preset_outputs,
        )
        preset_whisper.click(
            lambda: _apply_preset("whisper"), outputs=_preset_outputs,
        )

        # スタイルスライダー変更 → CFGスライダーと内部テキストへ反映
        def _sync_style_to_cfg(ct, cs, kv, tr):
            kv_str = "" if kv <= 1.0 else str(round(kv, 2))
            tr_str = "" if tr >= 1.0 else str(round(tr, 2))
            return ct, cs, kv_str, tr_str

        style_cfg_text.change(
            lambda v, cs, kv, tr: _sync_style_to_cfg(v, cs, kv, tr),
            inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
            outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
        )
        style_cfg_speaker.change(
            lambda ct, v, kv, tr: _sync_style_to_cfg(ct, v, kv, tr),
            inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
            outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
        )
        style_kv_scale.change(
            lambda ct, cs, v, tr: _sync_style_to_cfg(ct, cs, v, tr),
            inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
            outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
        )
        style_trunc.change(
            lambda ct, cs, kv, v: _sync_style_to_cfg(ct, cs, kv, v),
            inputs=[style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc],
            outputs=[cfg_scale_text, cfg_scale_speaker, speaker_kv_scale_raw, truncation_factor_raw],
        )

        # CFGスライダー変更 → スタイルスライダーへ反映（逆同期）
        cfg_scale_text.change(
            lambda v: v, inputs=[cfg_scale_text], outputs=[style_cfg_text],
        )
        cfg_scale_speaker.change(
            lambda v: v, inputs=[cfg_scale_speaker], outputs=[style_cfg_speaker],
        )

        # ── ckpt種別ゲーティング（フォーク拡張: Phase A3）──────────────────────
        # MeanFlow ckptではCFG系・truncation/rescale/話者KV・タイムスケジュール制御は
        # 学習時に焼き込まれており、エンジン側でも無視される
        # （v5: request.resolve_guidance / legacy: _resolveのis_meanflow分岐）。
        # UI側でも同じ判定で先に無効化する（世代を問わず、判定はckptのconfig peek）。
        _MEANFLOW_GATED = [
            preset_normal, preset_strong, preset_calm, preset_bright, preset_whisper,
            style_cfg_text, style_cfg_speaker, style_kv_scale, style_trunc,
            t_schedule_mode, sway_coeff,
            cfg_guidance_mode, cfg_scale_text, cfg_scale_speaker,
            cfg_scale_raw, cfg_min_t, cfg_max_t,
            rescale_k_raw, rescale_sigma_raw,
            speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
            v5_cfg_scale_voice, v5_cfg_scale_style, v5_cfg_scale_tag,
        ]
        # ckpt選択時・モデル読み込み時の各ハンドラが返す表示・有効化の更新一覧
        # （_ckpt_gating_updates の戻り値と outputs の並びは必ず一致させる）。
        _GATING_OUTPUTS = (
            [v5_voice_caption, v5_tag_palette_note, emoji_palette, meanflow_note]
            + _MEANFLOW_GATED
        )

        def _peek_ckpt_kind(checkpoint) -> tuple[bool, bool]:
            """ckpt欄の値から (is_v5, is_meanflow) を軽量判定する。判定不能は (False, False)。"""
            raw = str(checkpoint).strip() if checkpoint else ""
            if not raw:
                return False, False
            try:
                path = _resolve_checkpoint_path_infer(raw)
            except Exception:
                return False, False
            is_v5 = _peek_model_version_from_checkpoint(path) == "v5"
            return is_v5, _peek_meanflow_from_checkpoint(path)

        def _ckpt_gating_updates(is_v5: bool, is_meanflow: bool) -> list:
            """_GATING_OUTPUTS に対応する gr.update の一覧を返す。"""
            enable = not is_meanflow
            updates = [
                # voice_caption は MeanFlow モデルでは engine 側が ValueError で拒否
                # （_plan_request）。先回りして隠す。
                gr.update(visible=is_v5 and not is_meanflow),  # v5_voice_caption
                gr.update(visible=is_v5),                      # v5_tag_palette_note
                gr.update(visible=not is_v5),                  # emoji_palette
                gr.update(visible=is_meanflow),                # meanflow_note
            ]
            for component in _MEANFLOW_GATED:
                if component is sway_coeff and not is_meanflow:
                    # sway は通常 t_schedule ドロップダウンの操作で只有効。再有効化時は
                    # その操作を待ち、ここで interactive=True にしない。
                    updates.append(gr.update())
                else:
                    updates.append(gr.update(interactive=enable))
            return updates

        hf_dl_btn.click(_download_from_hf, inputs=[hf_repo_id], outputs=[infer_checkpoint, hf_dl_status])
        infer_refresh_btn.click(
            lambda: gr.Dropdown(choices=_scan_checkpoints(), value=(_scan_checkpoints() or [None])[-1]),
            outputs=[infer_checkpoint],
        )
        infer_lora_refresh_btn.click(
            lambda: gr.Dropdown(choices=["（なし）"] + _scan_lora_adapters()),
            outputs=[infer_lora_adapter],
        )

        def _on_lora_adapter_change(v):
            is_active = str(v).strip() not in ("", "（なし）")
            compat_msg = _validate_lora_compat_ui(v) if is_active else ""
            return (
                gr.Slider(visible=is_active),
                gr.Textbox(visible=is_active),
                gr.Textbox(value=compat_msg, visible=is_active),
            )

        infer_lora_adapter.change(
            _on_lora_adapter_change,
            inputs=[infer_lora_adapter],
            outputs=[infer_lora_scale, infer_lora_disabled_modules, infer_lora_compat_status],
        )

        model_device.change(_on_model_device_change, inputs=[model_device], outputs=[model_precision])
        codec_device.change(_on_codec_device_change, inputs=[codec_device], outputs=[codec_precision])

        def _load_model_ui(checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark, lora_adapter, cur_lora_adapter, split_rare_tokens):
            """モデルロード後にステータス・codec_repo・LoRA互換チェック・ckpt種別に応じた
            表示・有効化（v5専用欄 / MeanFlowゲーティング / 絵文字パレット）を更新。"""
            status_text, auto_codec, caption_enabled, pure_voice_design, is_v5 = _load_model(
                checkpoint, model_device, model_precision,
                codec_device, codec_precision, enable_watermark, lora_adapter,
                split_rare_tokens,
            )
            _, is_meanflow = _peek_ckpt_kind(checkpoint)
            # LoRAアダプタが選択中なら再チェック
            compat_msg = _validate_lora_compat_ui(cur_lora_adapter) if (
                str(cur_lora_adapter).strip() not in ("", "（なし）")
            ) else ""
            return (
                status_text,
                gr.Dropdown(value=auto_codec),
                gr.Textbox(value=compat_msg),
                gr.update(visible=caption_enabled, open=caption_enabled),
                gr.update(visible=not pure_voice_design, open=False),
                gr.update(visible=is_v5, open=is_v5),
            ) + _ckpt_gating_updates(is_v5, is_meanflow)

        load_model_btn.click(
            _load_model_ui,
            inputs=[infer_checkpoint, model_device, model_precision,
                    codec_device, codec_precision, enable_watermark,
                    infer_lora_adapter, infer_lora_adapter,
                    v5_split_rare_tokens],
            outputs=[model_status, infer_codec_repo, infer_lora_compat_status, caption_vd_accordion, infer_ref_accordion, v5_accordion] + _GATING_OUTPUTS,
        )

        def _on_infer_checkpoint_version_change(checkpoint):
            """モデルをロードせず、ckpt設定から版数とMeanFlow形式を判定して、v5専用欄の
            表示・MeanFlowで焼き込みCFGになる制御の無効化・絵文字パレットの表示を
            切り替える（Phase A3。エンジンの無視挙動への先回り）。"""
            is_v5, is_meanflow = _peek_ckpt_kind(checkpoint)
            return [
                gr.update(visible=is_v5, open=is_v5)  # v5_accordion
            ] + _ckpt_gating_updates(is_v5, is_meanflow)

        infer_checkpoint.change(
            _on_infer_checkpoint_version_change,
            inputs=[infer_checkpoint],
            outputs=[v5_accordion] + _GATING_OUTPUTS,
        )
        unload_model_btn.click(_clear_runtime_cache_ui, outputs=[model_status, caption_vd_accordion, infer_ref_accordion])
        _ui_outputs = _cand_labels + _cand_audios + [out_log, out_timing]
        generate_btn.click(_run_generation_ui,
            inputs=[
                infer_checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark,
                infer_lora_adapter, infer_lora_scale, infer_lora_disabled_modules,
                infer_text, caption_input_vd, infer_audio, spk_ref_latent_path, spk_ref_embed_path,
                num_steps, seed_raw, t_schedule_mode, sway_coeff, cfg_guidance_mode,
                cfg_scale_text, cfg_scale_speaker, cfg_scale_caption, cfg_scale_raw, cfg_min_t, cfg_max_t,
                context_kv_cache, max_caption_len_raw, truncation_factor_raw, rescale_k_raw, rescale_sigma_raw,
                speaker_kv_scale_raw, speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
                num_candidates,
                multiline_mode,
                silence_sec,
                v5_voice_caption, v5_style_caption,
                v5_original_text, v5_continuation_wav,
                v5_max_seconds_raw, v5_split_rare_tokens,
                v5_cfg_scale_voice, v5_cfg_scale_style, v5_cfg_scale_tag,
            ],
            outputs=_ui_outputs,
        )
