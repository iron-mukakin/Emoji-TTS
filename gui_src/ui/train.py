"""学習タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False
    pd = None  # type: ignore

import gradio as gr

from gui_src.paths import BASE_DIR, DEFAULT_CONFIG
from gui_src.runtime import _default_base_checkpoint
from gui_src.scanners import _scan_configs, _scan_manifests
from gui_src.train_tab import (
    _build_train_command,
    _config_from_ui,
    _load_yaml_config,
    _parse_train_log_metrics,
    _read_train_log,
    _save_yaml_config,
    _start_train,
    _stop_train,
    _train_generation_mismatch,
    _v5_option_defaults,
)


def build_train_tab():
    initial_configs          = _scan_configs()
    default_config           = next((c for c in initial_configs if DEFAULT_CONFIG in c), initial_configs[-1] if initial_configs else "")
    initial_manifests        = _scan_manifests()
    default_cfg = _load_yaml_config(default_config).get("train", {}) if default_config else {}
    v5_defaults = _v5_option_defaults()
    def _v(key, fallback=None):
        return default_cfg.get(key, fallback)
    with gr.Tab("🏋️ 学習"):
        gr.Markdown("## 学習設定")

        with gr.Accordion("💾 プリセット管理（configs/ フォルダ）", open=True):
            with gr.Row():
                preset_dropdown = gr.Dropdown(
                    label="プリセット選択", choices=initial_configs,
                    value=default_config or None, scale=3,
                )
                # 学習対象のモデル世代の明示選択 (v2.61)。auto の場合は従来通り自動判定のみ。
                train_model_version = gr.Dropdown(
                    label="モデル世代（学習対象）",
                    choices=[
                        ("v5: v5 Small系（voice/style caption・推奨）", "v5"),
                        ("v1〜v4: レガシー世代（旧学習パイプライン）", "legacy"),
                        ("auto: 設定YAML・ベースモデルから自動判定", "auto"),
                    ],
                    value="v5", scale=3,
                    info="プリセット・ベースモデルと世代が不一致の場合は学習開始時にエラーになります。",
                )
                preset_refresh_btn = gr.Button("🔄 更新", scale=1)
            with gr.Row():
                preset_name_input = gr.Textbox(
                    label="保存ファイル名（例: my_config.yaml）",
                    value="my_config.yaml", scale=3,
                )
                preset_save_btn = gr.Button("💾 保存", scale=1)
            preset_status = gr.Textbox(label="プリセット操作結果", interactive=False, lines=1)

        with gr.Row():
            train_manifest = gr.Dropdown(
                label="マニフェストファイル (.jsonl)",
                choices=initial_manifests,
                value=initial_manifests[-1] if initial_manifests else None,
                allow_custom_value=True, scale=3,
            )
            train_manifest_refresh = gr.Button("🔄", scale=1)
        train_output_dir = gr.Textbox(
            label="学習出力フォルダ（チェックポイント保存先）",
            value=str(BASE_DIR / "outputs_train" / "irodori_tts"),
        )

        with gr.Row():
            num_gpus = gr.Slider(label="GPU数（1=単体, 複数=DDP）", minimum=1, maximum=8, value=1, step=1)
            save_mode = gr.Dropdown(
                label="保存ファイル形式",
                choices=["EMAのみ", "Fullのみ", "EMA + Full両方"],
                value="EMAのみ",
                info="EMA=推論用軽量版、Full=追加学習用（optimizer状態含む）",
            )
            train_attention_backend = gr.Dropdown(
                label="Attention Backend",
                choices=["sdpa", "flash2", "sage", "eager"],
                value="sdpa",
                info="sdpa=推奨 / flash2=FlashAttention2要インストール / sage=SageAttention要インストール",
                # レガシー専用の欄 (v2.80)。v5 は attention backend をモデル構成で決めるため、
                # 世代選択が v5 のときは非表示（既定の世代は v5 なので初期状態も非表示）。
                visible=False,
            )

        with gr.Accordion("🔁 ベースモデル・追加学習設定", open=True):
            _default_safetensors = _default_base_checkpoint()
            gr.Markdown(
                "**--resume オプション設定**\n\n"
                "- **オフ（スクラッチ学習）**: モデルを最初からランダム初期化して学習します。\n"
                "- **オン・パス未入力**: `checkpoints/` 配下の最新世代モデル"
                "（v5-Small → v4.1-Small → v4-Small の順で探索）が存在すれば"
                "自動でロードして追加学習します（デフォルト動作）。\n"
                "- **オン・パス入力**: 指定したファイルをベースに追加学習します。"
                "`.safetensors` を指定するとstep=0から学習開始、`.pt` チェックポイントを指定すると"
                "step/optimizer状態を引き継いで再開します。"
            )
            with gr.Row():
                resume_enabled = gr.Checkbox(
                    label="--resume を有効にする（追加学習 / チェックポイント再開）",
                    value=True,
                    scale=1,
                )
            resume_checkpoint = gr.Textbox(
                label="ベースモデルパス（空欄 = デフォルト自動参照）",
                value="",
                placeholder=_default_safetensors,
                info=f"空欄の場合、resume有効時は {_default_safetensors} を自動参照します。",
            )

        with gr.Accordion("⚙️ バッチ・精度設定", open=True):
            gr.Markdown("*バッチサイズと勾配蓄積ステップの積が実効バッチサイズになります。*")
            with gr.Row():
                t_batch_size  = gr.Slider(label="バッチサイズ（GPUメモリに合わせて調整）", minimum=1, maximum=32, value=_v("batch_size", 2), step=1)
                t_grad_accum  = gr.Slider(label="勾配蓄積ステップ数（実効バッチを増やす）", minimum=1, maximum=32, value=_v("gradient_accumulation_steps", 2), step=1)
                t_num_workers = gr.Slider(label="DataLoaderワーカー数", minimum=0, maximum=16, value=_v("num_workers", 4), step=1)
            with gr.Row():
                t_persistent_workers = gr.Checkbox(label="ワーカーの永続化（起動高速化）", value=_v("dataloader_persistent_workers", True))
                t_prefetch_factor    = gr.Slider(label="プリフェッチ係数", minimum=1, maximum=8, value=_v("dataloader_prefetch_factor", 2), step=1)
                t_allow_tf32         = gr.Checkbox(label="TF32を許可（Ampere以降GPU向け高速化）", value=_v("allow_tf32", True))
                t_compile_model      = gr.Checkbox(label="torch.compileを使用（初回遅延あり）", value=_v("compile_model", False))
                t_precision          = gr.Dropdown(label="学習精度", choices=["bf16", "fp32", "fp16"], value=_v("precision", "bf16"))
            with gr.Row():
                t_grad_checkpoint = gr.Checkbox(
                    label="勾配チェックポイントを有効化（VRAM削減・再計算で約20%低速）",
                    value=_v("gradient_checkpointing", False),
                )
                t_grad_ckpt_store_every = gr.Number(
                    label="勾配チェックポイント: 活性化保持の間隔N（0=全ブロック再計算）",
                    value=_v("gradient_checkpointing_store_every", 0), precision=0,
                    info="1/Nブロックごとに活性化を保持し再計算を削減するVRAM最適化（全バージョン適用可）。0=従来動作。勾配チェックポイント有効時のみ機能します。",
                )

        with gr.Accordion("🔧 オプティマイザ設定", open=True):
            gr.Markdown("*Muon: 行列重み向けの高性能オプティマイザ。AdamW: 汎用的で安定。*")
            with gr.Row():
                # 選択肢は世代に連動 (v2.80): lion/ademamix/sgd はレガシー専用で、v5 の
                # CLI・TrainConfig は adamw/muon のみ。初期世代は v5 なので v5 側で開始する。
                t_optimizer    = gr.Dropdown(label="オプティマイザ", choices=["muon", "adamw"], value=_v("optimizer", "muon"),
                                             info="v5: muon/adamw のみ。レガシー世代では lion/ademamix/sgd も選択できます。")
                t_learning_rate= gr.Number(label="学習率", value=_v("learning_rate", 3e-4))
                t_weight_decay = gr.Number(label="重み減衰（L2正則化）", value=_v("weight_decay", 0.01))
            with gr.Row():
                t_muon_momentum= gr.Number(label="Muonモメンタム（Muon使用時のみ有効）", value=_v("muon_momentum", 0.95))
                t_adam_beta1   = gr.Number(label="Adam β1（AdamW使用時）", value=_v("adam_beta1", 0.9))
                t_adam_beta2   = gr.Number(label="Adam β2（AdamW使用時）", value=_v("adam_beta2", 0.999))
                t_adam_eps     = gr.Number(label="Adam ε（AdamW使用時）", value=_v("adam_eps", 1e-8))

        with gr.Accordion("📈 学習率スケジューラ", open=True):
            gr.Markdown("*wsd: warmup→stable→decay の3段階スケジュール。cosine: コサインアニーリング。*")
            with gr.Row():
                t_lr_scheduler  = gr.Dropdown(label="スケジューラ種別", choices=["wsd", "cosine", "none"], value=_v("lr_scheduler", "wsd"))
                t_warmup_steps  = gr.Number(label="ウォームアップステップ数", value=_v("warmup_steps", 300), precision=0)
                t_stable_steps  = gr.Number(label="安定期ステップ数（wsdのみ）", value=_v("stable_steps", 2100), precision=0)
                t_min_lr_scale  = gr.Number(label="最小学習率スケール比率（0〜1）", value=_v("min_lr_scale", 0.01))

        with gr.Accordion("🔢 学習ステップ・テキスト設定", open=True):
            with gr.Row():
                t_max_steps             = gr.Number(label="最大学習ステップ数", value=_v("max_steps", 3000), precision=0)
                t_max_text_len          = gr.Number(label="テキスト最大トークン長", value=_v("max_text_len", 256), precision=0)
                # 下の3つはレガシー専用欄 (v2.80)。v5 の TrainConfig には存在せず、ラテント長は
                # データと v5 専用設定で決まる。世代選択が v5 のときは非表示。
                t_max_latent_steps      = gr.Number(label="ラテント最大フレーム数", value=_v("max_latent_steps", 750), precision=0, visible=False)
                t_fixed_target_latent_steps = gr.Number(label="固定ターゲットラテント長", value=_v("fixed_target_latent_steps", 750), precision=0, visible=False)
                t_fixed_target_full_mask= gr.Checkbox(label="固定ターゲット全マスク", value=_v("fixed_target_full_mask", True), visible=False)

        with gr.Accordion("🎲 Conditioningドロップアウト・タイムステップ", open=False):
            gr.Markdown("*ドロップアウト率を高めると過学習防止。小データセットでは0.1〜0.2推奨。*")
            with gr.Row():
                t_text_dropout      = gr.Slider(label="テキスト条件ドロップアウト率（0=無効）", minimum=0.0, maximum=0.5, value=_v("text_condition_dropout", 0.15), step=0.01)
                t_speaker_dropout   = gr.Slider(label="話者条件ドロップアウト率（0=無効）", minimum=0.0, maximum=0.5, value=_v("speaker_condition_dropout", 0.15), step=0.01)
                t_timestep_stratified= gr.Checkbox(label="タイムステップ層化サンプリング（安定化に有効）", value=_v("timestep_stratified", True))

        with gr.Accordion("💾 グラフ更新・チェックポイント保存設定", open=False):
            with gr.Row():
                t_log_every  = gr.Number(label="グラフ描画間隔（ステップ数）", value=_v("log_every", 10), precision=0,
                                         info="この間隔でloss/lrをログ出力→グラフに反映。ファイル保存とは無関係。")
                t_save_every = gr.Number(label="チェックポイント保存間隔（ステップ数）", value=_v("save_every", 100), precision=0)

        # ローカルメトリクスログ設定は世代ごとに別のセットを表示する (v2.62。表示連動は
        # 下記 _toggle_generation_log_ui で統合管理、v2.80 で他欄にも拡張)。
        # デフォルト選択が v5 なので、レガシー側は初期状態で非表示。
        # （表示切替でも _train_exec_inputs の入力順序・値は変わらない。）
        with gr.Accordion("📊 ローカルメトリクスログ設定（レガシー v1〜v4）", open=False,
                          visible=False) as t_legacy_metrics_acc:
            gr.Markdown("*有効化するとlogsフォルダに`metrics_log.jsonl`を書き出し、GUI上のグラフにリアルタイム反映します（クラウド不要）。*")
            with gr.Row():
                t_wandb_enabled  = gr.Checkbox(label="ローカルメトリクスログを有効化", value=_v("wandb_enabled", False))
            t_wandb_project  = gr.Textbox(value=_v("wandb_project", "") or "", visible=False)
            t_wandb_run_name = gr.Textbox(value=_v("wandb_run_name", "") or "", visible=False)

        with gr.Accordion("📊 ローカルメトリクスログ・検証ログ設定（v5）", open=False,
                          visible=True) as t_v5_metrics_acc:
            gr.Markdown(
                "*v5 Small の学習用ログ設定。メトリクスログは学習stepごとのloss/lrなどを"
                "`logs/metrics_log.jsonl`へ書き出し、GUI上のグラフにリアルタイム反映します"
                "（クラウド不要）。診断ログはVRAM使用量・step時間・パラメータ数を学習ログへ記録します。*"
            )
            with gr.Row():
                t_metrics_log = gr.Checkbox(
                    label="ローカルメトリクスログ（logs/metrics_log.jsonl・グラフ表示に使用）",
                    value=True,
                )
                t_resource_logging = gr.Checkbox(
                    label="検証ログ（診断ログ: VRAM・実行時間・パラメータ数）",
                    value=True,
                    info="学習ログにVRAM使用量・step時間を記録します。グラフには影響しません。",
                )

        with gr.Accordion("✅ バリデーション設定", open=False):
            gr.Markdown("*valid_ratioを0より大きくするとバリデーションlossを監視できます。early_stoppingには必須。*")
            with gr.Row():
                t_valid_ratio= gr.Slider(label="バリデーション分割比率（0=無効）", minimum=0.0, maximum=0.5, value=_v("valid_ratio", 0.0), step=0.01)
                t_valid_every= gr.Number(label="バリデーション実行間隔（ステップ数）", value=_v("valid_every", 100), precision=0)

        with gr.Accordion("🔀 オプション機能", open=False):
            gr.Markdown(
                "*Early Stopping・EMA は両世代で有効です（v5 への移植は v2.80）。"
                "Early Stoppingはvalid_ratio > 0 とバリデーション間隔の設定が必須。"
                "EMAは推論品質向上に有効で、v5 では各チェックポイントに `*_ema.pt`（推論用）が追加されます。*"
            )
            with gr.Row():
                t_early_stopping = gr.Checkbox(label="Early Stopping を有効化（valid lossが改善しなくなったら自動停止）", value=False)
                t_es_patience    = gr.Number(label="Early Stopping: 悪化を許容する回数", value=3, precision=0)
                t_es_min_delta   = gr.Number(label="Early Stopping: カウント最小悪化量", value=0.01)
            with gr.Row():
                t_use_ema  = gr.Checkbox(label="EMA（指数移動平均）を有効化（推論品質向上）", value=False)
                t_ema_decay= gr.Number(label="EMA減衰率（0に近いほど追従速度が速い）", value=0.9999)
            t_seed = gr.Number(label="乱数シード（再現性のために固定推奨）", value=_v("seed", 0), precision=0)

        with gr.Accordion("🎙️ v5専用オプション（voice/style caption・データセット）", open=False,
                          visible=True) as t_v5_options_acc:
            gr.Markdown(
                "*v5 Small の学習のみに適用されます（レガシー学習では無視）。"
                "数値を空欄にするとプリセット（YAML）の値を使用します。*"
            )
            with gr.Row():
                t_max_voice_len = gr.Number(
                    label="max_voice_len（voice caption token長）",
                    value=_v("max_voice_len", v5_defaults.get("max_voice_len")), precision=0,
                )
                t_max_style_len = gr.Number(
                    label="max_style_len（style caption token長）",
                    value=_v("max_style_len", v5_defaults.get("max_style_len")), precision=0,
                )
            with gr.Row():
                t_voice_prob_ref = gr.Number(
                    label="voice_probability_with_reference（参照音声付きサンプルの比率）",
                    value=_v("voice_probability_with_reference",
                            v5_defaults.get("voice_probability_with_reference")),
                )
                t_voice_dropout = gr.Number(
                    label="voice_condition_dropout",
                    value=_v("voice_condition_dropout",
                            v5_defaults.get("voice_condition_dropout")),
                )
            with gr.Row():
                t_style_dropout = gr.Number(
                    label="style_condition_dropout（tagなしcaption）",
                    value=_v("style_condition_dropout",
                            v5_defaults.get("style_condition_dropout")),
                )
                t_style_dropout_tagged = gr.Number(
                    label="style_condition_dropout_tagged（tag付きcaption）",
                    value=_v("style_condition_dropout_tagged",
                            v5_defaults.get("style_condition_dropout_tagged")),
                    info="空欄=style_condition_dropoutと同じ値",
                )
            with gr.Row():
                t_length_bucket = gr.Checkbox(
                    label="長さバケット並べ替え（length_bucket_enabled・学習効率向上）",
                    value=bool(_v("length_bucket_enabled",
                                 v5_defaults.get("length_bucket_enabled", False))),
                )
                t_length_bucket_window = gr.Number(
                    label="length_bucket_window_batches（バケット窓のバッチ数）",
                    value=_v("length_bucket_window_batches",
                            v5_defaults.get("length_bucket_window_batches")), precision=0,
                )
                t_cuda_prefetch = gr.Checkbox(
                    label="dataloader_cuda_prefetch（潜在特徴のGPU転送前倒し）",
                    value=bool(_v("dataloader_cuda_prefetch",
                                 v5_defaults.get("dataloader_cuda_prefetch", False))),
                )

        gr.Markdown("### 📋 実行コマンドプレビュー")
        train_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

        with gr.Row():
            train_start_btn = gr.Button("▶️ 学習開始", variant="primary", size="lg")
            train_stop_btn  = gr.Button("⏹️ 学習停止", variant="stop")
        train_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

        gr.Markdown("### 📈 学習ログ・グラフ")
        with gr.Row():
            auto_refresh_interval = gr.Slider(
                label="自動更新間隔（秒）",
                minimum=2, maximum=60, value=5, step=1,
                info="学習中にログ・グラフを自動更新する間隔です。",
                scale=3,
            )
            train_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)

        train_log_text = gr.Textbox(label="学習ログ（末尾200行）", interactive=False, lines=15, max_lines=15, elem_id="train_log_text")

        gr.HTML("""
    <script>
    (function() {
        function attachScrollWatcher() {
            var el = document.getElementById('train_log_text');
            if (!el) { setTimeout(attachScrollWatcher, 500); return; }
            var ta = el.querySelector('textarea');
            if (!ta) { setTimeout(attachScrollWatcher, 500); return; }
            var lastVal = ta.value;
            setInterval(function() {
                if (ta.value !== lastVal) {
                    lastVal = ta.value;
                    ta.scrollTop = ta.scrollHeight;
                }
            }, 300);
        }
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', attachScrollWatcher);
        } else {
            attachScrollWatcher();
        }
    })();
    </script>
    """)

        if _PANDAS_AVAILABLE:
            gr.Markdown("*ログ・グラフは自動更新されます（手動更新ボタンでも即時反映可）。*")
            _empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
            _empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
            with gr.Row():
                loss_plot = gr.LinePlot(
                    value=_empty_train,
                    label="Train Loss",
                    x="step", y="loss",
                    height=300,
                )
                rf_loss_plot = gr.LinePlot(
                    value=_empty_train,
                    label="Train RF Loss",
                    x="step", y="rf_loss",
                    height=300,
                )
            with gr.Row():
                valid_loss_plot = gr.LinePlot(
                    value=_empty_valid,
                    label="Valid Loss",
                    x="step", y="loss",
                    height=300,
                )
                lr_plot = gr.LinePlot(
                    value=_empty_train,
                    label="学習率曲線",
                    x="step", y="lr",
                    height=300,
                )

            def _do_refresh():
                log = _read_train_log()
                df_train, df_valid = _parse_train_log_metrics()
                if df_train is None:
                    df_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                if df_valid is None:
                    df_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                return log, df_train, df_train, df_valid, df_train

            train_log_refresh_btn.click(_do_refresh, outputs=[train_log_text, loss_plot, rf_loss_plot, valid_loss_plot, lr_plot])

            _auto_timer = gr.Timer(value=5, active=True)
            _auto_timer.tick(_do_refresh, outputs=[train_log_text, loss_plot, rf_loss_plot, valid_loss_plot, lr_plot])
            auto_refresh_interval.change(
                lambda v: float(v),
                inputs=[auto_refresh_interval],
                outputs=[_auto_timer],
            )

        else:
            gr.Markdown(
                "⚠️ **グラフ表示には `pandas` が必要です。**\n"
                "`pip install pandas` または `uv add pandas` を実行後に再起動してください。"
            )
            metrics_text = gr.Textbox(label="メトリクス（step / loss / rf_loss / lr）", interactive=False, lines=6)

            def _do_refresh_nopd():
                log = _read_train_log()
                df_train, df_valid = _parse_train_log_metrics()
                if df_train is None:
                    metrics = "（pandas未インストールのためグラフ非表示）"
                elif df_train.empty:
                    metrics = "（データなし）"
                else:
                    lines_out = [
                        f"step={int(r['step'])}  loss={r['loss']:.4f}  rf={r.get('rf_loss', float('nan')):.4f}  lr={r['lr']:.2e}"
                        for _, r in df_train.tail(10).iterrows()
                    ]
                    metrics = "\n".join(lines_out)
                return log, metrics

            train_log_refresh_btn.click(_do_refresh_nopd, outputs=[train_log_text, metrics_text])

            _auto_timer = gr.Timer(value=5, active=True)
            _auto_timer.tick(_do_refresh_nopd, outputs=[train_log_text, metrics_text])
            auto_refresh_interval.change(
                lambda v: float(v),
                inputs=[auto_refresh_interval],
                outputs=[_auto_timer],
            )

        _train_cfg_inputs = [
            train_manifest, train_output_dir,
            t_batch_size, t_grad_accum, t_num_workers, t_persistent_workers, t_prefetch_factor,
            t_allow_tf32, t_compile_model, t_precision,
            t_grad_checkpoint, t_grad_ckpt_store_every,
            t_optimizer, t_muon_momentum, t_learning_rate, t_weight_decay,
            t_adam_beta1, t_adam_beta2, t_adam_eps,
            t_lr_scheduler, t_warmup_steps, t_stable_steps, t_min_lr_scale,
            t_max_steps, t_max_text_len,
            t_text_dropout, t_speaker_dropout, t_timestep_stratified,
            t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,
            t_log_every, t_save_every,
            t_wandb_enabled, t_wandb_project, t_wandb_run_name,
            t_valid_ratio, t_valid_every,
            t_early_stopping, t_es_patience, t_es_min_delta,
            t_use_ema, t_ema_decay, t_seed,
            # v5専用オプション (v2.61)。_config_from_ui の末尾引数と同順。
            t_max_voice_len, t_max_style_len,
            t_voice_prob_ref, t_voice_dropout, t_style_dropout, t_style_dropout_tagged,
            t_length_bucket, t_length_bucket_window, t_cuda_prefetch,
        ]
        _train_exec_inputs = [
            train_manifest, train_output_dir, preset_dropdown,
            t_early_stopping, t_es_patience, t_es_min_delta,
            t_use_ema, t_ema_decay,
            resume_enabled, resume_checkpoint, save_mode,
            num_gpus,
            train_attention_backend,
            # 世代明示選択・メトリクスログ・診断ログ (v2.61)。_start_train の直後引数と同順。
            train_model_version, t_metrics_log, t_resource_logging,
        ] + _train_cfg_inputs

        def _update_train_cmd(manifest, output_dir, config_path,
                              use_early_stopping, es_patience, es_min_delta,
                              use_ema, ema_decay,
                              resume_enabled, resume_checkpoint, save_mode,
                              num_gpus, attention_backend,
                              model_version_choice="auto",
                              metrics_log_enabled=True, resource_logging=True,
                              *_rest):
            _base_ckpt = str(resume_checkpoint).strip() if resume_enabled else ""
            _mismatch = _train_generation_mismatch(model_version_choice, config_path, _base_ckpt)
            if _mismatch:
                return f"(開始出来ません: {_mismatch})"
            return _build_train_command(manifest, output_dir, config_path,
                                       use_early_stopping, es_patience, es_min_delta,
                                       use_ema, ema_decay,
                                       resume_enabled, resume_checkpoint, save_mode,
                                       num_gpus, attention_backend,
                                       base_checkpoint=_base_ckpt,
                                       metrics_log_enabled=metrics_log_enabled,
                                       resource_logging=resource_logging)

        for comp in [train_manifest, train_output_dir, preset_dropdown,
                      t_early_stopping, t_es_patience, t_es_min_delta,
                      t_use_ema, t_ema_decay,
                      resume_enabled, resume_checkpoint, save_mode,
                      num_gpus, train_attention_backend,
                      train_model_version, t_metrics_log, t_resource_logging]:
            comp.change(_update_train_cmd, inputs=_train_exec_inputs, outputs=[train_cmd_preview])

        # 表示を世代選択に連動 (v2.62 でメトリクスログ欄、v2.80 で他欄にも拡張)。
        # auto は世代が未確定のため両世代の欄を表示。表示切替のみで、
        # _train_exec_inputs 等の入力一覧・値の受け渡しは変化しない。
        # 世代専用欄:
        # - レガシー専用: メトリクスログ欄、Attention Backend、max_latent_steps・
        #   fixed_target 系、optimizer の lion/ademamix/sgd 選択肢
        # - v5 専用: v5 オプション欄（voice/style caption・データセット）
        # EMA・早期停止欄は両世代で有効なので常時表示（v2.80 の v5 移植）。
        _LEGACY_OPTIMIZERS = ["muon", "adamw", "lion", "ademamix", "sgd"]
        _V5_OPTIMIZERS = ["muon", "adamw"]

        def _toggle_generation_log_ui(model_version_choice):
            _choice = str(model_version_choice or "")
            show_legacy = _choice in ("legacy", "auto")
            show_v5 = _choice in ("v5", "auto")
            return (gr.update(visible=show_legacy),
                    gr.update(visible=show_v5),
                    gr.update(visible=show_legacy),
                    gr.update(visible=show_legacy),
                    gr.update(visible=show_legacy),
                    gr.update(visible=show_legacy),
                    gr.update(visible=show_v5),
                    gr.update(choices=_LEGACY_OPTIMIZERS if show_legacy else _V5_OPTIMIZERS))

        train_model_version.change(
            _toggle_generation_log_ui,
            inputs=[train_model_version],
            outputs=[t_legacy_metrics_acc, t_v5_metrics_acc,
                     train_attention_backend,
                     t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,
                     t_v5_options_acc,
                     t_optimizer],
        )

        def _load_preset(config_path: str):
            cfg_all = _load_yaml_config(config_path)
            cfg = cfg_all.get("train", {}) if isinstance(cfg_all, dict) else {}
            # v5専用オプション: "_v5_train" 節 → train 節 → データクラス既定値の順
            v5sec = cfg_all.get("_v5_train", {}) if isinstance(cfg_all, dict) else {}
            def g(k, fb): return cfg.get(k, fb)
            def g5(k):
                if isinstance(v5sec, dict) and k in v5sec:
                    return v5sec[k]
                if k in cfg:
                    return cfg[k]
                return v5_defaults.get(k)
            return (
                g("batch_size", 4), g("gradient_accumulation_steps", 2),
                g("num_workers", 4), g("dataloader_persistent_workers", True),
                g("dataloader_prefetch_factor", 2), g("allow_tf32", True),
                g("compile_model", False), g("precision", "bf16"),
                g("gradient_checkpointing", False), g("gradient_checkpointing_store_every", 0),
                g("optimizer", "muon"), g("muon_momentum", 0.95),
                g("learning_rate", 3e-4), g("weight_decay", 0.01),
                g("adam_beta1", 0.9), g("adam_beta2", 0.999), g("adam_eps", 1e-8),
                g("lr_scheduler", "wsd"), g("warmup_steps", 300),
                g("stable_steps", 2100), g("min_lr_scale", 0.01),
                g("max_steps", 3000), g("max_text_len", 256),
                g("text_condition_dropout", 0.15), g("speaker_condition_dropout", 0.15),
                g("timestep_stratified", True),
                g("max_latent_steps", 750), g("fixed_target_latent_steps", 750),
                g("fixed_target_full_mask", True),
                g("log_every", 10), g("save_every", 100),
                g("wandb_enabled", False), g("wandb_project", "") or "",
                g("wandb_run_name", "") or "",
                g("valid_ratio", 0.0), g("valid_every", 100),
                False, 3, 0.01, False, 0.9999,
                g("seed", 0),
                # v5専用オプション (v2.61)
                g5("max_voice_len"), g5("max_style_len"),
                g5("voice_probability_with_reference"), g5("voice_condition_dropout"),
                g5("style_condition_dropout"), g5("style_condition_dropout_tagged"),
                bool(g5("length_bucket_enabled")), g5("length_bucket_window_batches"),
                bool(g5("dataloader_cuda_prefetch")),
            )

        _preset_outputs = [
            t_batch_size, t_grad_accum, t_num_workers, t_persistent_workers, t_prefetch_factor,
            t_allow_tf32, t_compile_model, t_precision,
            t_grad_checkpoint, t_grad_ckpt_store_every,
            t_optimizer, t_muon_momentum, t_learning_rate, t_weight_decay,
            t_adam_beta1, t_adam_beta2, t_adam_eps,
            t_lr_scheduler, t_warmup_steps, t_stable_steps, t_min_lr_scale,
            t_max_steps, t_max_text_len,
            t_text_dropout, t_speaker_dropout, t_timestep_stratified,
            t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,
            t_log_every, t_save_every,
            t_wandb_enabled, t_wandb_project, t_wandb_run_name,
            t_valid_ratio, t_valid_every,
            t_early_stopping, t_es_patience, t_es_min_delta,
            t_use_ema, t_ema_decay, t_seed,
            # v5専用オプション (v2.61)。_load_preset の返り値と同順。
            t_max_voice_len, t_max_style_len,
            t_voice_prob_ref, t_voice_dropout, t_style_dropout, t_style_dropout_tagged,
            t_length_bucket, t_length_bucket_window, t_cuda_prefetch,
        ]

        preset_dropdown.change(_load_preset, inputs=[preset_dropdown], outputs=_preset_outputs)
        preset_refresh_btn.click(
            lambda: gr.Dropdown(choices=_scan_configs(), value=default_config or None),
            outputs=[preset_dropdown],
        )

        def _save_preset(name, *cfg_args):
            cfg_data = _config_from_ui(*cfg_args)
            return _save_yaml_config(name, cfg_data)

        preset_save_btn.click(
            _save_preset,
            inputs=[preset_name_input] + _train_cfg_inputs,
            outputs=[preset_status],
        )

        train_manifest_refresh.click(
            lambda: gr.Dropdown(choices=_scan_manifests(), value=(_scan_manifests() or [None])[-1]),
            outputs=[train_manifest],
        )

        train_start_btn.click(
            _start_train, inputs=_train_exec_inputs,
            outputs=[train_status, train_cmd_preview],
        )
        train_stop_btn.click(_stop_train, outputs=[train_status])
