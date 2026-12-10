"""LoRA学習タブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

from pathlib import Path

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False
    pd = None  # type: ignore

import gradio as gr

from gui_src.lora_tab import (
    _build_lora_train_command,
    _load_lora_preset,
    _parse_lora_log_metrics,
    _read_lora_train_log,
    _save_lora_preset,
    _scan_lora_configs,
    _start_lora_train,
    _stop_lora_train,
)
from gui_src.paths import LORA_DIR
from gui_src.runtime import _default_base_checkpoint
from gui_src.scanners import _scan_checkpoints, _scan_lora_adapters, _scan_manifests
from irodori_tts import model_version


def build_lora_train_tab():
    initial_checkpoints      = _scan_checkpoints()
    initial_manifests        = _scan_manifests()
    with gr.Tab("🚀 LoRA学習"):
        gr.Markdown(
            "## LoRA 学習\n"
            "ベースモデルに対して LoRA アダプタを学習します。\n\n"
            "> **必要ライブラリ**: `pip install peft`"
        )

        # ── プリセット管理 ── ← 追加
        with gr.Accordion("💾 プリセット管理（configs/ フォルダ）", open=True):
            with gr.Row():
                lora_preset_dropdown = gr.Dropdown(
                    label="プリセット選択",
                    choices=_scan_lora_configs(),
                    value=None,
                    scale=3,
                )
                lora_preset_refresh_btn = gr.Button("🔄 更新", scale=1)
            with gr.Row():
                lora_preset_name_input = gr.Textbox(
                    label="保存ファイル名（例: my_lora.yaml）",
                    value="my_lora.yaml",
                    scale=3,
                )
                lora_preset_save_btn = gr.Button("💾 保存", scale=1)
            lora_preset_status = gr.Textbox(label="プリセット操作結果", interactive=False, lines=1)

        # ── ベースモデル ──
        with gr.Row():
            lora_base_model = gr.Dropdown(
                label="ベースモデル (.pt / .safetensors)",
                choices=initial_checkpoints,
                value=(
                    _default_base_checkpoint()
                    if Path(_default_base_checkpoint()).is_file()
                    else (initial_checkpoints[-1] if initial_checkpoints else None)
                ),
                allow_custom_value=True, scale=4,
            )
            # モデル世代の明示選択 (v2.61)。LoRA既定値(target modules等)の選択も兼ねる。
            lora_model_version = gr.Dropdown(
                label="モデル世代（ベースモデル）",
                choices=list(model_version.VERSION_CHOICES),
                value="v5",
                info="auto=ベースモデルから自動判別。明示選択はベースモデルと一致必須（不一致時は開始時エラー）。",
                scale=2,
            )
            lora_base_refresh_btn = gr.Button("🔄 更新", scale=1)

        # ── マニフェスト ──
        with gr.Row():
            lora_manifest = gr.Dropdown(
                label="マニフェストファイル (.jsonl)",
                choices=initial_manifests,
                value=initial_manifests[-1] if initial_manifests else None,
                allow_custom_value=True, scale=4,
            )
            lora_manifest_refresh_btn = gr.Button("🔄", scale=1)

        # ── 実行名・保存先 ──
        with gr.Row():
            lora_run_name = gr.Textbox(
                label="実行名 (run_name)（空欄=タイムスタンプ自動生成）",
                value="", placeholder="my_lora_run", scale=2,
            )
            lora_output_dir = gr.Textbox(
                label="LoRA出力フォルダ（空欄=lora/{run_name}/）",
                value="", placeholder=str(LORA_DIR / "{run_name}"), scale=2,
            )

        # ── 保存モード・Attention ──
        with gr.Row():
            lora_save_mode = gr.Dropdown(
                label="保存モード",
                choices=["EMAのみ", "EMA + Full両方"],
                value="EMAのみ",
                info="EMAのみ=推論専用 / EMA+Full=Resume前提",
            )
            lora_attention_backend = gr.Dropdown(
                label="Attention Backend",
                choices=["sdpa", "flash2", "sage", "eager"],
                value="sdpa",
                # v5 スタックに attention backend の概念は無いため v5 選択時は非表示
                # （v2.85。auto 時は表示に復帰）。選択値は v5 経路では無視される。
                visible=False,
                info="sdpa=推奨 / flash2・sage=別途インストール必要（v1〜v4 のみ）",
            )
            # 診断ログ（VRAM・実行時間）の出力切替 (v2.61)
            lora_resource_logging = gr.Checkbox(
                label="診断ログ（VRAM・実行時間）",
                value=True,
                info="学習ログにVRAM使用量・step時間を記録します。グラフには影響しません。",
            )

        # ── LoRA設定 ──
        with gr.Accordion("🔧 LoRA設定", open=True):
            with gr.Row():
                lora_rank = gr.Slider(label="LoRAランク", minimum=1, maximum=128, value=16, step=1)
                lora_alpha = gr.Number(label="lora_alpha", value=32.0)
                lora_dropout = gr.Slider(label="lora_dropout", minimum=0.0, maximum=0.5, value=0.05, step=0.01)
            lora_target_modules = gr.Textbox(
                label="ターゲットモジュール（カンマ区切り / 正規表現）",
                value="auto",
                # 初期世代は v5（info は下記 _toggle_lora_version_ui で世代選択に連動）。
                info="auto=v5既定 (diffusion_attn)。v5は上流プリセット名 (diffusion_attn/"
                     "diffusion_attn_mlp/all_attn 等) も指定可。カンマ区切り list や ^ 始まりの"
                     "正規表現1本の直接指定も可能です。",
            )
            lora_modules_to_save = gr.Textbox(
                label="modules_to_save（指定モジュールはLoRAなしで全パラメータ学習）",
                value="auto",
                info="auto=ベースのDuration Predictor有無で自動 (有り: duration_predictor / 無し: none)。"
                     "none=無効、カンマ区切り指定可。",
            )

        # ── Resume設定 ──
        with gr.Accordion("🔄 Resume設定", open=False):
            lora_resume_enabled = gr.Checkbox(label="Resume（既存LoRAから再開）", value=False)
            with gr.Row():
                lora_resume_path = gr.Dropdown(
                    label="既存LoRAフォルダ（_full推奨）",
                    choices=_scan_lora_adapters(),
                    value=None, allow_custom_value=True, scale=4,
                )
                lora_resume_refresh_btn = gr.Button("🔄", scale=1)
            lora_resume_warning = gr.Markdown(visible=False)

            def _on_lora_resume_path_change(path):
                if path and "_ema" in str(path):
                    return gr.update(visible=True, value=(
                        "⚠️ **_ema フォルダを選択しています。**\n\n"
                        "EMA版にはoptimizer状態・step数が含まれないため、"
                        "学習は step=0 から再スタートします。\n"
                        "学習率ウォームアップが再度かかり、学習曲線が不連続になります。\n\n"
                        "中断した学習を完全に再開する場合は **_full フォルダ** を選択してください。"
                    ))
                return gr.update(visible=False)

            lora_resume_path.change(
                _on_lora_resume_path_change,
                inputs=[lora_resume_path], outputs=[lora_resume_warning],
            )
            lora_resume_refresh_btn.click(
                lambda: gr.Dropdown(choices=_scan_lora_adapters()),
                outputs=[lora_resume_path],
            )

        # ── 学習パラメータ ──
        with gr.Accordion("⚙️ 学習パラメータ", open=True):
            with gr.Row():
                lora_batch_size = gr.Slider(label="バッチサイズ", minimum=1, maximum=32, value=4, step=1)
                lora_grad_accum = gr.Slider(label="勾配蓄積ステップ", minimum=1, maximum=16, value=1, step=1)
            with gr.Row():
                lora_lr = gr.Number(label="学習率", value=1e-4)
                lora_optimizer = gr.Dropdown(
                    # 選択肢は世代選択に連動 (v2.85)。v5 の LoRA 学習は上流 v5 学習の
                    # オプティマイザ (adamw, muon) を使う（lora_train.py が他を ValueError で拒否）。
                    # 初期世代は v5 のため v5 向け選択肢で開始する。
                    label="オプティマイザ", choices=["adamw", "muon"],
                    value="adamw",
                    info="v5ベースは adamw/muon のみ（他世代は lion/ademamix も選択可）",
                )
                lora_lr_scheduler = gr.Dropdown(
                    label="スケジューラ", choices=["none", "cosine", "wsd"], value="none",
                )
                lora_warmup_steps = gr.Number(label="ウォームアップステップ", value=0, precision=0)
            with gr.Row():
                lora_max_steps = gr.Number(label="最大学習ステップ", value=1000, precision=0)
                lora_save_every = gr.Number(label="保存間隔", value=100, precision=0)
                lora_log_every = gr.Number(label="ログ間隔", value=10, precision=0)
            with gr.Row():
                lora_grad_checkpoint = gr.Checkbox(
                    label="勾配チェックポイントを有効化（VRAM削減・再計算で約20%低速）",
                    value=False,
                )
                lora_grad_ckpt_store_every = gr.Number(
                    label="勾配チェックポイント: 活性化保持の間隔N（0=全ブロック再計算）",
                    value=0, precision=0,
                    info="1/Nブロックごとに活性化を保持し再計算を削減するVRAM最適化（全バージョン適用可）。0=従来動作。勾配チェックポイント有効時のみ機能します。",
                )

        # ── EMA設定 ──
        with gr.Accordion("📊 EMA設定", open=False):
            with gr.Row():
                lora_use_ema = gr.Checkbox(label="EMAを有効化", value=True)
                lora_ema_decay = gr.Number(label="EMA減衰率", value=0.9999)

        # ── バリデーション設定 ──
        with gr.Accordion("✅ バリデーション設定", open=False):
            with gr.Row():
                lora_valid_ratio = gr.Slider(label="バリデーション分割比率", minimum=0.0, maximum=0.5, value=0.0, step=0.01)
                lora_valid_every = gr.Number(label="バリデーション実行間隔", value=100, precision=0)

        # ── Early Stopping ──
        with gr.Accordion("🛑 Early Stopping設定", open=False):
            with gr.Row():
                lora_early_stopping = gr.Checkbox(label="Early Stoppingを有効化", value=False)
                lora_es_patience = gr.Number(label="パティエンス", value=3, precision=0)
                lora_es_min_delta = gr.Number(label="最小悪化量", value=0.01)

        # ── ローカルメトリクスログ設定 ──
        with gr.Accordion("📊 ローカルメトリクスログ設定", open=False):
            gr.Markdown("*有効化するとlogsフォルダに`lora_metrics_log.jsonl`を書き出し、GUI上のグラフにリアルタイム反映します（クラウド不要）。*")
            with gr.Row():
                lora_wandb_enabled = gr.Checkbox(label="ローカルメトリクスログを有効化", value=False)
            lora_wandb_project  = gr.Textbox(value="", visible=False)
            lora_wandb_run_name = gr.Textbox(value="", visible=False)

        lora_seed = gr.Number(label="乱数シード", value=0, precision=0)

        gr.Markdown("### 📋 実行コマンドプレビュー")
        lora_cmd_preview = gr.Textbox(label="コマンドライン（確認用）", interactive=False, lines=3)

        with gr.Row():
            lora_start_btn = gr.Button("▶️ LoRA学習開始", variant="primary", size="lg")
            lora_stop_btn = gr.Button("⏹️ 停止", variant="stop")
        lora_train_status = gr.Textbox(label="実行状況", interactive=False, lines=2)

        gr.Markdown("### 📈 学習ログ・グラフ")
        with gr.Row():
            lora_log_interval = gr.Slider(label="自動更新間隔（秒）", minimum=2, maximum=60, value=5, step=1, scale=3)
            lora_log_refresh_btn = gr.Button("🔄 手動更新", scale=1)
        lora_log_text = gr.Textbox(label="LoRA学習ログ（末尾200行）", interactive=False, lines=15, max_lines=15)

        if _PANDAS_AVAILABLE:
            gr.Markdown("*ログ・グラフは自動更新されます（手動更新ボタンでも即時反映可）。*")
            _lora_empty_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
            _lora_empty_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
            with gr.Row():
                lora_loss_plot = gr.LinePlot(
                    value=_lora_empty_train,
                    label="Train Loss",
                    x="step", y="loss",
                    height=300,
                )
                lora_rf_loss_plot = gr.LinePlot(
                    value=_lora_empty_train,
                    label="Train RF Loss",
                    x="step", y="rf_loss",
                    height=300,
                )
            with gr.Row():
                lora_valid_loss_plot = gr.LinePlot(
                    value=_lora_empty_valid,
                    label="Valid Loss",
                    x="step", y="loss",
                    height=300,
                )
                lora_lr_plot = gr.LinePlot(
                    value=_lora_empty_train,
                    label="学習率曲線",
                    x="step", y="lr",
                    height=300,
                )
        else:
            gr.Markdown(
                "⚠️ **グラフ表示には `pandas` が必要です。**\n"
                "`pip install pandas` を実行後に再起動してください。"
            )

        # ── イベント配線 ──
        _lora_exec_inputs = [
            lora_base_model, lora_manifest, lora_output_dir, lora_run_name,
            lora_rank, lora_alpha, lora_dropout, lora_target_modules,
            lora_save_mode, lora_attention_backend,
            lora_early_stopping, lora_es_patience, lora_es_min_delta,
            lora_use_ema, lora_ema_decay,
            lora_resume_enabled, lora_resume_path,
            lora_batch_size, lora_grad_accum, lora_lr, lora_optimizer,
            lora_lr_scheduler, lora_warmup_steps,
            lora_max_steps, lora_save_every, lora_log_every,
            lora_valid_ratio, lora_valid_every,
            lora_wandb_enabled, lora_wandb_project, lora_wandb_run_name,
            lora_seed,
            lora_model_version, lora_modules_to_save,
            lora_grad_checkpoint, lora_grad_ckpt_store_every,
            lora_resource_logging,
        ]

        # プリセット読み込み・保存対象コンポーネント
        # （base_model / manifest / output_dir / run_name はパス依存のため読み込み対象外）
        _lora_preset_outputs = [
            lora_rank, lora_alpha, lora_dropout, lora_target_modules,
            lora_save_mode, lora_attention_backend,
            lora_early_stopping, lora_es_patience, lora_es_min_delta,
            lora_use_ema, lora_ema_decay,
            lora_batch_size, lora_grad_accum, lora_lr, lora_optimizer,
            lora_lr_scheduler, lora_warmup_steps,
            lora_max_steps, lora_save_every, lora_log_every,
            lora_valid_ratio, lora_valid_every,
            lora_wandb_enabled, lora_wandb_project, lora_wandb_run_name,
            lora_seed,
            lora_model_version, lora_modules_to_save,
            lora_grad_checkpoint, lora_grad_ckpt_store_every,
            lora_resource_logging,
        ]

        def _update_lora_cmd(*args):
            try:
                return " ".join(_build_lora_train_command(*args))
            except Exception as e:
                return f"(プレビュー生成エラー: {e})"

        # 世代専用欄の表示をモデル世代選択に連動 (v2.85、v5機能差対照 Phase D)。
        # 表示・選択肢・info の切替のみで、_lora_exec_inputs 等の入力一覧は変化しない。
        # - v5: Attention Backend 非表示（v5 経路に概念なし）、オプティマイザは
        #   adamw/muon（lora_train.py v5 が他を ValueError で拒否）、info はプリセット名説明
        # - v1〜v4: Attention Backend 表示、選択肢全集、カンマ区切り/正規表現説明
        # - auto: 世代未確定なので全集・両説明（学習タブの auto と同じ方針）
        _LORA_LEGACY_OPTIMIZERS = ["adamw", "muon", "lion", "ademamix"]
        _LORA_V5_OPTIMIZERS = ["adamw", "muon"]
        _LORA_TARGET_INFO_V5 = (
            "auto=v5既定 (diffusion_attn)。v5は上流プリセット名 (diffusion_attn/"
            "diffusion_attn_mlp/all_attn 等) も指定可。カンマ区切り list や ^ 始まりの"
            "正規表現1本の直接指定も可能です。"
        )
        _LORA_TARGET_INFO_LEGACY = (
            "auto=バージョン既定値 (v1〜v3: wq,wk,wv,wo / v4: 拡散attention限定regex)。"
            "カンマ区切り list や ^ 始まりの正規表現1本の直接指定も可能です。"
        )
        _LORA_TARGET_INFO_AUTO = (
            "auto=バージョン既定値 (v1〜v3: wq,wk,wv,wo / v4: 拡散attention限定regex / "
            "v5: diffusion_attn)。v5は上流プリセット名 (diffusion_attn 等) も指定可。"
            "カンマ区切り list や ^ 始まりの正規表現1本の直接指定も可能です。"
        )

        def _toggle_lora_version_ui(model_version_choice):
            _choice = str(model_version_choice or "").strip().lower()
            show_v5 = _choice == "v5"
            if show_v5:
                target_info = _LORA_TARGET_INFO_V5
            elif _choice == model_version.VERSION_AUTO:
                target_info = _LORA_TARGET_INFO_AUTO
            else:
                target_info = _LORA_TARGET_INFO_LEGACY
            return (gr.update(visible=not show_v5),
                    gr.update(choices=_LORA_V5_OPTIMIZERS if show_v5
                              else _LORA_LEGACY_OPTIMIZERS),
                    gr.update(info=target_info))

        lora_model_version.change(
            _toggle_lora_version_ui,
            inputs=[lora_model_version],
            outputs=[lora_attention_backend, lora_optimizer, lora_target_modules],
        )

        for comp in [lora_base_model, lora_manifest, lora_output_dir, lora_run_name,
                      lora_rank, lora_alpha, lora_dropout, lora_target_modules,
                      lora_model_version, lora_modules_to_save,
                      lora_save_mode, lora_attention_backend,
                      lora_use_ema, lora_ema_decay, lora_max_steps,
                      lora_grad_checkpoint, lora_resource_logging]:
            comp.change(_update_lora_cmd, inputs=_lora_exec_inputs, outputs=[lora_cmd_preview])

        # プリセット読み込み・更新・保存
        lora_preset_dropdown.change(
            _load_lora_preset,
            inputs=[lora_preset_dropdown],
            outputs=_lora_preset_outputs,
        )
        lora_preset_refresh_btn.click(
            lambda: gr.Dropdown(choices=_scan_lora_configs(), value=None),
            outputs=[lora_preset_dropdown],
        )
        lora_preset_save_btn.click(
            _save_lora_preset,
            inputs=[lora_preset_name_input] + _lora_exec_inputs,
            outputs=[lora_preset_status],
        )

        lora_base_refresh_btn.click(
            lambda: gr.Dropdown(choices=_scan_checkpoints(), value=(_scan_checkpoints() or [None])[-1]),
            outputs=[lora_base_model],
        )
        lora_manifest_refresh_btn.click(
            lambda: gr.Dropdown(choices=_scan_manifests(), value=(_scan_manifests() or [None])[-1]),
            outputs=[lora_manifest],
        )
        lora_start_btn.click(_start_lora_train, inputs=_lora_exec_inputs,
                             outputs=[lora_train_status, lora_cmd_preview])
        lora_stop_btn.click(_stop_lora_train, outputs=[lora_train_status])

        if _PANDAS_AVAILABLE:
            def _do_lora_refresh():
                log = _read_lora_train_log()
                df_train, df_valid = _parse_lora_log_metrics()
                if df_train is None:
                    df_train = pd.DataFrame({"step": [], "loss": [], "rf_loss": [], "lr": []})
                if df_valid is None:
                    df_valid = pd.DataFrame({"step": [], "loss": [], "rf_loss": []})
                return log, df_train, df_train, df_valid, df_train

            lora_log_refresh_btn.click(
                _do_lora_refresh,
                outputs=[lora_log_text, lora_loss_plot, lora_rf_loss_plot, lora_valid_loss_plot, lora_lr_plot],
            )
            _lora_timer = gr.Timer(value=5, active=True)
            _lora_timer.tick(
                _do_lora_refresh,
                outputs=[lora_log_text, lora_loss_plot, lora_rf_loss_plot, lora_valid_loss_plot, lora_lr_plot],
            )
        else:
            lora_log_refresh_btn.click(_read_lora_train_log, outputs=[lora_log_text])
            _lora_timer = gr.Timer(value=5, active=True)
            _lora_timer.tick(_read_lora_train_log, outputs=[lora_log_text])

        lora_log_interval.change(lambda v: float(v), inputs=[lora_log_interval], outputs=[_lora_timer])
