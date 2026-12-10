"""LoRAマージタブ の UI 構築（gradio_app.py build_ui からの機械分割。レイアウトは原文のまま）。"""
from __future__ import annotations

import gradio as gr

from gui_src.merge_tab import (
    V5_METHOD_UNSPECIFIED,
    _merge_scan,
    adapter_indicates_v5,
    build_partial_group_methods,
    ckpt_indicates_v5,
)
from gui_src.paths import BASE_DIR, CHECKPOINTS_DIR
from lora_merge import (
    peek_adapter_version,
    run_lora_lora_merge,
    run_lora_merge,
    scan_lora_adapters_for_merge,
)
from merge import get_default_base_path


def build_lora_merge_tab():
    with gr.Tab("🧬 LoRAマージ"):
        gr.Markdown("## LoRAマージ")

        initial_lm_adapters = scan_lora_adapters_for_merge()
        initial_lm_ckpts    = _merge_scan()
        default_lm_base     = get_default_base_path()
        default_lm_base_sel = (
            default_lm_base if default_lm_base in initial_lm_ckpts
            else (initial_lm_ckpts[-1] if initial_lm_ckpts else "")
        )
        # v5 専用グループ欄の初期表示（選択値の版数を軽量先読み。フォーク拡張: Phase B）
        ll_v5_visible = (
            adapter_indicates_v5(initial_lm_adapters[0] if initial_lm_adapters else "")
            or adapter_indicates_v5(initial_lm_adapters[1] if len(initial_lm_adapters) > 1 else "")
        )
        lm_v5_visible = ckpt_indicates_v5(default_lm_base_sel)

        with gr.Tabs():

            # ─────────────────────────────────────────────────────
            # サブタブ1: 通常LoRAマージ（アダプタ同士）
            # ─────────────────────────────────────────────────────
            with gr.Tab("🔀 通常LoRAマージ"):
                gr.Markdown(
                    "## 通常LoRAマージ\n"
                    "LoRAアダプタ同士をマージして新しいLoRAアダプタを生成します。\n"
                    "ベースモデルへの焼き込みは行いません。\n\n"
                    "> **出力**: `lora/lora_merged_*/` フォルダ（推論タブで直接使用可）"
                )

                with gr.Row():
                    ll_adapter_a = gr.Dropdown(
                        label="アダプタA",
                        choices=["（なし）"] + initial_lm_adapters,
                        value=initial_lm_adapters[0] if initial_lm_adapters else "（なし）",
                        allow_custom_value=True, scale=4,
                    )
                    ll_ver_a   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                    ll_ref_a   = gr.Button("🔄", scale=1)

                with gr.Row():
                    ll_adapter_b = gr.Dropdown(
                        label="アダプタB",
                        choices=["（なし）"] + initial_lm_adapters,
                        value=initial_lm_adapters[1] if len(initial_lm_adapters) > 1 else "（なし）",
                        allow_custom_value=True, scale=4,
                    )
                    ll_ver_b   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                    ll_ref_b   = gr.Button("🔄", scale=1)

                with gr.Accordion("⚙️ マージ設定", open=True):
                    ll_method = gr.Dropdown(
                        label="マージ手法",
                        choices=["weighted_average", "slerp", "task_arithmetic"],
                        value="weighted_average",
                        info="weighted_average: 安定 / slerp: ノルム保持 / task_arithmetic: ベースアダプタ必要",
                    )
                    with gr.Row():
                        ll_alpha    = gr.Slider(label="α（アダプタAの割合）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                    with gr.Group() as ll_ta_group:
                        gr.Markdown("**Task Arithmetic 設定**")
                        with gr.Row():
                            ll_lambda_a = gr.Slider(label="λA", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                            ll_lambda_b = gr.Slider(label="λB（自動正規化）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                        with gr.Row():
                            ll_base_adapter = gr.Dropdown(
                                label="ベースアダプタ（Task Arithmetic用）",
                                choices=["（なし）"] + initial_lm_adapters,
                                value="（なし）",
                                allow_custom_value=True, scale=4,
                            )
                            ll_ref_base = gr.Button("🔄", scale=1)

                with gr.Accordion("🧩 部分マージ（グループ別手法）", open=False):
                    gr.Markdown(
                        "有効にすると、レイヤーグループごとに異なる手法でマージできます。\n"
                        "上の「マージ設定」より優先されます。"
                    )
                    ll_use_partial = gr.Checkbox(label="部分マージを有効にする", value=False)
                    _ll_mc = ["weighted_average", "slerp", "task_arithmetic"]
                    with gr.Group():
                        gr.Markdown("#### text グループ")
                        with gr.Row():
                            ll_pg_text_m = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                            ll_pg_text_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_text_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_text_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### speaker グループ")
                        with gr.Row():
                            ll_pg_spk_m  = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                            ll_pg_spk_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_spk_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_spk_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### diffusion_core グループ")
                        with gr.Row():
                            ll_pg_diff_m = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                            ll_pg_diff_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_diff_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_diff_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### io グループ")
                        with gr.Row():
                            ll_pg_io_m   = gr.Dropdown(choices=_ll_mc, value="weighted_average", label="手法")
                            ll_pg_io_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_io_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_io_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                    # v5 専用グループ（選択アダプタが v5 のときのみ表示。フォーク拡張: v5機能差対照 Phase B）。
                    # 「（未指定 → 既定）」のままの群はエンジン既定（weighted_average α=0.5）で統合される。
                    _ll_v5_mc = [V5_METHOD_UNSPECIFIED] + _ll_mc
                    with gr.Group(visible=ll_v5_visible) as ll_pg_v5_group:
                        gr.Markdown(
                            "#### v5 専用グループ（v5 アダプタ選択時のみ表示）\n"
                            "text_backbone / caption / style / prefix / duration — "
                            "グループの意味は本体モデルと同じ（merge.py の v5 グループ表）。"
                        )
                        gr.Markdown("#### text_backbone グループ")
                        with gr.Row():
                            ll_pg_tb_m   = gr.Dropdown(choices=_ll_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                            ll_pg_tb_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_tb_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_tb_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### caption グループ")
                        with gr.Row():
                            ll_pg_cap_m  = gr.Dropdown(choices=_ll_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                            ll_pg_cap_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_cap_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_cap_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### style グループ")
                        with gr.Row():
                            ll_pg_sty_m  = gr.Dropdown(choices=_ll_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                            ll_pg_sty_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_sty_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_sty_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### prefix グループ")
                        with gr.Row():
                            ll_pg_pre_m  = gr.Dropdown(choices=_ll_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                            ll_pg_pre_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_pre_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_pre_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                        gr.Markdown("#### duration グループ")
                        with gr.Row():
                            ll_pg_dur_m  = gr.Dropdown(choices=_ll_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                            ll_pg_dur_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                            ll_pg_dur_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                            ll_pg_dur_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                with gr.Accordion("💾 出力設定", open=True):
                    ll_output_dir = gr.Textbox(
                        label="保存先フォルダ（空欄=lora/lora_merged_*/）",
                        value="",
                        placeholder=str(BASE_DIR / "lora" / "lora_merged_*"),
                    )

                ll_run_btn = gr.Button("🔀 LoRAマージ実行", variant="primary", size="lg")
                ll_status  = gr.Textbox(label="実行結果", interactive=False, lines=10)

                # ── イベント ──
                def _ll_rescan():
                    ads = scan_lora_adapters_for_merge()
                    return gr.Dropdown(choices=["（なし）"] + ads)

                def _ll_ver(v):
                    if not v or str(v).strip() in ("", "（なし）"):
                        return ""
                    return peek_adapter_version(str(v).strip())

                def _ll_method_change(m):
                    return gr.update(visible=(m == "task_arithmetic"))

                # v5 専用グループ欄の表示連動（アダプタの版数を軽量先読み。Phase B）
                def _ll_partial_version_ui(a, b):
                    return gr.update(visible=(
                        adapter_indicates_v5(a) or adapter_indicates_v5(b)
                    ))

                ll_ref_b.click(_ll_rescan, outputs=[ll_adapter_b])
                ll_ref_base.click(_ll_rescan, outputs=[ll_base_adapter])
                ll_adapter_a.change(_ll_ver, inputs=[ll_adapter_a], outputs=[ll_ver_a])
                ll_adapter_b.change(_ll_ver, inputs=[ll_adapter_b], outputs=[ll_ver_b])
                ll_adapter_a.change(
                    _ll_partial_version_ui,
                    inputs=[ll_adapter_a, ll_adapter_b], outputs=[ll_pg_v5_group],
                )
                ll_adapter_b.change(
                    _ll_partial_version_ui,
                    inputs=[ll_adapter_a, ll_adapter_b], outputs=[ll_pg_v5_group],
                )
                # 再スキャンで選択値が変わった場合も表示を追随させる。
                ll_ref_a.click(_ll_rescan, outputs=[ll_adapter_a]).then(
                    _ll_partial_version_ui,
                    inputs=[ll_adapter_a, ll_adapter_b], outputs=[ll_pg_v5_group],
                )
                ll_ref_b.click(_ll_rescan, outputs=[ll_adapter_b]).then(
                    _ll_partial_version_ui,
                    inputs=[ll_adapter_a, ll_adapter_b], outputs=[ll_pg_v5_group],
                )
                ll_method.change(_ll_method_change, inputs=[ll_method], outputs=[ll_ta_group])

                def _run_ll_merge_ui(
                    adapter_a, adapter_b,
                    method, alpha, lambda_a, lambda_b, base_adapter,
                    use_partial,
                    pg_text_m, pg_text_a, pg_text_la, pg_text_lb,
                    pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb,
                    pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb,
                    pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb,
                    output_dir,
                    # v5 専用グループ（v5アダプタ選択時のみ有効。フォーク拡張: Phase B）
                    pg_tb_m, pg_tb_a, pg_tb_la, pg_tb_lb,
                    pg_cap_m, pg_cap_a, pg_cap_la, pg_cap_lb,
                    pg_sty_m, pg_sty_a, pg_sty_la, pg_sty_lb,
                    pg_pre_m, pg_pre_a, pg_pre_la, pg_pre_lb,
                    pg_dur_m, pg_dur_a, pg_dur_la, pg_dur_lb,
                ) -> str:
                    if str(adapter_a).strip() in ("", "（なし）"):
                        return "❌ アダプタAを選択してください。"
                    if str(adapter_b).strip() in ("", "（なし）"):
                        return "❌ アダプタBを選択してください。"

                    def _norm(a, b):
                        t = float(a) + float(b)
                        return (float(a)/t, float(b)/t) if t > 0 else (0.5, 0.5)

                    gm = None
                    version_note = ""
                    if use_partial:
                        gm, version_note = build_partial_group_methods(
                            {
                                "text":          (pg_text_m, pg_text_a, pg_text_la, pg_text_lb),
                                "speaker":       (pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb),
                                "diffusion_core":(pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb),
                                "io":            (pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb),
                            },
                            {
                                "text_backbone": (pg_tb_m,   pg_tb_a,   pg_tb_la,   pg_tb_lb),
                                "caption":       (pg_cap_m,  pg_cap_a,  pg_cap_la,  pg_cap_lb),
                                "style":         (pg_sty_m,  pg_sty_a,  pg_sty_la,  pg_sty_lb),
                                "prefix":        (pg_pre_m,  pg_pre_a,  pg_pre_la,  pg_pre_lb),
                                "duration":      (pg_dur_m,  pg_dur_a,  pg_dur_la,  pg_dur_lb),
                            },
                            adapter_indicates_v5(adapter_a) or adapter_indicates_v5(adapter_b),
                        )

                    ba = str(base_adapter).strip()
                    ba = None if ba in ("", "（なし）") else ba
                    la_n, lb_n = _norm(lambda_a, lambda_b)

                    ok, msg = run_lora_lora_merge(
                        adapter_dir_a=str(adapter_a).strip(),
                        adapter_dir_b=str(adapter_b).strip(),
                        method=str(method),
                        alpha=float(alpha),
                        lambda_a=la_n,
                        lambda_b=lb_n,
                        base_adapter_dir=ba,
                        use_partial=bool(use_partial),
                        group_methods=gm,
                        output_dir=str(output_dir).strip() or None,
                    )
                    # グループ未指定の v5 専用キーはエンジン側で暗黙に既定統合されるため、
                    # 実行ログには GUI 側で明示する（lora_merge.py 側の挙動は変えない）。
                    if ok and version_note:
                        msg = msg + "\n" + version_note
                    return msg

                _ll_inputs = [
                    ll_adapter_a, ll_adapter_b,
                    ll_method, ll_alpha, ll_lambda_a, ll_lambda_b, ll_base_adapter,
                    ll_use_partial,
                    ll_pg_text_m, ll_pg_text_a, ll_pg_text_la, ll_pg_text_lb,
                    ll_pg_spk_m,  ll_pg_spk_a,  ll_pg_spk_la,  ll_pg_spk_lb,
                    ll_pg_diff_m, ll_pg_diff_a, ll_pg_diff_la, ll_pg_diff_lb,
                    ll_pg_io_m,   ll_pg_io_a,   ll_pg_io_la,   ll_pg_io_lb,
                    ll_output_dir,
                    # v5 専用グループ（末尾追加。既存の並び順は変えない。Phase B）
                    ll_pg_tb_m,  ll_pg_tb_a,  ll_pg_tb_la,  ll_pg_tb_lb,
                    ll_pg_cap_m, ll_pg_cap_a, ll_pg_cap_la, ll_pg_cap_lb,
                    ll_pg_sty_m, ll_pg_sty_a, ll_pg_sty_la, ll_pg_sty_lb,
                    ll_pg_pre_m, ll_pg_pre_a, ll_pg_pre_la, ll_pg_pre_lb,
                    ll_pg_dur_m, ll_pg_dur_a, ll_pg_dur_la, ll_pg_dur_lb,
                ]
                ll_run_btn.click(_run_ll_merge_ui, inputs=_ll_inputs, outputs=[ll_status])

            # ─────────────────────────────────────────────────────
            # サブタブ2: 本体モデルマージ（焼き込み）
            # ─────────────────────────────────────────────────────
            with gr.Tab("🔥 本体モデルマージ（焼き込み）"):
                gr.Markdown(
                    "## 本体モデルマージ（焼き込み）\n"
                    "LoRAアダプタをベースモデルに焼き込み、マージ済みモデルを生成します。\n\n"
                    "> **出力**: `checkpoints/lora_merged/` フォルダ（推論タブで直接使用可）"
                )

                with gr.Row():
                    lm_base_model = gr.Dropdown(
                        label="ベースモデル (.pt / .safetensors)",
                        choices=initial_lm_ckpts,
                        value=default_lm_base if default_lm_base in initial_lm_ckpts else (initial_lm_ckpts[-1] if initial_lm_ckpts else None),
                        allow_custom_value=True, scale=4,
                    )
                    lm_refresh_base = gr.Button("🔄", scale=1)

                with gr.Accordion("🅰️ アダプタA（必須）", open=True):
                    with gr.Row():
                        lm_adapter_a1 = gr.Dropdown(
                            label="アダプタA-1",
                            choices=["（なし）"] + initial_lm_adapters,
                            value=initial_lm_adapters[0] if initial_lm_adapters else "（なし）",
                            allow_custom_value=True, scale=4,
                        )
                        lm_scale_a1 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                        lm_ver_a1   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                        lm_ref_a1   = gr.Button("🔄", scale=1)
                    with gr.Row():
                        lm_adapter_a2 = gr.Dropdown(
                            label="アダプタA-2（省略可）",
                            choices=["（なし）"] + initial_lm_adapters,
                            value="（なし）",
                            allow_custom_value=True, scale=4,
                        )
                        lm_scale_a2 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                        lm_ver_a2   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                        lm_ref_a2   = gr.Button("🔄", scale=1)
                    with gr.Accordion("🧩 部分焼き込みA", open=False):
                        lm_use_pbake_a = gr.Checkbox(label="部分焼き込みAを有効にする", value=False)
                        with gr.Row():
                            lm_pbake_a_text  = gr.Checkbox(label="text",           value=True)
                            lm_pbake_a_spk   = gr.Checkbox(label="speaker",        value=True)
                            lm_pbake_a_diff  = gr.Checkbox(label="diffusion_core", value=True)
                            lm_pbake_a_io    = gr.Checkbox(label="io",             value=True)
                        # v5 専用グループ（ベースモデルが v5 のときのみ表示。フォーク拡張: Phase B）
                        with gr.Row(visible=lm_v5_visible) as lm_pbake_a_v5_row:
                            lm_pbake_a_tb  = gr.Checkbox(label="text_backbone", value=True)
                            lm_pbake_a_cap = gr.Checkbox(label="caption",       value=True)
                            lm_pbake_a_sty = gr.Checkbox(label="style",         value=True)
                            lm_pbake_a_pre = gr.Checkbox(label="prefix",        value=True)
                            lm_pbake_a_dur = gr.Checkbox(label="duration",      value=True)

                with gr.Accordion("🔀 焼き込み後マージ（オプション）", open=False):
                    lm_post_method = gr.Dropdown(
                        label="マージ手法",
                        choices=["none", "weighted_average", "slerp", "task_arithmetic"],
                        value="none",
                        info="none=焼き込みのみ",
                    )
                    with gr.Group() as lm_post_group:
                        with gr.Row():
                            lm_post_alpha = gr.Slider(label="α（アダプタA側の割合）", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                        with gr.Row():
                            lm_post_lam_a = gr.Slider(label="λA", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                            lm_post_lam_b = gr.Slider(label="λB", minimum=0.0, maximum=1.0, value=0.5, step=0.01)
                        with gr.Row():
                            lm_post_base = gr.Dropdown(
                                label="Task Arithmetic用ベースモデル（省略時=ベースモデルと同じ）",
                                choices=["（省略）"] + initial_lm_ckpts,
                                value="（省略）",
                                allow_custom_value=True, scale=4,
                            )
                            lm_ref_post_base = gr.Button("🔄", scale=1)

                    with gr.Group() as lm_adp_b_group:
                        gr.Markdown("**アダプタB**")
                        with gr.Row():
                            lm_adapter_b1 = gr.Dropdown(
                                label="アダプタB-1",
                                choices=["（なし）"] + initial_lm_adapters,
                                value="（なし）",
                                allow_custom_value=True, scale=4,
                            )
                            lm_scale_b1 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                            lm_ver_b1   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                            lm_ref_b1   = gr.Button("🔄", scale=1)
                        with gr.Row():
                            lm_adapter_b2 = gr.Dropdown(
                                label="アダプタB-2（省略可）",
                                choices=["（なし）"] + initial_lm_adapters,
                                value="（なし）",
                                allow_custom_value=True, scale=4,
                            )
                            lm_scale_b2 = gr.Slider(label="scale", minimum=0.0, maximum=2.0, value=1.0, step=0.05, scale=2)
                            lm_ver_b2   = gr.Textbox(label="バージョン", interactive=False, scale=1, max_lines=1)
                            lm_ref_b2   = gr.Button("🔄", scale=1)
                        with gr.Accordion("🧩 部分焼き込みB", open=False):
                            lm_use_pbake_b = gr.Checkbox(label="部分焼き込みBを有効にする", value=False)
                            with gr.Row():
                                lm_pbake_b_text = gr.Checkbox(label="text",           value=True)
                                lm_pbake_b_spk  = gr.Checkbox(label="speaker",        value=True)
                                lm_pbake_b_diff = gr.Checkbox(label="diffusion_core", value=True)
                                lm_pbake_b_io   = gr.Checkbox(label="io",             value=True)
                            # v5 専用グループ（ベースモデルが v5 のときのみ表示。フォーク拡張: Phase B）
                            with gr.Row(visible=lm_v5_visible) as lm_pbake_b_v5_row:
                                lm_pbake_b_tb  = gr.Checkbox(label="text_backbone", value=True)
                                lm_pbake_b_cap = gr.Checkbox(label="caption",       value=True)
                                lm_pbake_b_sty = gr.Checkbox(label="style",         value=True)
                                lm_pbake_b_pre = gr.Checkbox(label="prefix",        value=True)
                                lm_pbake_b_dur = gr.Checkbox(label="duration",      value=True)

                    with gr.Accordion("🧩 部分マージ（焼き込み後・グループ別）", open=False):
                        lm_use_partial = gr.Checkbox(label="部分マージを有効にする", value=False)
                        _lm_mc = ["weighted_average", "slerp", "task_arithmetic"]
                        with gr.Group():
                            gr.Markdown("#### text グループ")
                            with gr.Row():
                                lm_pg_text_m = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                lm_pg_text_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_text_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_text_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### speaker グループ")
                            with gr.Row():
                                lm_pg_spk_m  = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                lm_pg_spk_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_spk_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_spk_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### diffusion_core グループ")
                            with gr.Row():
                                lm_pg_diff_m = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                lm_pg_diff_a = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_diff_la= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_diff_lb= gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### io グループ")
                            with gr.Row():
                                lm_pg_io_m   = gr.Dropdown(choices=_lm_mc, value="weighted_average", label="手法")
                                lm_pg_io_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_io_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_io_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                        # v5 専用グループ（ベースモデルが v5 のときのみ表示。フォーク拡張: v5機能差対照 Phase B）。
                        # 「（未指定 → 既定）」のままの群はエンジン既定（weighted_average α=0.5）で統合される。
                        _lm_v5_mc = [V5_METHOD_UNSPECIFIED] + _lm_mc
                        with gr.Group(visible=lm_v5_visible) as lm_pg_v5_group:
                            gr.Markdown(
                                "#### v5 専用グループ（v5 モデル選択時のみ表示）\n"
                                "text_backbone / caption / style / prefix / duration — "
                                "グループの意味は本体モデルと同じ（merge.py の v5 グループ表）。"
                            )
                            gr.Markdown("#### text_backbone グループ")
                            with gr.Row():
                                lm_pg_tb_m   = gr.Dropdown(choices=_lm_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                                lm_pg_tb_a   = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_tb_la  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_tb_lb  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### caption グループ")
                            with gr.Row():
                                lm_pg_cap_m  = gr.Dropdown(choices=_lm_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                                lm_pg_cap_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_cap_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_cap_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### style グループ")
                            with gr.Row():
                                lm_pg_sty_m  = gr.Dropdown(choices=_lm_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                                lm_pg_sty_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_sty_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_sty_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### prefix グループ")
                            with gr.Row():
                                lm_pg_pre_m  = gr.Dropdown(choices=_lm_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                                lm_pg_pre_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_pre_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_pre_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")
                            gr.Markdown("#### duration グループ")
                            with gr.Row():
                                lm_pg_dur_m  = gr.Dropdown(choices=_lm_v5_mc, value=V5_METHOD_UNSPECIFIED, label="手法")
                                lm_pg_dur_a  = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="α")
                                lm_pg_dur_la = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λA")
                                lm_pg_dur_lb = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.01, label="λB")

                with gr.Accordion("💾 出力設定", open=True):
                    with gr.Row():
                        lm_output_format = gr.Dropdown(
                            label="保存形式",
                            choices=[".safetensors", ".pt"],
                            value=".safetensors",
                            scale=1,
                        )
                        lm_output_dir = gr.Textbox(
                            label="保存先フォルダ（空欄=checkpoints/lora_merged/）",
                            value="",
                            placeholder=str(CHECKPOINTS_DIR / "lora_merged"),
                            scale=3,
                        )

                lm_run_btn = gr.Button("🔥 焼き込みマージ実行", variant="primary", size="lg")
                lm_status  = gr.Textbox(label="実行結果", interactive=False, lines=12)

                # ── イベント ──
                def _lm_rescan_ckpts():
                    ckpts = _merge_scan()
                    return gr.Dropdown(choices=ckpts, value=ckpts[-1] if ckpts else None)

                def _lm_rescan_adapters():
                    ads = scan_lora_adapters_for_merge()
                    return gr.Dropdown(choices=["（なし）"] + ads)

                def _lm_ver(v):
                    if not v or str(v).strip() in ("", "（なし）"):
                        return ""
                    return peek_adapter_version(str(v).strip())

                def _lm_post_method_change(m):
                    vis = m != "none"
                    return gr.update(visible=vis), gr.update(visible=vis)

                # v5 専用グループ欄の表示連動（ベースモデルの版数を軽量先読み。Phase B）。
                # 部分焼き込み・焼き込み後マージのグループ表はベースモデルの
                # model_config から選ばれるため、lm_base_model のみで判定する。
                def _lm_version_group_ui(base):
                    vis = ckpt_indicates_v5(base)
                    return [
                        gr.update(visible=vis),  # 部分焼き込みA
                        gr.update(visible=vis),  # 部分焼き込みB
                        gr.update(visible=vis),  # 焼き込み後部分マージ
                    ]

                lm_ref_a1.click(_lm_rescan_adapters, outputs=[lm_adapter_a1])
                lm_ref_a2.click(_lm_rescan_adapters, outputs=[lm_adapter_a2])
                lm_ref_b1.click(_lm_rescan_adapters, outputs=[lm_adapter_b1])
                lm_ref_b2.click(_lm_rescan_adapters, outputs=[lm_adapter_b2])
                lm_ref_post_base.click(_lm_rescan_ckpts, outputs=[lm_post_base])
                lm_adapter_a1.change(_lm_ver, inputs=[lm_adapter_a1], outputs=[lm_ver_a1])
                lm_adapter_a2.change(_lm_ver, inputs=[lm_adapter_a2], outputs=[lm_ver_a2])
                lm_adapter_b1.change(_lm_ver, inputs=[lm_adapter_b1], outputs=[lm_ver_b1])
                lm_adapter_b2.change(_lm_ver, inputs=[lm_adapter_b2], outputs=[lm_ver_b2])
                lm_base_model.change(
                    _lm_version_group_ui, inputs=[lm_base_model],
                    outputs=[lm_pbake_a_v5_row, lm_pbake_b_v5_row, lm_pg_v5_group],
                )
                lm_refresh_base.click(_lm_rescan_ckpts, outputs=[lm_base_model]).then(
                    _lm_version_group_ui, inputs=[lm_base_model],
                    outputs=[lm_pbake_a_v5_row, lm_pbake_b_v5_row, lm_pg_v5_group],
                )
                lm_post_method.change(
                    _lm_post_method_change, inputs=[lm_post_method],
                    outputs=[lm_post_group, lm_adp_b_group],
                )

                def _run_lm_bake_ui(
                    base_model,
                    adapter_a1, scale_a1, adapter_a2, scale_a2,
                    use_pbake_a, pbake_a_text, pbake_a_spk, pbake_a_diff, pbake_a_io,
                    post_method, post_alpha, post_lam_a, post_lam_b, post_base,
                    adapter_b1, scale_b1, adapter_b2, scale_b2,
                    use_pbake_b, pbake_b_text, pbake_b_spk, pbake_b_diff, pbake_b_io,
                    use_partial,
                    pg_text_m, pg_text_a, pg_text_la, pg_text_lb,
                    pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb,
                    pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb,
                    pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb,
                    output_format, output_dir,
                    # v5 専用グループ（ベースモデルが v5 のときのみ有効。フォーク拡張: v5機能差対照 Phase B）
                    pbake_a_tb, pbake_a_cap, pbake_a_sty, pbake_a_pre, pbake_a_dur,
                    pbake_b_tb, pbake_b_cap, pbake_b_sty, pbake_b_pre, pbake_b_dur,
                    pg_tb_m, pg_tb_a, pg_tb_la, pg_tb_lb,
                    pg_cap_m, pg_cap_a, pg_cap_la, pg_cap_lb,
                    pg_sty_m, pg_sty_a, pg_sty_la, pg_sty_lb,
                    pg_pre_m, pg_pre_a, pg_pre_la, pg_pre_lb,
                    pg_dur_m, pg_dur_a, pg_dur_la, pg_dur_lb,
                ) -> str:
                    def _norm(a, b):
                        t = float(a) + float(b)
                        return (float(a)/t, float(b)/t) if t > 0 else (0.5, 0.5)

                    dirs_a, scales_a = [], []
                    for ad, sc in [(adapter_a1, scale_a1), (adapter_a2, scale_a2)]:
                        if str(ad).strip() not in ("", "（なし）"):
                            dirs_a.append(str(ad).strip()); scales_a.append(float(sc))
                    if not dirs_a:
                        return "❌ アダプタA-1を選択してください。"

                    dirs_b, scales_b = [], []
                    for ad, sc in [(adapter_b1, scale_b1), (adapter_b2, scale_b2)]:
                        if str(ad).strip() not in ("", "（なし）"):
                            dirs_b.append(str(ad).strip()); scales_b.append(float(sc))

                    # グループ表はベースモデルの model_config から選ばれる（lora_merge.py 側規則）。
                    is_v5 = ckpt_indicates_v5(base_model)

                    gb_a = None
                    if use_pbake_a:
                        gb_a = {
                            "text": bool(pbake_a_text), "speaker": bool(pbake_a_spk),
                            "diffusion_core": bool(pbake_a_diff), "io": bool(pbake_a_io),
                        }
                        if is_v5:
                            gb_a.update({
                                "text_backbone": bool(pbake_a_tb), "caption": bool(pbake_a_cap),
                                "style": bool(pbake_a_sty), "prefix": bool(pbake_a_pre),
                                "duration": bool(pbake_a_dur),
                            })
                    gb_b = None
                    if use_pbake_b:
                        gb_b = {
                            "text": bool(pbake_b_text), "speaker": bool(pbake_b_spk),
                            "diffusion_core": bool(pbake_b_diff), "io": bool(pbake_b_io),
                        }
                        if is_v5:
                            gb_b.update({
                                "text_backbone": bool(pbake_b_tb), "caption": bool(pbake_b_cap),
                                "style": bool(pbake_b_sty), "prefix": bool(pbake_b_pre),
                                "duration": bool(pbake_b_dur),
                            })

                    gm = None
                    version_note = ""
                    if use_partial:
                        gm, version_note = build_partial_group_methods(
                            {
                                "text":          (pg_text_m, pg_text_a, pg_text_la, pg_text_lb),
                                "speaker":       (pg_spk_m,  pg_spk_a,  pg_spk_la,  pg_spk_lb),
                                "diffusion_core":(pg_diff_m, pg_diff_a, pg_diff_la, pg_diff_lb),
                                "io":            (pg_io_m,   pg_io_a,   pg_io_la,   pg_io_lb),
                            },
                            {
                                "text_backbone": (pg_tb_m,   pg_tb_a,   pg_tb_la,   pg_tb_lb),
                                "caption":       (pg_cap_m,  pg_cap_a,  pg_cap_la,  pg_cap_lb),
                                "style":         (pg_sty_m,  pg_sty_a,  pg_sty_la,  pg_sty_lb),
                                "prefix":        (pg_pre_m,  pg_pre_a,  pg_pre_la,  pg_pre_lb),
                                "duration":      (pg_dur_m,  pg_dur_a,  pg_dur_la,  pg_dur_lb),
                            },
                            is_v5,
                        )

                    pb_str = str(post_base).strip()
                    pb = None if pb_str in ("", "（省略）") else pb_str
                    lam_a_n, lam_b_n = _norm(post_lam_a, post_lam_b)

                    ok, msg = run_lora_merge(
                        base_path=str(base_model),
                        adapter_dirs_a=dirs_a, adapter_scales_a=scales_a,
                        adapter_dirs_b=dirs_b or None,
                        adapter_scales_b=scales_b or None,
                        post_merge_method=str(post_method),
                        post_alpha=float(post_alpha),
                        post_lambda_a=lam_a_n, post_lambda_b=lam_b_n,
                        post_base_path=pb,
                        use_partial=bool(use_partial), group_methods=gm,
                        use_partial_bake_a=bool(use_pbake_a), group_bake_a=gb_a,
                        use_partial_bake_b=bool(use_pbake_b), group_bake_b=gb_b,
                        output_format="safetensors" if output_format == ".safetensors" else "pt",
                        output_dir=str(output_dir).strip() or None,
                    )
                    # グループ未指定の v5 専用キーはエンジン側で暗黙に既定統合されるため、
                    # 実行ログには GUI 側で明示する（lora_merge.py 側の挙動は変えない）。
                    if ok and version_note:
                        msg = msg + "\n" + version_note
                    return msg

                _lm_inputs = [
                    lm_base_model,
                    lm_adapter_a1, lm_scale_a1, lm_adapter_a2, lm_scale_a2,
                    lm_use_pbake_a, lm_pbake_a_text, lm_pbake_a_spk, lm_pbake_a_diff, lm_pbake_a_io,
                    lm_post_method, lm_post_alpha, lm_post_lam_a, lm_post_lam_b, lm_post_base,
                    lm_adapter_b1, lm_scale_b1, lm_adapter_b2, lm_scale_b2,
                    lm_use_pbake_b, lm_pbake_b_text, lm_pbake_b_spk, lm_pbake_b_diff, lm_pbake_b_io,
                    lm_use_partial,
                    lm_pg_text_m, lm_pg_text_a, lm_pg_text_la, lm_pg_text_lb,
                    lm_pg_spk_m,  lm_pg_spk_a,  lm_pg_spk_la,  lm_pg_spk_lb,
                    lm_pg_diff_m, lm_pg_diff_a, lm_pg_diff_la, lm_pg_diff_lb,
                    lm_pg_io_m,   lm_pg_io_a,   lm_pg_io_la,   lm_pg_io_lb,
                    lm_output_format, lm_output_dir,
                    # v5 専用グループ（末尾追加。既存の並び順は変えない。Phase B）
                    lm_pbake_a_tb, lm_pbake_a_cap, lm_pbake_a_sty, lm_pbake_a_pre, lm_pbake_a_dur,
                    lm_pbake_b_tb, lm_pbake_b_cap, lm_pbake_b_sty, lm_pbake_b_pre, lm_pbake_b_dur,
                    lm_pg_tb_m,  lm_pg_tb_a,  lm_pg_tb_la,  lm_pg_tb_lb,
                    lm_pg_cap_m, lm_pg_cap_a, lm_pg_cap_la, lm_pg_cap_lb,
                    lm_pg_sty_m, lm_pg_sty_a, lm_pg_sty_la, lm_pg_sty_lb,
                    lm_pg_pre_m, lm_pg_pre_a, lm_pg_pre_la, lm_pg_pre_lb,
                    lm_pg_dur_m, lm_pg_dur_a, lm_pg_dur_la, lm_pg_dur_lb,
                ]
                lm_run_btn.click(_run_lm_bake_ui, inputs=_lm_inputs, outputs=[lm_status])
