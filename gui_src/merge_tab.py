"""merge_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from gui_src.paths import BASE_DIR
from merge import run_merge, scan_checkpoints_for_merge


def _merge_scan() -> list[str]:
    return scan_checkpoints_for_merge()


# ── v5 専用グループの露出（フォーク拡張: v5機能差対照 Phase B）────────────────
# マージ系 UI の部分マージ欄は、選択 ckpt / アダプタの版数で共通4群
# （text/speaker/diffusion_core/io）に v5 専用群（merge.py LAYER_GROUPS_V5 の
# 残り: text_backbone/caption/style/prefix/duration）を追加表示する。
# v5 専用群を「（未指定 → 既定）」にすると group_methods へ入れず、
# マージエンジン側の既定（weighted_average α=0.5 / 非対象キーはベース維持）に
# 委ねる。エンジン（merge.py / lora_merge.py）の挙動は変えない。

V5_METHOD_UNSPECIFIED = "（未指定 → 既定）"


def v5_only_group_names() -> list[str]:
    """v5 専用グループ名の一覧（merge.py のグループ表が単一の定義源）。"""
    from merge import LAYER_GROUPS, LAYER_GROUPS_V5

    return [g for g in LAYER_GROUPS_V5 if g not in LAYER_GROUPS]


def ckpt_indicates_v5(path: str) -> bool:
    """チェックポイントのヘッダを軽量に読み、v5 世代なら True（判定不能は False）。
    モデル本体はロードしない（推論タブ Phase A と同じ軽量先読みの流用）。"""
    if not path:
        return False
    from gui_src.runtime import _peek_model_version_from_checkpoint

    try:
        return _peek_model_version_from_checkpoint(str(path)) == "v5"
    except Exception:
        return False


def adapter_indicates_v5(path: str) -> bool:
    """LoRAアダプタフォルダの v5 世代判定（lora_merge.peek_adapter_version 利用）。"""
    if not path:
        return False
    from lora_merge import peek_adapter_version

    try:
        return peek_adapter_version(str(path)) == "v5"
    except Exception:
        return False


def merge_inputs_indicate_v5(*paths) -> bool:
    """選択中のチェックポイントのいずれかが v5 なら True。"""
    return any(ckpt_indicates_v5(p) for p in paths if p)


def _norm_pair(a, b) -> tuple[float, float]:
    t = float(a) + float(b)
    return (float(a) / t, float(b) / t) if t > 0 else (0.5, 0.5)


def _group_cfg_from_values(method, alpha, lam_a, lam_b) -> dict:
    if str(method) == "task_arithmetic":
        na, nb = _norm_pair(lam_a, lam_b)
        return {"method": "task_arithmetic", "lambda_a": na, "lambda_b": nb}
    return {"method": str(method), "alpha": float(alpha)}


def build_partial_group_methods(
    common_specs: dict[str, tuple],
    v5_specs: dict[str, tuple],
    is_v5: bool,
) -> tuple[dict[str, dict] | None, str]:
    """部分マージの group_methods を GUI 値から構築する（3つのマージ UI 共通）。

    common_specs: 共通4群の {group: (method, alpha, lambda_a, lambda_b)}。
        従来通り全て辞書へ含める（レガシー ckpt ではこの4群のみで不変）。
    v5_specs: v5専用群の同形式 dict。is_v5 のときだけ走査する。
        手法が V5_METHOD_UNSPECIFIED の群は辞書へ入れずエンジン既定へ委ね、
        その一覧を実行ログ用の注記として返す。
    戻り値: (group_methods | None, 注記文字列)
    """
    if not common_specs and not (is_v5 and v5_specs):
        return None, ""
    group_methods = {
        name: _group_cfg_from_values(*vals) for name, vals in common_specs.items()
    }
    unspecified: list[str] = []
    if is_v5:
        for name in v5_only_group_names():
            vals = v5_specs.get(name)
            if vals is None:
                continue  # UI に欄が無い新しい群はエンジン既定へ委ねる
            if str(vals[0]) in ("", V5_METHOD_UNSPECIFIED):
                unspecified.append(name)
            else:
                group_methods[name] = _group_cfg_from_values(*vals)
    note = ""
    if unspecified:
        note = (
            "ℹ️ グループ未指定のため既定動作: " + "、".join(unspecified)
            + "（エンジン既定の weighted_average α=0.5 で統合されます）"
        )
    return group_methods, note


def build_lora_target_groups(
    common_checked: dict[str, bool],
    v5_checked: dict[str, bool],
    is_v5: bool,
) -> list[str]:
    """LoRA的差分注入の対象グループ一覧（v5時のみ v5専用群を追加）。"""
    targets = [g for g, on in common_checked.items() if on]
    if is_v5:
        targets += [g for g, on in v5_checked.items() if on]
    return targets


def _run_merge_ui(
    path_a, path_b,
    method,
    alpha,
    lambda_a, lambda_b,
    base_path_ta,
    use_partial,
    text_method, text_alpha, text_lam_a, text_lam_b,
    speaker_method, speaker_alpha, speaker_lam_a, speaker_lam_b,
    diffusion_method, diffusion_alpha, diffusion_lam_a, diffusion_lam_b,
    io_method, io_alpha, io_lam_a, io_lam_b,
    use_lora,
    lora_base, lora_donor, lora_scale,
    lora_grp_text, lora_grp_speaker, lora_grp_diffusion, lora_grp_io,
    output_format,
    output_dir,
    # v5 専用グループ（v5モデル選択時のみ有効。フォーク拡張: v5機能差対照 Phase B）
    pg_tb_m, pg_tb_a, pg_tb_la, pg_tb_lb,
    pg_cap_m, pg_cap_a, pg_cap_la, pg_cap_lb,
    pg_sty_m, pg_sty_a, pg_sty_la, pg_sty_lb,
    pg_pre_m, pg_pre_a, pg_pre_la, pg_pre_lb,
    pg_dur_m, pg_dur_a, pg_dur_la, pg_dur_lb,
    lora_grp_tb, lora_grp_cap, lora_grp_sty, lora_grp_pre, lora_grp_dur,
) -> str:
    group_methods = None
    version_note = ""
    if use_partial:
        group_methods, version_note = build_partial_group_methods(
            {
                "text":          (text_method,      text_alpha,      text_lam_a,      text_lam_b),
                "speaker":       (speaker_method,   speaker_alpha,   speaker_lam_a,   speaker_lam_b),
                "diffusion_core":(diffusion_method, diffusion_alpha, diffusion_lam_a, diffusion_lam_b),
                "io":            (io_method,        io_alpha,        io_lam_a,        io_lam_b),
            },
            {
                "text_backbone": (pg_tb_m,   pg_tb_a,   pg_tb_la,   pg_tb_lb),
                "caption":       (pg_cap_m,  pg_cap_a,  pg_cap_la,  pg_cap_lb),
                "style":         (pg_sty_m,  pg_sty_a,  pg_sty_la,  pg_sty_lb),
                "prefix":        (pg_pre_m,  pg_pre_a,  pg_pre_la,  pg_pre_lb),
                "duration":      (pg_dur_m,  pg_dur_a,  pg_dur_la,  pg_dur_lb),
            },
            merge_inputs_indicate_v5(path_a, path_b),
        )

    lora_targets = build_lora_target_groups(
        {
            "text":          lora_grp_text,
            "speaker":       lora_grp_speaker,
            "diffusion_core":lora_grp_diffusion,
            "io":            lora_grp_io,
        },
        {
            "text_backbone": lora_grp_tb,
            "caption":       lora_grp_cap,
            "style":         lora_grp_sty,
            "prefix":        lora_grp_pre,
            "duration":      lora_grp_dur,
        },
        merge_inputs_indicate_v5(lora_base, lora_donor),
    )

    la_norm, lb_norm = _norm_pair(lambda_a, lambda_b)

    success, message = run_merge(
        path_a=str(path_a),
        path_b=str(path_b),
        method=str(method),
        alpha=float(alpha),
        lambda_a=la_norm,
        lambda_b=lb_norm,
        base_path=str(base_path_ta) if base_path_ta else None,
        use_partial=bool(use_partial),
        group_methods=group_methods,
        use_lora_inject=bool(use_lora),
        lora_base_path=str(lora_base) if lora_base else None,
        lora_donor_path=str(lora_donor) if lora_donor else None,
        lora_scale=float(lora_scale),
        lora_target_groups=lora_targets if lora_targets else None,
        output_format="safetensors" if output_format == ".safetensors" else "pt",
        output_dir=str(output_dir) if output_dir else None,
    )
    # グループ未指定の v5 専用キーはエンジン側で暗黙に既定統合されるため、
    # 実行ログには GUI 側で明示する（merge.py 側の挙動は変えない。Phase B）。
    if success and version_note:
        message = message + "\n" + version_note
    return message

def _run_convert(input_pt: str) -> str:
    if not str(input_pt).strip():
        return "エラー: 変換対象の .pt ファイルを選択してください。"
    p = Path(input_pt)
    if not p.is_file():
        return f"エラー: ファイルが見つかりません: {p}"
    cmd = f"{sys.executable} {BASE_DIR / 'convert_checkpoint_to_safetensors.py'} {p}"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        out = result.stdout + result.stderr
        if result.returncode == 0:
            safetensors_path = p.with_suffix(".safetensors")
            return f"変換完了: {safetensors_path}\n\n{out}"
        else:
            return f"変換失敗 (returncode={result.returncode}):\n{out}"
    except subprocess.TimeoutExpired:
        return "エラー: タイムアウト (300秒超過)"
    except Exception as e:
        return f"エラー: {e}"
