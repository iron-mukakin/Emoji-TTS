"""merge_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from gui_src.paths import BASE_DIR
from merge import run_merge, scan_checkpoints_for_merge


def _merge_scan() -> list[str]:
    return scan_checkpoints_for_merge()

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
) -> str:
    def _norm(a, b):
        t = float(a) + float(b)
        return (float(a) / t, float(b) / t) if t > 0 else (0.5, 0.5)

    group_methods = None
    if use_partial:
        def _group_cfg(meth, al, la, lb):
            if meth == "task_arithmetic":
                na, nb = _norm(la, lb)
                return {"method": meth, "lambda_a": na, "lambda_b": nb}
            return {"method": meth, "alpha": float(al)}
        group_methods = {
            "text":          _group_cfg(text_method,     text_alpha,     text_lam_a,     text_lam_b),
            "speaker":       _group_cfg(speaker_method,  speaker_alpha,  speaker_lam_a,  speaker_lam_b),
            "diffusion_core":_group_cfg(diffusion_method,diffusion_alpha,diffusion_lam_a,diffusion_lam_b),
            "io":            _group_cfg(io_method,       io_alpha,       io_lam_a,       io_lam_b),
        }

    lora_targets = []
    if lora_grp_text:      lora_targets.append("text")
    if lora_grp_speaker:   lora_targets.append("speaker")
    if lora_grp_diffusion: lora_targets.append("diffusion_core")
    if lora_grp_io:        lora_targets.append("io")

    la_norm, lb_norm = _norm(lambda_a, lambda_b)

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
