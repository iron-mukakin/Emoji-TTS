"""quantize_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from pathlib import Path

from gui_src.merge_tab import _merge_scan
from irodori_tts import model_version
from quantize_checkpoint import default_output_path, quantize_checkpoint


def _quant_scan() -> list[str]:
    """checkpoints/ 配下の推論用 .safetensors を列挙（モデル量子化タブ用）。"""
    return [p for p in _merge_scan() if p.lower().endswith(".safetensors")]

def _run_quantize_ui(
    input_ckpt,
    quantization,
    profile,
    int4_group_size,
    device,
    output_dir,
    force,
) -> str:
    if not str(input_ckpt).strip():
        return "エラー: 量子化対象の .safetensors ファイルを選択してください。"
    p = Path(str(input_ckpt).strip())
    if not p.is_file():
        return f"エラー: ファイルが見つかりません: {p}"

    try:
        out_path = None
        out_dir = str(output_dir).strip()
        if out_dir:
            out_path = str(Path(out_dir) / default_output_path(p, str(quantization)).name)
        report = quantize_checkpoint(
            str(p),
            output_path=out_path,
            quantization=str(quantization),
            profile=str(profile),
            int4_group_size=int(int4_group_size),
            device=str(device),
            force=bool(force),
        )
    except Exception as e:
        return f"量子化失敗: {e}"

    # フォーク拡張（v5対応 5/6）: 世代はレポートに含まれる（v5=上流コア / v1〜v4=legacy_v4 経路）
    generation = str(report.get("generation") or "")
    try:
        version_label = model_version.version_info(generation).label
    except ValueError:
        version_label = generation or "unknown"
    route_note = "v5コア（上流経路）" if generation == "v5" else "legacy_v4（v1〜v4旧経路）"

    lines = [
        "✅ 量子化が完了しました。出力は推論タブでそのまま選択できます。",
        f"モデル世代: {version_label} / 量子化経路: {route_note}",
        f"入力: {report['input_path']}",
        f"保存: {report['output_path']}",
        f"量子化方式: {report['quantization']}",
        f"量子化範囲: {report['profile']}",
        f"量子化されたLinearモジュール数: {report['quantized_modules']:,}",
        f"保存テンソルサイズ: {report['tensor_bytes'] / (1024 ** 3):.2f} GiB",
    ]
    if report["tokenizer_dir"]:
        lines.append(f"トークナイザ: 出力先にコピーしました ({report['tokenizer_dir']})")
    return "\n".join(lines)
