#!/usr/bin/env python3
"""Quantize the weights of an exported checkpoint with torchao and write them as a new
exported checkpoint, which inference loads like any other.

フォーク拡張（v5対応 5/6）: 入力が v1〜v4 世代の推論用 .safetensors（config_json に
prefix_dim が無い）の場合は ``irodori_tts/legacy_v4/quantize_checkpoint.py`` の
旧量子化経路へ振り向ける。v5 の変換処理は上流原版のまま。
変換本体は CLI と Gradio 量子化タブの両方から呼ぶため ``quantize_checkpoint()``
として関数化している（上流は main() 内のインライン処理。報告内容は同じ）。

【使い方（CLI）】
    uv run python quantize_checkpoint.py <input.safetensors> \
        [--output <out.safetensors>] [--quantization int8-weight-only] \
        [--profile core] [--int4-group-size 128] [--device auto] [--force]

v1〜v4 の入力でもこの入口を使う（旧CLI ``python -m irodori_tts.legacy_v4.quantize_checkpoint``
も従来どおり動作する）。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from irodori_tts import model_version  # フォーク拡張: 世代判定用（上流には無い）
from irodori_tts.checkpoint import (
    build_model,
    find_bundled_tokenizer,
    load_exported_checkpoint,
    read_safetensors_metadata,
)
from irodori_tts.quantization import (
    DEFAULT_INT4_GROUP_SIZE,
    INT4_GROUP_SIZES,
    QUANTIZATION_CLI_CHOICES,
    QUANTIZATION_PROFILES,
    flatten_quantized_state_dict,
    normalize_quantization_type,
    parse_quantization_metadata,
    quantization_cli_name,
    quantize_model,
)

__all__ = [
    "default_output_path",
    "quantize_checkpoint",
    "parse_args",
    "main",
]


def _default_output_path(input_path: Path, quantization: str) -> Path:
    suffix = quantization_cli_name(quantization)
    return input_path.with_name(f"{input_path.stem}.{suffix}.safetensors")


# フォーク拡張: Gradio 量子化タブが既定ファイル名の表示用に参照する（上の _default_output_path と同一）。
default_output_path = _default_output_path


def _resolve_device(raw: str) -> torch.device:
    normalized = str(raw).strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            if torch.xpu.is_available():
                return torch.device("xpu")
        except AttributeError:
            pass
        return torch.device("cpu")
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False.")
    if device.type not in {"cpu", "cuda", "xpu"}:
        raise ValueError("Quantization device must be one of: auto, cpu, cuda, xpu.")
    return device


def _copy_bundled_tokenizer(input_path: Path, output_path: Path) -> Path | None:
    source = find_bundled_tokenizer(input_path, search_parent_dir=False)
    if source is None:
        return None
    destination = output_path.parent / "tokenizer"
    if source.resolve() != destination.resolve():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    return destination


# ────────────────────────────── フォーク拡張（v5対応 5/6）: 世代判定と変換本体関数 ──────────────────────────────


def _checkpoint_generation(source_metadata: dict[str, str]) -> str | None:
    """チェックポイントヘッダの config_json からモデル世代（v1〜v5）を判定する。
    判定できない場合は None（呼び出し側は v5 経路で読み、読み側が v5 config を強制する）。"""
    raw = source_metadata.get("config_json")
    if not raw:
        return None
    try:
        config = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(config, dict):
        return None
    info = model_version.classify_model_version(config)
    return info.key if info is not None else None


def quantize_checkpoint(
    input_path: str | Path,
    *,
    output_path: str | Path | None = None,
    quantization: str = "int8-weight-only",
    profile: str = "core",
    int4_group_size: int = DEFAULT_INT4_GROUP_SIZE,
    device: str = "auto",
    force: bool = False,
) -> dict:
    """推論用 .safetensors を torchao 量子化チェックポイントへ変換する。

    v5 チェックポイントは上流コア（irodori_tts.checkpoint / quantization）で量子化し、
    v1〜v4 は legacy_v4 の旧量子化経路へ振り向ける（世代はヘッダの config_json から判定）。
    戻り値は実行報告の dict（CLI・GUI 双方の表示に使用。"generation" はフォーク拡張のキー）。
    失敗時は FileNotFoundError / ValueError / FileExistsError 等を送出する。
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {input_path}")
    if input_path.suffix.lower() != ".safetensors":
        raise ValueError(
            "Quantization requires an inference .safetensors checkpoint. Convert training or "
            "LoRA checkpoints with convert_checkpoint_to_safetensors.py first."
        )

    output_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else _default_output_path(input_path, quantization)
    )
    if output_path.suffix.lower() != ".safetensors":
        raise ValueError(f"Output must use .safetensors suffix: {output_path}")
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")
    if output_path.exists() and not bool(force):
        raise FileExistsError(f"Output already exists: {output_path} (use --force to overwrite)")

    source_metadata = read_safetensors_metadata(input_path)
    if parse_quantization_metadata(source_metadata) is not None:
        raise ValueError(f"Input checkpoint is already quantized: {input_path}")

    generation = _checkpoint_generation(source_metadata)
    if generation is not None and generation != "v5":
        # ── v1〜v4 入力は legacy_v4 の旧量子化経路（旧動作そのまま） ──
        from irodori_tts.legacy_v4.quantize_checkpoint import (
            quantize_checkpoint as quantize_legacy_checkpoint,
        )
        report = quantize_legacy_checkpoint(
            input_path,
            output_path=output_path,
            quantization=quantization,
            profile=profile,
            int4_group_size=int4_group_size,
            device=device,
            force=force,
        )
        report["generation"] = generation
        return report

    model = build_model(load_exported_checkpoint(input_path))

    compute_device = _resolve_device(device)
    compute_dtype = torch.bfloat16
    model = model.eval().to(device=compute_device, dtype=compute_dtype)
    quantization_type = normalize_quantization_type(quantization)
    selected_modules = quantize_model(
        model,
        quantization_type=quantization_type,
        profile=profile,
        int4_group_size=int4_group_size,
    )
    model = model.to(device="cpu")

    flattened_state, metadata = flatten_quantized_state_dict(
        model.state_dict(),
        base_metadata=source_metadata,
        quantization_type=quantization_type,
        profile=profile,
        compute_dtype=compute_dtype,
        quantized_modules=len(selected_modules),
        int4_group_size=int4_group_size,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(flattened_state, str(output_path), metadata=metadata)
    tokenizer_dir = _copy_bundled_tokenizer(input_path, output_path)

    tensor_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in flattened_state.values()
    )
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "quantization": quantization_cli_name(quantization_type),
        "profile": str(profile),
        "int4_group_size": int(int4_group_size),
        "quantized_modules": len(selected_modules),
        "tensor_bytes": int(tensor_bytes),
        "tokenizer_dir": str(tokenizer_dir) if tokenizer_dir is not None else None,
        "generation": "v5",  # load_exported_checkpoint が v5 config を強制するため v5 確定
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an Irodori inference safetensors checkpoint with torchao.",
        allow_abbrev=False,
    )
    parser.add_argument("input_checkpoint", help="Source Irodori .safetensors checkpoint.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output .safetensors path (default: <input>.<quantization>.safetensors).",
    )
    parser.add_argument(
        "--quantization",
        choices=QUANTIZATION_CLI_CHOICES,
        default="int8-weight-only",
        help="Weight/activation quantization scheme (default: int8-weight-only).",
    )
    parser.add_argument(
        "--profile",
        choices=QUANTIZATION_PROFILES,
        default="core",
        help=(
            "'core' quantizes transformer attention/MLP weights while preserving projectors, "
            "AdaLN, and duration prediction in BF16; 'all-linear' quantizes every compatible "
            "Linear."
        ),
    )
    parser.add_argument(
        "--int4-group-size",
        type=int,
        choices=INT4_GROUP_SIZES,
        default=DEFAULT_INT4_GROUP_SIZE,
        help="Group size for int4-weight-only (default: 128).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Temporary conversion device: auto, cpu, cuda, or xpu (default: auto).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # フォーク拡張: 変換本体は quantize_checkpoint()（報告内容は上流 main() と同じ）。
    report = quantize_checkpoint(
        args.input_checkpoint,
        output_path=args.output,
        quantization=args.quantization,
        profile=args.profile,
        int4_group_size=args.int4_group_size,
        device=args.device,
        force=args.force,
    )
    print(f"Input: {report['input_path']}")
    print(f"Saved: {report['output_path']}")
    print(f"Quantization: {report['quantization']}")
    if report["quantization"] == "int4-weight-only":
        print(f"INT4 group size: {report['int4_group_size']}")
    print(f"Profile: {report['profile']}")
    print(f"Quantized Linear modules: {report['quantized_modules']:,}")
    print(f"Stored tensor bytes: {report['tensor_bytes'] / (1024**3):.2f} GiB")
    if report["tokenizer_dir"] is not None:
        print(f"Tokenizer: {report['tokenizer_dir']}")


if __name__ == "__main__":
    main()
