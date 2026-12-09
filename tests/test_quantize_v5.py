"""量子化系の v5 対応（v5対応 5/6）の単体テスト（フォーク拡張）。

ルートの quantize_checkpoint.py がヘッダの config_json から世代を判別して
v5=上流コア経路 / v1〜v4=legacy_v4 経路へ振り分けること、と
tiny v5 モデルの実量子化→推論読み込み（torchao int8、CPU）の往復をオフラインで検証する。
v1〜v4 へのディスパッチ自体は legacy 関数のインターセプトで確認する
（旧経路の内部挙動は legacy 側の既存動作そのままで、このテストでは変えない）。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

import quantize_checkpoint as root_quantize
from irodori_tts.checkpoint import build_model, load_checkpoint, read_safetensors_metadata
from irodori_tts.quantization import (
    is_torchao_quantized_state_dict,
    parse_quantization_metadata,
)
from tests.support import roundtrip_checkpoint, tiny_model


class GenerationDetectionTests(unittest.TestCase):
    """ヘッダの config_json からの世代判定（ディスパッチの要）。"""

    def test_v5_config_detected(self):
        # v5 の config だけに prefix_dim がある。
        meta = {"config_json": json.dumps({"prefix_dim": 64, "latent_dim": 32})}
        self.assertEqual(root_quantize._checkpoint_generation(meta), "v5")

    def test_v4_config_detected(self):
        meta = {
            "config_json": json.dumps({"latent_dim": 32, "text_encoder_type": "pretrained"})
        }
        self.assertEqual(root_quantize._checkpoint_generation(meta), "v4")

    def test_unclassifiable_metadata_returns_none(self):
        self.assertIsNone(root_quantize._checkpoint_generation({}))
        self.assertIsNone(root_quantize._checkpoint_generation({"config_json": "not-json"}))
        self.assertIsNone(
            root_quantize._checkpoint_generation({"config_json": json.dumps([1, 2])})
        )


class LegacyDispatchTests(unittest.TestCase):
    """v1〜v4 入力は legacy_v4 の旧量子化関数へそのまま委譲される。"""

    def test_v4_input_delegates_to_legacy_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "v4_model.safetensors"
            save_file(
                {"dummy": torch.zeros(1)},
                str(src),
                metadata={
                    "config_json": json.dumps(
                        {"latent_dim": 32, "text_encoder_type": "pretrained"}
                    )
                },
            )
            out = Path(tmp) / "v4_model.int8.safetensors"
            fake = mock.Mock(return_value={"input_path": str(src)})
            with mock.patch(
                "irodori_tts.legacy_v4.quantize_checkpoint.quantize_checkpoint", fake
            ):
                report = root_quantize.quantize_checkpoint(
                    str(src), output_path=str(out), device="cpu"
                )
            fake.assert_called_once()
            args, kwargs = fake.call_args
            self.assertEqual(Path(args[0]), src)  # 入力パスは解決済みのものをそのまま渡す
            self.assertEqual(Path(kwargs["output_path"]), out)
            self.assertEqual(kwargs["quantization"], "int8-weight-only")
            self.assertEqual(kwargs["profile"], "core")
            self.assertEqual(report["generation"], "v4")

    def test_v4_already_quantized_is_rejected_before_dispatch(self):
        # 量子化済みメタデータを持つ入力は、世代判定・委譲の前に拒否される（上流と同じ順序）。
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "v4_quantized.safetensors"
            payload = json.dumps(
                {
                    "format_version": 1,
                    "backend": "torchao",
                    "quantization_type": "int8_weight_only",
                }
            )
            save_file(
                {"dummy": torch.zeros(1)},
                str(src),
                metadata={
                    "config_json": json.dumps(
                        {"latent_dim": 32, "text_encoder_type": "pretrained"}
                    ),
                    "irodori_quantization_json": payload,
                },
            )
            fake = mock.Mock()
            with mock.patch(
                "irodori_tts.legacy_v4.quantize_checkpoint.quantize_checkpoint", fake
            ):
                with self.assertRaisesRegex(ValueError, "already quantized"):
                    root_quantize.quantize_checkpoint(
                        str(src), output_path=str(Path(tmp) / "out.safetensors")
                    )
            fake.assert_not_called()


class V5QuantizationRoundTripTests(unittest.TestCase):
    """tiny v5 モデルの量子化 → 量子化済みファイルの推論読み込み（CPU・int8）。"""

    def _export_v5_safetensors(self, root: Path) -> Path:
        """v5 推論用 .safetensors を書く（tests/support の往復ヘルパと同じ経路）。"""
        path = root / "model.safetensors"
        roundtrip_checkpoint(tiny_model(), path)
        return path

    def test_quantize_then_inference_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self._export_v5_safetensors(root)
            report = root_quantize.quantize_checkpoint(
                str(src), quantization="int8-weight-only", profile="core", device="cpu"
            )

            # ── 実行報告（UI が表示する内容） ──
            self.assertEqual(report["generation"], "v5")
            self.assertEqual(report["quantization"], "int8-weight-only")
            self.assertEqual(report["profile"], "core")
            self.assertGreater(report["quantized_modules"], 0)
            self.assertTrue(Path(report["output_path"]).is_file())

            # ── 推論と同じ読み込み経路で復元できること ──
            loaded = load_checkpoint(report["output_path"])
            self.assertTrue(is_torchao_quantized_state_dict(loaded.state))
            build_model(loaded)  # 量子化済みでも推論と同じ build_model が通る

            # ── ヘッダ: 量子化記述があり、config は元のまま（再量子化は拒否） ──
            metadata = read_safetensors_metadata(report["output_path"])
            description = parse_quantization_metadata(metadata)
            self.assertIsNotNone(description)
            self.assertEqual(description["quantization_type"], "int8_weight_only")
            self.assertEqual(description["profile"], "core")
            self.assertEqual(root_quantize._checkpoint_generation(metadata), "v5")
            with self.assertRaisesRegex(ValueError, "already quantized"):
                root_quantize.quantize_checkpoint(
                    report["output_path"],
                    output_path=str(root / "again.safetensors"),
                    device="cpu",
                )


if __name__ == "__main__":
    unittest.main()
