"""マージ・変換系の v5 対応（v5対応 4/6）の単体テスト（フォーク拡張）。

merge.py のグループ表選択（v1〜v4 既定 / v5 設定・キーからの切替）と、
lora_merge.py のアダプタ世代判定（v5 の推定、世代違いの拒否）をオフラインで検証する。
v1〜v4 の挙動が既定のまま変わっていないことも同時に確認する。
変換スクリプト自体の往復（.pt → safetensors → 推論）は tests/test_training_v5_e2e.py が担う。
"""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

import lora_merge
import merge
from tests.support import tiny_config, v41_config


def _make_adapter(dir: Path, keys: dict[str, tuple[int, ...]], model_config=None) -> Path:
    """アダプタフォルダの見立てを作る（adapter_model.safetensors + 任意で trainer_state.pt）。"""
    dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: torch.zeros(shape) for name, shape in keys.items()},
        str(dir / "adapter_model.safetensors"),
    )
    if model_config is not None:
        torch.save({"model_config": model_config}, dir / "trainer_state.pt")
    return dir


V5_ADAPTER_KEYS = {
    "base_model.model.blocks.0.attention.wk_voice.lora_A.weight": (2, 4),
    "base_model.model.prefix_encoder.proj.lora_B.weight": (4, 2),
}
V4_ADAPTER_KEYS = {
    "base_model.model.blocks.0.attention.wq.lora_A.weight": (2, 4),
    "base_model.model.text_encoder.blocks.0.attention.wq.lora_B.weight": (4, 2),
}


class MergeGroupTableTests(unittest.TestCase):
    """merge.py の部分マージ グループ表の世代選択。"""

    def setUp(self):
        merge.configure_merge_groups({})

    def tearDown(self):
        merge.configure_merge_groups({})

    def test_default_table_is_v4(self):
        # 既定（v1〜v4）のグループと代表的なキー割り当ては従来通りのまま。
        self.assertEqual(list(merge.active_layer_groups()), list(merge.LAYER_GROUPS))
        self.assertEqual(
            merge._key_group("text_encoder.blocks.0.attention.wq.weight"), "text"
        )
        self.assertEqual(merge._key_group("blocks.0.attention.wk_text.weight"), "text")
        self.assertEqual(merge._key_group("blocks.0.attention.wk_speaker.weight"), "speaker")
        self.assertEqual(merge._key_group("blocks.0.attention.wq.weight"), "diffusion_core")
        self.assertEqual(merge._key_group("in_proj.weight"), "io")

    def test_v5_config_selects_v5_table(self):
        self.assertTrue(merge.configure_merge_groups(asdict(tiny_config())))
        self.assertEqual(list(merge.active_layer_groups()), list(merge.LAYER_GROUPS_V5))
        expected = {
            "pretrained_text_backbone.backbone.layers.0.attn.q_proj.weight": "text_backbone",
            "caption_encoder.projector.weight": "caption",
            "style_encoder.projector.weight": "style",
            "prefix_encoder.input_proj.weight": "prefix",
            "prefix_norm.weight": "prefix",
            "duration_predictor.proj.weight": "duration",
            "blocks.0.attention.wk_voice.weight": "caption",
            "blocks.0.attention.wk_style.weight": "style",
            "blocks.0.attention.wk_latent.weight": "prefix",
            "blocks.0.attention.wq.weight": "diffusion_core",
            "delta_cond_module.0.weight": "diffusion_core",
            "in_proj.weight": "io",
            "out_proj.weight": "io",
            "speaker_encoder.blocks.0.attention.wq.weight": "speaker",
        }
        for key, group in expected.items():
            self.assertEqual(merge._key_group(key), group, key)

    def test_reset_restores_v4_table(self):
        merge.configure_merge_groups(asdict(tiny_config()))
        merge.configure_merge_groups({})
        self.assertEqual(list(merge.active_layer_groups()), list(merge.LAYER_GROUPS))
        self.assertEqual(merge._key_group("blocks.0.attention.wk_text.weight"), "text")

    def test_select_from_adapter_keys(self):
        # 設定を読めない场合（アダプタのみ）はキー列から表を選ぶ。
        self.assertTrue(merge.configure_merge_groups_from_keys(list(V5_ADAPTER_KEYS)))
        self.assertIn("caption", merge.active_layer_groups())
        self.assertFalse(merge.configure_merge_groups_from_keys(list(V4_ADAPTER_KEYS)))
        self.assertEqual(list(merge.active_layer_groups()), list(merge.LAYER_GROUPS))

    def test_state_key_markers(self):
        self.assertTrue(merge.state_keys_indicate_v5(V5_ADAPTER_KEYS))
        self.assertFalse(merge.state_keys_indicate_v5(V4_ADAPTER_KEYS))


class LoraAdapterVersionTests(unittest.TestCase):
    """lora_merge.py のアダプタ世代判定と世代違いの拒否。"""

    def setUp(self):
        merge.configure_merge_groups({})
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        merge.configure_merge_groups({})
        self._tmp.cleanup()

    def test_v5_adapter_from_trainer_state(self):
        adapter = _make_adapter(
            self.root / "lora_checkpoint_0000001_full", V5_ADAPTER_KEYS, asdict(tiny_config())
        )
        self.assertIs(lora_merge._adapter_is_v5(adapter), True)
        self.assertEqual(lora_merge._infer_adapter_version(adapter), "v5")

    def test_v5_adapter_from_keys_only(self):
        # trainer_state.pt が無い古い / 不完全なアダプタでも v5 固有キーで v5 を断定できる。
        adapter = _make_adapter(self.root / "adapter_keys", V5_ADAPTER_KEYS)
        self.assertIs(lora_merge._adapter_is_v5(adapter), True)
        self.assertEqual(lora_merge._infer_adapter_version(adapter), "v5")

    def test_v4_adapter_not_v5(self):
        adapter = _make_adapter(
            self.root / "legacy_full", V4_ADAPTER_KEYS, v41_config()
        )
        self.assertIs(lora_merge._adapter_is_v5(adapter), False)
        self.assertNotEqual(lora_merge._infer_adapter_version(adapter), "v5")

    def test_ema_dir_finds_full_trainer_state(self):
        # 保存契約: _full に trainer_state.pt。_ema 側のキーは共通名でも世代を断定しない。
        full = _make_adapter(
            self.root / "lora_checkpoint_0000001_full", V4_ADAPTER_KEYS, asdict(tiny_config())
        )
        ema = _make_adapter(self.root / "lora_checkpoint_0000001_ema", V4_ADAPTER_KEYS)
        self.assertIs(lora_merge._adapter_is_v5(full), True)
        self.assertIs(lora_merge._adapter_is_v5(ema), True)
        self.assertEqual(lora_merge._infer_adapter_version(ema), "v5")

    def test_mutual_rejects_generation_mismatch(self):
        v5 = _make_adapter(self.root / "a_v5", V5_ADAPTER_KEYS, asdict(tiny_config()))
        v4 = _make_adapter(self.root / "b_v4", V4_ADAPTER_KEYS, v41_config())
        for first, second, la, lb in ((v5, v4, "アダプタA", "アダプタB"), (v4, v5, "アダプタA", "アダプタB")):
            ok, err = lora_merge._validate_adapters_mutual(first, second, la, lb)
            self.assertFalse(ok)
            self.assertIn("v5 アダプタと v1〜v4 アダプタはマージできません", err)
        # 同一世代（v5 同士）はこの拒否にかからない。
        both = _make_adapter(
            self.root / "c_v5", V5_ADAPTER_KEYS, asdict(tiny_config())
        )
        ok, err = lora_merge._validate_adapters_mutual(v5, both)
        self.assertTrue(ok, err)

    def test_adapter_vs_base_generation_mismatch(self):
        v5 = _make_adapter(self.root / "a_v5", V5_ADAPTER_KEYS, asdict(tiny_config()))
        v4 = _make_adapter(self.root / "b_v4", V4_ADAPTER_KEYS, v41_config())
        v5_cfg = asdict(tiny_config())
        v4_cfg = v41_config()

        ok, err = lora_merge._validate_adapter_vs_base(v5, v4_cfg)
        self.assertFalse(ok)
        self.assertIn("v5 アダプタは v5 ベースモデルと組み合わせてください", err)

        ok, err = lora_merge._validate_adapter_vs_base(v4, v5_cfg)
        self.assertFalse(ok)
        self.assertIn("v5 アダプタは v5 ベースモデルと組み合わせてください", err)

    def test_run_lora_lora_merge_rejects_generation_mismatch(self):
        v5 = _make_adapter(self.root / "a_v5", V5_ADAPTER_KEYS, asdict(tiny_config()))
        v4 = _make_adapter(self.root / "b_v4", V4_ADAPTER_KEYS, v41_config())
        ok, message = lora_merge.run_lora_lora_merge(
            adapter_dir_a=str(v5),
            adapter_dir_b=str(v4),
            method="weighted_average",
            alpha=0.5,
            output_dir=str(self.root / "out"),
        )
        self.assertFalse(ok)
        self.assertIn("v5 アダプタと v1〜v4 アダプタはマージできません", message)

    def test_version_label(self):
        self.assertEqual(lora_merge._version_label(asdict(tiny_config())), "v5")
        self.assertNotEqual(lora_merge._version_label(v41_config()), "v5")


if __name__ == "__main__":
    unittest.main()
