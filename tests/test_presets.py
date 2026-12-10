"""configs/ 直下の現行プリセット一式のオフライン検証ガード。

- 全プリセットが YAML として読めること（ルートの _train_tmp.yaml は除く）。
- v5 学習プリセットが上流 v5 設定機構（load_config_yaml + dataclass マージ +
  validate_run_config）で無エラーに通ること。
- LoRAタブ用プリセット（lora_*.yaml）が GUI の書き出す全キーを含むこと
  （キーは _lora_config_from_ui の出力から導出し、実装側の改名を検出する）。
- 世代プリセットの分類は tests/test_train_dispatch.py で検証済み（这里是ら参照）。
"""

import unittest
from pathlib import Path

import yaml

from gui_src import lora_tab as _lora_tab
from gui_src import paths as _gui_paths
from irodori_tts import model_version
from irodori_tts.config import (
    ModelConfig,
    SamplingConfig,
    TrainConfig,
    load_config_yaml,
    merge_dataclass_overrides,
)
from irodori_tts.training.cli import RunConfig
from irodori_tts.training.config_checks import validate_run_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SKIP_NAMES = {"_train_tmp.yaml"}


def _lora_required_keys() -> set[str]:
    data = _lora_tab._lora_config_from_ui(
        "base", "mani", "out", "run",
        16, 32.0, 0.05, "auto",
        "EMAのみ", "sdpa",
        False, 3, 0.01,
        True, 0.9999,
        False, "",
        4, 1, 1e-4, "adamw",
        "none", 0,
        1000, 100, 10,
        0.0, 100,
        False, "", "",
        0,
    )
    return set(data["lora"])


class PresetFilesTests(unittest.TestCase):
    def root_presets(self) -> list[Path]:
        return sorted(
            p for p in CONFIGS.glob("*.yaml") if p.name not in SKIP_NAMES
        )

    def test_all_root_presets_parse_as_yaml_dicts(self):
        presets = self.root_presets()
        self.assertGreaterEqual(len(presets), 15, msg="プリセットが一覧化されていない")
        for path in presets:
            with self.subTest(preset=path.name):
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertIsInstance(data, dict)

    def test_v5_train_presets_pass_upstream_validation(self):
        checked = 0
        for path in self.root_presets():
            if not path.name.startswith("train_v5_"):
                continue
            with self.subTest(preset=path.name):
                exp_cfg = load_config_yaml(path)
                self.assertEqual(
                    sorted(set(exp_cfg) - {"model", "train", "sampling"}), [],
                    msg="v5 config のトップレベルキーは model/train/sampling のみ",
                )
                model_cfg = merge_dataclass_overrides(ModelConfig(), exp_cfg.get("model"), section="model")
                train_cfg = merge_dataclass_overrides(TrainConfig(), exp_cfg.get("train"), section="train")
                sampling = merge_dataclass_overrides(SamplingConfig(), exp_cfg.get("sampling"), section="sampling")
                from dataclasses import replace as dc_replace

                train_cfg = dc_replace(train_cfg, sampling=sampling)
                run = RunConfig(
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    init_checkpoint=None,
                    resume=None,
                    optimizer_explicit=True,
                )
                errors = validate_run_config(run)
                self.assertEqual(errors, [], msg=path.name)
                checked += 1
        self.assertEqual(checked, 2, msg="v5プリセットは汎用/generalとtinyの2つ")

    def test_lora_tab_presets_have_full_gui_key_set(self):
        required = _lora_required_keys()
        checked = 0
        for path in self.root_presets():
            if not path.name.startswith("lora_"):
                continue
            with self.subTest(preset=path.name):
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                section = data.get("lora")
                self.assertIsInstance(section, dict)
                missing = required - set(section)
                self.assertEqual(missing, set(), msg=f"{path.name} に必要なキーが無い")
                self.assertIn(section["model_version"], model_version.VERSION_KEYS)
                self.assertGreaterEqual(int(section["batch_size"]), 1)
                self.assertGreaterEqual(int(section["grad_accum"]), 1)
                checked += 1
        self.assertGreaterEqual(checked, 6, msg="LoRAプリセットが一覧化されていない")

    def test_train_presets_named_by_generation_exist(self):
        for name in (
            "train_v1.yaml",
            "train_v2.yaml",
            "train_v3.yaml",
            "train_v3_voicedesign.yaml",
            "train_v4_small.yaml",
            "train_v4_large.yaml",
            "train_v5_small_general.yaml",
            "train_v5_small_tiny.yaml",
        ):
            self.assertTrue((CONFIGS / name).is_file(), msg=name)

    def test_archived_presets_stay_archived(self):
        # ルートに旧プリセット名が復活していないこと（old_preset/ へ退避済み）。
        for name in (
            "train_500m_v2.yaml",
            "my_config.yaml",
            "train_v5_small.yaml",
            "train_v5_small_vram8.yaml",
            "train_v5_small_vram12.yaml",
            "train_v5_small_vram16.yaml",
        ):
            self.assertFalse((CONFIGS / name).is_file(), msg=name)
            self.assertTrue((CONFIGS / "old_preset" / name).is_file(), msg=name)

    def test_default_config_points_to_existing_root_preset(self):
        # GUI の既定選択が実在する現行プリセットを指していること。
        self.assertTrue((CONFIGS / _gui_paths.DEFAULT_CONFIG).is_file(),
                        msg=_gui_paths.DEFAULT_CONFIG)
        self.assertTrue(_gui_paths.DEFAULT_CONFIG.startswith("train_v5_"))


if __name__ == "__main__":
    unittest.main()
