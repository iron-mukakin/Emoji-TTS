"""train.py の世代ディスパッチ（フォーク拡張、v5対応 2/6）。

--config のモデル世代に応じて v5 は irodori_tts.training.entry へ、
v1〜v4 と未判定は本家レガシー実装（train._main_legacy）へ委譲することを確認する。
"""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train

ROOT = Path(__file__).resolve().parents[1]
V5_CONFIGS = (
    "train_v5_small_general.yaml",
    "train_v5_small_tiny.yaml",
    "old_preset/train_v5_small.yaml",
    "old_preset/train_v5_small_duration.yaml",
    "old_preset/train_v5_small_lora.yaml",
    "old_preset/train_v5_small_meanflow.yaml",
    "old_preset/train_v5_small_speaker_inversion.yaml",
    "old_preset/train_v5_small_vram8.yaml",
    "old_preset/train_v5_small_vram12.yaml",
    "old_preset/train_v5_small_vram16.yaml",
)


class TrainGenerationTests(unittest.TestCase):
    def test_repository_v5_configs_classify_as_v5(self):
        for name in V5_CONFIGS:
            config = ROOT / "configs" / name
            self.assertTrue(config.is_file(), msg=name)
            info = train._classify_train_generation(["--config", str(config)])
            self.assertIsNotNone(info, msg=name)
            self.assertEqual(info.key, "v5", msg=name)

    def test_legacy_generation_configs_stay_legacy(self):
        for name, key in (
            ("train_v4_small.yaml", "v4"),
            ("train_v4_large.yaml", "v4"),
            ("train_v1.yaml", "v1"),
            ("train_v2.yaml", "v2"),
            ("train_v3.yaml", "v3"),
            ("train_v3_voicedesign.yaml", "v3_voicedesign"),
        ):
            info = train._classify_train_generation(["--config", str(ROOT / "configs" / name)])
            self.assertIsNotNone(info, msg=name)
            self.assertEqual(info.key, key, msg=name)
        # model セクションに世代特徴が無い旧式 config（old_preset/train_v3.yaml）は
        # 未判定 → レガシー経路。
        self.assertIsNone(
            train._classify_train_generation(["--config", str(ROOT / "configs" / "old_preset" / "train_v3.yaml")])
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v3.yaml"
            path.write_text("model:\n  latent_dim: 32\n  use_duration_predictor: true\n", encoding="utf-8")
            info = train._classify_train_generation(["--config", str(path)])
            self.assertIsNotNone(info)
            self.assertEqual(info.key, "v3")

    def test_without_config_or_unreadable_config_is_undetermined(self):
        self.assertIsNone(train._classify_train_generation(["--manifest", "m.jsonl"]))
        self.assertIsNone(train._classify_train_generation(["--config", "configs/なし.yaml"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_only.yaml"
            path.write_text("train:\n  batch_size: 1\n", encoding="utf-8")
            self.assertIsNone(train._classify_train_generation(["--config", str(path)]))

    def _run_main(self, *options):
        """train.main() を両系統の入口を差し替えて実行し、選ばれた系統名を返す。"""
        chosen = []
        entry_module = __import__("irodori_tts.training.entry", fromlist=["main"])
        with (
            patch.object(train, "_main_legacy", lambda: chosen.append("legacy")),
            patch.object(entry_module, "main", lambda: chosen.append("v5")),
            patch.object(sys, "argv", ("train.py", *options)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train.main()
        self.assertEqual(len(chosen), 1)
        return chosen[0]

    def test_v5_config_delegates_to_upstream_pipeline(self):
        config = str(ROOT / "configs" / "train_v5_small_general.yaml")
        self.assertEqual(self._run_main("--config", config, "--manifest", "m.jsonl"), "v5")

    def test_legacy_config_and_no_config_use_legacy_main(self):
        config = str(ROOT / "configs" / "train_v4_small.yaml")
        self.assertEqual(self._run_main("--config", config, "--manifest", "m.jsonl"), "legacy")
        self.assertEqual(self._run_main("--manifest", "m.jsonl"), "legacy")


class TrainHelpDispatchTests(unittest.TestCase):
    """--help が選ばれる系統のパース仕様のまま出る（実際の入口まで到達する証拠）。"""

    def run_help(self, *options):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "train.py"), *options, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=ROOT,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        return proc.stdout

    def test_v5_config_shows_upstream_v5_options(self):
        help_text = self.run_help("--config", str(ROOT / "configs" / "train_v5_small_general.yaml"))
        self.assertIn("--tag-dropout", help_text)
        self.assertNotIn("--max-caption-len", help_text)

    def test_without_config_shows_legacy_options(self):
        help_text = self.run_help()
        self.assertIn("--max-caption-len", help_text)
        self.assertNotIn("--tag-dropout", help_text)


if __name__ == "__main__":
    unittest.main()
