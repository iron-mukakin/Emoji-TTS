"""フォーク拡張 (v2.80): v5 学習への EMA・早期停止移植の単体テスト。

上流の v5 学習パイプライン（irodori_tts.training）へ移植した構成要素だけを CPU で検証する。
学習ループ全体（train.py 起動）の統合は test_training_v5_e2e.py の EMA/ES ケースが担う。

- EMAModel: update / apply_shadow（bias correction）/ restore / 状態の保存復元
- EarlyStopping: patience / min_delta / 改善時のリセット
- save_checkpoint: 推論用 sidecar ``<name>_ema.pt`` と本体 .pt の "ema" 状態、
  リテンション削除での sidecar 随伴削除
- config_checks: ema_decay の範囲、LoRA 併用拒否、early_stopping の必須設定
"""

import tempfile
import unittest
from pathlib import Path

import torch

from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.training import checkpoints as ckpt
from irodori_tts.training.config_checks import _check_ema_and_early_stopping
from irodori_tts.training.early_stopping import EarlyStopping
from irodori_tts.training.ema import EMAModel


def _linear(weight: float) -> torch.nn.Linear:
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(weight)
        model.bias.zero_()
    return model


class EMAModelTests(unittest.TestCase):
    def test_update_apply_shadow_restore(self):
        model = _linear(1.0)
        ema = EMAModel(model, decay=0.5)
        with torch.no_grad():
            model.weight.fill_(0.0)
        ema.update(model)
        # shadow = 0.5*1.0 + 0.5*0.0 = 0.5（float化されて保持される）
        self.assertAlmostEqual(ema.shadow["weight"].item(), 0.5)
        with torch.no_grad():
            model.weight.fill_(3.0)
        ema.update(model)
        # shadow = 0.5*0.5 + 0.5*3.0 = 1.75、correction = 1 - 0.5^2 = 0.75
        ema.apply_shadow(model)
        self.assertAlmostEqual(model.weight.item(), 1.75 / 0.75, places=6)
        # apply_shadow 中のバイアス補正は初めの重み（1-step EMA 推定）を復元する。
        ema.restore(model)
        self.assertAlmostEqual(model.weight.item(), 3.0)

    def test_no_update_before_first_step_keeps_initial_weights(self):
        model = _linear(2.0)
        ema = EMAModel(model, decay=0.9)
        ema.apply_shadow(model)  # step_count == 0: shadow は初期値そのもの
        self.assertAlmostEqual(model.weight.item(), 2.0)

    def test_state_dict_roundtrip_without_step_count_is_compatible(self):
        model = _linear(1.0)
        ema = EMAModel(model, decay=0.9)
        ema.update(model)
        state = ema.state_dict()
        legacy_state = {"decay": state["decay"], "shadow": state["shadow"]}  # 旧形式
        restored = EMAModel(_linear(0.0), decay=0.5)
        restored.load_state_dict(legacy_state)
        self.assertEqual(restored.step_count, 0)
        self.assertEqual(restored.decay, 0.9)
        self.assertAlmostEqual(restored.shadow["weight"].item(), state["shadow"]["weight"].item())

    def test_frozen_parameters_are_not_tracked(self):
        model = _linear(1.0)
        model.weight.requires_grad_(False)
        ema = EMAModel(model)
        self.assertNotIn("weight", ema.shadow)
        self.assertIn("bias", ema.shadow)


class EarlyStoppingTests(unittest.TestCase):
    def test_patience_and_reset_on_improvement(self):
        stop = EarlyStopping(patience=2, min_delta=0.0)
        self.assertFalse(stop.step(1.0, 1))   # 初回は必ず改善登録
        self.assertFalse(stop.step(1.0, 2))   # 微増ではないが悪化计数 1
        self.assertTrue(stop.step(1.0, 3))    # 计数 2 = patience で停止
        self.assertEqual(stop.best_step, 1)

    def test_min_delta_and_improvement_resets_counter(self):
        stop = EarlyStopping(patience=2, min_delta=0.01)
        self.assertFalse(stop.step(1.0, 1))
        self.assertFalse(stop.step(0.995, 2))  # 改善幅 0.005 < min_delta → 悪化扱い
        self.assertFalse(stop.step(0.98, 3))   # 0.98 < 1.0-0.01 → 改善、计数リセット
        self.assertEqual(stop.best_score, 0.98)
        self.assertEqual(stop.counter, 0)
        self.assertFalse(stop.should_stop)


class CheckpointEmaTests(unittest.TestCase):
    def setUp(self):
        self.model = _linear(1.0)
        self.model_cfg = ModelConfig()
        self.train_cfg = TrainConfig()

    def test_save_writes_sidecar_and_ema_state(self):
        ema = EMAModel(self.model, decay=0.5)
        with torch.no_grad():
            self.model.weight.fill_(0.0)
        ema.update(self.model)  # shadow = 0.5*1.0 + 0.5*0.0 = 0.5
        with torch.no_grad():
            self.model.weight.fill_(5.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_0000001.pt"
            ckpt.save_checkpoint(
                path, self.model, torch.optim.SGD(self.model.parameters(), lr=0.1),
                None, 1, self.model_cfg, self.train_cfg, ema_model=ema,
            )
            self.assertTrue(path.is_file())
            sidecar = Path(tmp) / "checkpoint_0000001_ema.pt"
            self.assertTrue(sidecar.is_file())
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["ema"]["step_count"], 1)
            # 本体 .pt は学習中の生の重みのまま（EMA で置き換えない）。
            self.assertAlmostEqual(payload["model"]["weight"].item(), 5.0)
            ema_payload = torch.load(sidecar, map_location="cpu", weights_only=False)
            # sidecar はバイアス補正後の EMA 重み（step1: shadow/0.5 = 1.0）。
            self.assertAlmostEqual(ema_payload["model"]["weight"].item(), 1.0)
            self.assertNotIn("optimizer", ema_payload)
        # 保存後も学習側の重みは戻っている。
        self.assertAlmostEqual(self.model.weight.item(), 5.0)

    def test_disabled_ema_writes_only_the_plain_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_0000001.pt"
            ckpt.save_checkpoint(
                path, self.model, torch.optim.SGD(self.model.parameters(), lr=0.1),
                None, 1, self.model_cfg, self.train_cfg,
            )
            self.assertTrue(path.is_file())
            self.assertEqual(list(Path(tmp).glob("*_ema.pt")), [])
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertNotIn("ema", payload)

    def test_retention_deletes_sidecar_with_checkpoint(self):
        ema = EMAModel(self.model, decay=0.5)
        ema.update(self.model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (1, 2, 3):
                path = ckpt.periodic_checkpoint_path(root, step, self.train_cfg)
                ckpt.save_checkpoint(
                    path, self.model, torch.optim.SGD(self.model.parameters(), lr=0.1),
                    None, step, self.model_cfg, self.train_cfg, ema_model=ema,
                )
            # sidecar は周期性チェックポイントとして数えない（二重カウントしない）。
            self.assertEqual([step for step, _ in ckpt.list_periodic_checkpoints(root)], [3, 2, 1])
            ckpt.enforce_periodic_checkpoint_limit(root, keep_count=1)
            self.assertTrue((root / "checkpoint_0000003.pt").is_file())
            self.assertTrue((root / "checkpoint_0000003_ema.pt").is_file())
            for step in (1, 2):
                self.assertFalse((root / f"checkpoint_{step:07d}.pt").exists(), step)
                self.assertFalse((root / f"checkpoint_{step:07d}_ema.pt").exists(), step)


class EmaEarlyStoppingConfigChecksTests(unittest.TestCase):
    def test_ema_decay_range(self):
        for bad in (0.0, 1.0, 1.5, -0.1):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    _check_ema_and_early_stopping(TrainConfig(ema_decay=bad))
        _check_ema_and_early_stopping(TrainConfig(ema_decay=0.999))

    def test_lora_with_ema_is_rejected(self):
        with self.assertRaises(ValueError):
            _check_ema_and_early_stopping(
                TrainConfig(ema_decay=0.9, lora_enabled=True, lora_target_modules="diffusion_attn")
            )

    def test_early_stopping_requires_validation(self):
        with self.assertRaises(ValueError):
            _check_ema_and_early_stopping(TrainConfig(early_stopping=True))
        with self.assertRaises(ValueError):
            _check_ema_and_early_stopping(
                TrainConfig(early_stopping=True, valid_ratio=0.1, valid_every=0)
            )
        with self.assertRaises(ValueError):
            _check_ema_and_early_stopping(
                TrainConfig(early_stopping=True, valid_ratio=0.0, valid_every=100,
                           early_stopping_patience=0)
            )
        _check_ema_and_early_stopping(
            TrainConfig(early_stopping=True, valid_ratio=0.1, valid_every=100)
        )


if __name__ == "__main__":
    unittest.main()
