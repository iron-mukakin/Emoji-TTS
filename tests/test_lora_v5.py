"""v5 LoRA学習の回帰テスト（v5対応 3/6）。

カバー対象:
- 世代別デフォルトの分離（v5は上流プリセット名 `diffusion_attn` / `auto`、v1〜v4は従来値）。
- 上流プリセット・'auto' の解決（irodori_tts.lora の resolver）。
- 上流vendored検証（train.pyと同じ config_checks）によるv5不支持モード×LoRAの拒否。
- 世代判定のディスパッチ保護: v5 baseはv5経路、v4.1 baseは従来経路（v1〜v4非退行）。
- e2e: ティニーv5 base checkpoint → lora_train.py のv5駆動 →
  `_ema`/`_full` が上流フォーマット契約（is_lora_adapter_dir + 厳密ロード）を満たす。
- e2e: --resume-lora（_fullディレクトリ）が step を継続する。
- convert_lora_checkpoint.py の変換がv5 PEFTキーで完走する。
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from irodori_tts import model_version
from tests.support import (
    save_base,
    save_tiny_backbone,
    save_v41_checkpoint,
    tiny_config,
    tiny_model,
)

try:
    import peft  # noqa: F401

    PEFT_AVAILABLE = True
except ImportError:  # pragma: no cover
    PEFT_AVAILABLE = False


# ---------------------------------------------------------------------------
# 設定・ディスパッチ（軽量テスト）
# ---------------------------------------------------------------------------


class LoRAV5GenerationDefaultsTests(unittest.TestCase):
    """model_version 表のLoRA既定値が世代별로分離されていること。"""

    def test_v5_defaults_use_upstream_preset_names(self):
        v5 = model_version.version_info("v5")
        self.assertEqual(v5.lora_target_modules, "diffusion_attn")
        self.assertEqual(v5.lora_modules_to_save, "auto")

    def test_legacy_generations_keep_legacy_defaults(self):
        for key in ("v1", "v2", "v3", "v3_voicedesign"):
            with self.subTest(key=key):
                info = model_version.version_info(key)
                self.assertEqual(info.lora_target_modules, "wq,wk,wv,wo")
                self.assertEqual(info.lora_modules_to_save, "none")
        v4 = model_version.version_info("v4")
        self.assertEqual(
            v4.lora_target_modules,
            r"^blocks\.\d+\.attention\."
            r"(wq|wk|wv|wo|wk_text|wv_text|wk_speaker|wv_speaker|wk_caption|wv_caption|gate)$",
        )
        self.assertEqual(v4.lora_modules_to_save, "duration_predictor")


class LoRAV5ResolverTests(unittest.TestCase):
    """上流 resolver がプリセット名・'auto' を解決すること（lora_train のv5既定経路）。"""

    def test_preset_name_resolves_to_upstream_regex(self):
        from irodori_tts.lora import LORA_TARGET_PRESETS, resolve_lora_target_modules

        self.assertEqual(
            resolve_lora_target_modules("diffusion_attn"),
            LORA_TARGET_PRESETS["diffusion_attn"],
        )

    def test_auto_modules_to_save_follows_base_duration_predictor(self):
        from irodori_tts.lora import resolve_lora_modules_to_save

        self.assertIsNone(
            resolve_lora_modules_to_save("auto", use_duration_predictor=False)
        )
        self.assertEqual(
            resolve_lora_modules_to_save("auto", use_duration_predictor=True),
            ["duration_predictor"],
        )


class LoRAV5ConfigRejectionTests(unittest.TestCase):
    """vendored config_checks（train.pyと同じコード経路）がv5不支持モード×LoRAを拒否する。"""

    @staticmethod
    def _run_config(model_cfg, **train_overrides):
        from irodori_tts.config import TrainConfig
        from irodori_tts.training.cli import RunConfig

        return RunConfig(
            model_cfg=model_cfg,
            train_cfg=TrainConfig(
                manifest_path="data/manifest.jsonl",
                lora_enabled=True,
                **train_overrides,
            ),
            init_checkpoint="base.pt",
            resume=None,
            optimizer_explicit=True,
        )

    def test_rejects_unsupported_modes_with_lora(self):
        from irodori_tts.training.config_checks import validate_run_config

        with self.assertRaisesRegex(ValueError, "duration_only"):
            validate_run_config(
                self._run_config(
                    tiny_config(use_duration_predictor=True),
                    train_mode="duration_only",
                )
            )
        with self.assertRaisesRegex(ValueError, "meanflow_distill does not support LoRA"):
            validate_run_config(
                self._run_config(tiny_config(), train_mode="meanflow_distill")
            )
        with self.assertRaisesRegex(
            ValueError, "speaker_inversion_enabled=True does not support LoRA"
        ):
            validate_run_config(
                self._run_config(tiny_config(), speaker_inversion_enabled=True)
            )

    def test_plain_lora_config_passes_validation(self):
        from irodori_tts.training.config_checks import validate_run_config

        # 制御群: 通常のv5 LoRA設定は検証を通る（戻り値は警告リスト）。
        warnings = validate_run_config(self._run_config(tiny_config()))
        self.assertIsInstance(warnings, list)


class LoRAV5DispatchTests(unittest.TestCase):
    """lora_train の世代ディスパッチ: v5 baseのみv5経路へ分岐させる。"""

    def test_v5_base_is_classified_as_v5(self):
        import lora_train

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "v5_base.pt"
            save_base(base, tiny_model())
            cfg_dict, state_keys = lora_train._read_base_version_metadata(str(base))
            self.assertIsInstance(cfg_dict, dict)
            self.assertIsInstance(state_keys, list)
            info = model_version.resolve_model_version("auto", cfg_dict, state_keys)
            self.assertIsNotNone(info)
            self.assertEqual(info.key, "v5")

    def test_v41_base_is_not_dispatched_to_v5(self):
        import lora_train

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "v41_base.pt"
            save_v41_checkpoint(base)
            cfg_dict, state_keys = lora_train._read_base_version_metadata(str(base))
            info = model_version.resolve_model_version("auto", cfg_dict, state_keys)
            # 判別できてもv5ではない（Noneなら従来経路なので許容）。
            self.assertTrue(info is None or info.key != "v5")


# ---------------------------------------------------------------------------
# e2e（ヘビー: ティニーv5 baseでlora_train.main()を実実行）
# ---------------------------------------------------------------------------


@unittest.skipUnless(PEFT_AVAILABLE, "peft is not installed")
class LoRAV5EndToEndTests(unittest.TestCase):
    """テスト用トークナイザ（word-level 11語 + ModernBERTバックエンド）を埋めた
    ティニーv5 baseを作り、lora_train.main() のv5経路を実行する。
    構成は tests/test_training_v5_e2e.py と同じ。"""

    VOCAB = {
        "[PAD]": 0,
        "[UNK]": 1,
        "hello": 2,
        "world": 3,
        "Voice": 4,
        "Style": 5,
        ":": 6,
        "low": 7,
        "calm": 8,
        "[": 9,
        "]": 10,
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.argv_backup = list(sys.argv)

    def tearDown(self):
        sys.argv = self.argv_backup
        self._tmp.cleanup()

    # ── fixtures ────────────────────────────────────────────────

    def _tokenizer_changes(self) -> dict:
        from irodori_tts.text_normalization import SCOPED_ANNOTATION_TOKENS

        return {
            "text_tokenizer_repo": str(self.tmp / "tokenizer"),
            "text_vocab_size": len(self.VOCAB),
            "text_special_tokens": list(SCOPED_ANNOTATION_TOKENS),
            "text_add_bos": False,
        }

    def _make_base(self) -> Path:
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        tok_root = self.tmp / "tokenizer"
        tok = Tokenizer(models.WordLevel(dict(self.VOCAB), unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]"
        ).save_pretrained(tok_root)
        save_tiny_backbone(tok_root, vocab_size=len(self.VOCAB))

        base = self.tmp / "v5_base.pt"
        save_base(base, tiny_model(**self._tokenizer_changes()))
        return base

    def _write_manifest(self) -> Path:
        rows = []
        for i, n in enumerate((30, 50, 90, 120)):
            latent = self.tmp / f"latent_{i}.pt"
            torch.save(torch.randn(n, 4), latent)
            rows.append(
                {
                    "text": "[calm]<slow>hello world</slow>",
                    "voice_captions": ["low"],
                    "style_captions": ["calm"],
                    "latent_path": str(latent),
                    "num_frames": n,
                    "speaker_id": "one",
                }
            )
        manifest = self.tmp / "manifest.jsonl"
        manifest.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        return manifest

    def _run_main(self, argv: list[str]) -> str:
        """lora_train.main() を同じプロセスで実行し、標準出力を返す（失敗時は表示）。"""
        import lora_train

        sys.argv = ["lora_train.py"] + list(argv)
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                lora_train.main()
        except BaseException:
            sys.stderr.write(buffer.getvalue())
            raise
        return buffer.getvalue()

    def _base_argv(self, base: Path, manifest: Path, out: Path) -> list[str]:
        return [
            "--base-model", str(base),
            "--manifest", str(manifest),
            "--output-dir", str(out),
            "--device", "cpu",
            "--precision", "fp32",
            "--seed", "0",
            "--batch-size", "2",
            "--num-workers", "0",
            "--lr", "1e-3",
            "--max-steps", "2",
            "--log-every", "1",
            "--save-every", "1",
            "--valid-ratio", "0.5",
            "--valid-every", "2",
            "--ema-decay", "0.5",
            "--save-full",
        ]

    # ── 学習 → 保存契約 → 上流フォーマット契約 ──────────────────

    def test_v5_base_trains_through_upstream_path(self):
        from irodori_tts.lora import (
            LORA_ADAPTER_CONFIG_NAME,
            LORA_TRAINER_STATE_NAME,
            is_lora_adapter_dir,
            load_lora_adapter,
        )

        base = self._make_base()
        manifest = self._write_manifest()
        out = self.tmp / "lora_out"
        self._run_main(self._base_argv(base, manifest, out))

        final_ema = out / "lora_checkpoint_final_ema"
        final_full = out / "lora_checkpoint_final_full"
        self.assertTrue(is_lora_adapter_dir(final_ema))
        self.assertTrue(is_lora_adapter_dir(final_full))

        # 中間保存（--save-every 1 → step1, step2）も上流アダプタ契約を満たす。
        periodic_ema = sorted(out.glob("lora_checkpoint_000000[12]_ema"))
        self.assertEqual(len(periodic_ema), 2)
        for adapter_dir in periodic_ema:
            self.assertTrue(is_lora_adapter_dir(adapter_dir))

        # base configからv5モデルを組み、上流ローダーで厳密ロードできる。
        from irodori_tts.model import TextToLatentRFDiT

        for adapter_dir in (final_ema, *periodic_ema):
            model = TextToLatentRFDiT(tiny_config(**self._tokenizer_changes()))
            load_lora_adapter(model, adapter_dir, is_trainable=False)  # strictロード

        # trainer_state.pt: fork契約（step / base_init / model_config）。
        state = torch.load(
            final_full / LORA_TRAINER_STATE_NAME, map_location="cpu", weights_only=False
        )
        self.assertEqual(state["step"], 2)
        self.assertEqual(state["base_init"]["mode"], "checkpoint")
        self.assertEqual(Path(state["base_init"]["checkpoint_path"]), base)
        self.assertIn("model_config", state)

        # ema_shadow.pt（_full側に保存）がステップをカウントしている。
        ema_state = torch.load(
            final_full / "ema_shadow.pt", map_location="cpu", weights_only=True
        )
        self.assertGreater(ema_state["step_count"], 0)

        # convert_lora_checkpoint.py がv5 PEFTキーで完走する（実キーでの直接マッチ）。
        from convert_lora_checkpoint import convert_lora_checkpoint

        converted = out / "converted_ema"
        convert_lora_checkpoint(out / "lora_checkpoint_0000001_full", converted)
        self.assertTrue(is_lora_adapter_dir(converted))

        from safetensors.torch import load_file as load_safetensors

        raw_keys = set(
            load_safetensors(str(out / "lora_checkpoint_0000001_full" / "adapter_model.safetensors"))
        )
        converted_keys = set(load_safetensors(str(converted / "adapter_model.safetensors")))
        self.assertEqual(raw_keys, converted_keys)
        self.assertTrue(any(key.startswith("base_model.model.") for key in raw_keys))

    # ── Resume: forkの_fullディレクトリから継続 ─────────────────

    def test_resume_lora_continues_step_and_adapter(self):
        base = self._make_base()
        manifest = self._write_manifest()
        out1 = self.tmp / "run1"
        self._run_main(self._base_argv(base, manifest, out1))

        out2 = self.tmp / "run2"
        argv = self._base_argv(base, manifest, out2)
        argv += ["--resume-lora", str(out1 / "lora_checkpoint_final_full")]
        argv[argv.index("--max-steps") + 1] = "3"
        output = self._run_main(argv)

        self.assertIn("LoRA Resume:", output)
        state = torch.load(
            out2 / "lora_checkpoint_final_full" / "trainer_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        # stepは1回目から継続（1 + 2ステップ = 3）。
        self.assertEqual(state["step"], 3)


if __name__ == "__main__":
    unittest.main()
