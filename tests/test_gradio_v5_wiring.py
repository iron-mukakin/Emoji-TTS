"""GUI の v5 対応配線（データセット列仕様・manifestコマンド生成）。

gui_src 各モジュールの純関数だけを検証する（サーバ起動・ネットワーク無し）。
（GUI は gradio_app.py から gui_src/ へ分割済み。旧 gradio_app と同じ名前空間で
参照できるよう _gui_facade() を使う。）
"""

import importlib.util
import tempfile
import unittest
import unittest.mock
from pathlib import Path

_HAS_GRADIO = importlib.util.find_spec("gradio") is not None


class _Facade:
    """分割後 gui_src モジュール群を旧 gradio_app と同一の名前空間として扱う互換層。

    読み取りは最初に見つかったモジュールへ委譲し、書き込み（CONFIGS_DIR 等の
    モジュール属性の張替）は同名を持つ全モジュールへ適用する。これで
    分割前（単一モジュール）と同じ挙動でテストできる。
    """

    def __init__(self, *mods):
        object.__setattr__(self, "_mods", mods)

    def __getattr__(self, name):
        for m in self._mods:
            if hasattr(m, name):
                return getattr(m, name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        hit = False
        for m in self._mods:
            if hasattr(m, name):
                setattr(m, name, value)
                hit = True
        if not hit:
            raise AttributeError(name)


def _gui_facade():
    import gui_src.dataset_tab
    import gui_src.lora_tab
    import gui_src.manifest_tab
    import gui_src.paths
    import gui_src.runtime
    import gui_src.scanners
    import gui_src.train_tab

    return _Facade(
        gui_src.dataset_tab,
        gui_src.lora_tab,
        gui_src.manifest_tab,
        gui_src.paths,
        gui_src.runtime,
        gui_src.scanners,
        gui_src.train_tab,
    )


def _pm_command(prepare_mode, caption_col="", speaker_col="",
                dataset="my_dataset/metadata.csv", data_source="local_csv"):
    from gui_src import manifest_tab

    return manifest_tab._build_manifest_command(
        data_source,
        dataset,
        "train",
        prepare_mode,
        "audio", "text", speaker_col, caption_col,
        "out/manifest.jsonl", "out/latents", "cpu", "",
    )


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class GradioV5WiringTests(unittest.TestCase):
    def setUp(self):
        self.gradio_app = _gui_facade()

    # --- DSタブ: 列仕様 -----------------------------------------------------------------

    def test_ds_wanted_columns_per_version(self):
        self.assertEqual(self.gradio_app._ds_wanted_columns("v5"), (True, False, True))
        self.assertEqual(self.gradio_app._ds_wanted_columns("v4"), (True, True, False))
        self.assertEqual(self.gradio_app._ds_wanted_columns("v3"), (True, False, False))
        self.assertEqual(self.gradio_app._ds_wanted_columns(""), (False, False, False))

    def test_v5_offered_in_version_choices(self):
        values = [value for _, value in self.gradio_app._DS_VERSION_CHOICES]
        self.assertIn("v5", values)

    def test_version_info_text_mentions_caption_columns(self):
        text = self.gradio_app._ds_version_info_text("v5")
        self.assertIn("voice_captions", text)
        self.assertIn("style_captions", text)

    # --- DSタブ: バージョン連動UI（絵文字caption ⇔ タグcaption の切替） ------------------

    def test_v5_hides_emoji_ui_and_enables_tag_ui(self):
        updates = self.gradio_app._ds_version_ui_updates("v5", "acoustic")
        (speaker_row, caption_row, caption_text,
         ec_accordion, ec_enabled, tc_accordion, tc_enabled) = updates
        self.assertTrue(speaker_row["visible"])
        self.assertFalse(caption_row["visible"])
        self.assertFalse(ec_accordion["visible"])
        self.assertFalse(ec_enabled["value"])
        self.assertTrue(tc_accordion["visible"])
        self.assertTrue(tc_accordion["open"])
        self.assertTrue(tc_enabled["value"])

    def test_v4_acoustic_shows_emoji_ui_and_hides_tag_ui(self):
        updates = self.gradio_app._ds_version_ui_updates("v4", "acoustic")
        (_speaker_row, caption_row, _caption_text,
         ec_accordion, ec_enabled, tc_accordion, tc_enabled) = updates
        self.assertTrue(caption_row["visible"])
        self.assertTrue(ec_accordion["visible"])
        self.assertTrue(ec_enabled["value"])
        self.assertFalse(tc_accordion["visible"])
        self.assertFalse(tc_enabled["value"])

    def test_v4_fixed_does_not_force_emoji_enabled(self):
        updates = self.gradio_app._ds_version_ui_updates("v4", "fixed")
        ec_enabled = updates[4]
        self.assertTrue(updates[3]["visible"])
        self.assertNotIn("value", ec_enabled)  # 自動変更しない（gr.update()）

    def test_v3_v1_hide_caption_ui(self):
        for version in ("v3", "v1", ""):
            with self.subTest(version=version):
                updates = self.gradio_app._ds_version_ui_updates(version, "acoustic")
                self.assertFalse(updates[1]["visible"])  # caption_row
                self.assertFalse(updates[5]["visible"])  # tc_accordion

    # --- PMタブ: prepare_manifest コマンド生成 -------------------------------------------

    def test_model_v5_command_uses_default_caption_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text(
                "file_name,text,speaker,voice_captions,style_captions\n"
                "a.wav,いう,SPK,,\n",
                encoding="utf-8",
            )
            cmd = _pm_command("model_v5", dataset=str(csv_path))
        self.assertIn("--mode", cmd)
        self.assertIn("model_v5", cmd)
        i = cmd.index("--voice-caption-column")
        self.assertEqual(cmd[i + 1], "voice_captions")
        i = cmd.index("--style-caption-column")
        self.assertEqual(cmd[i + 1], "style_captions")

    def test_model_v5_missing_caption_columns_are_omitted(self):
        # v5契約では caption列は任意（列無し=条件無しで学習）。
        # 標準列が存在しないメタデータでは caption列フラグを渡さない。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker\na.wav,いう,SPK\n", encoding="utf-8")
            cmd = _pm_command("model_v5", dataset=str(csv_path))
        self.assertIn("--mode", cmd)
        self.assertNotIn("--voice-caption-column", cmd)
        self.assertNotIn("--style-caption-column", cmd)

    def test_model_v5_partial_caption_columns_only_present_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text(
                "file_name,text,voice_captions\na.wav,いう,\n", encoding="utf-8",
            )
            cmd = _pm_command("model_v5", dataset=str(csv_path))
        self.assertIn("--voice-caption-column", cmd)
        self.assertNotIn("--style-caption-column", cmd)

    def test_model_v5_hf_source_keeps_default_caption_columns(self):
        # HFデータセットは列を事前確認できないため従来どおり標準列名を渡す（後段検証に委ねる）
        cmd = _pm_command("model_v5", dataset="myorg/my_ds", data_source="hf")
        self.assertIn("--voice-caption-column", cmd)
        self.assertIn("--style-caption-column", cmd)

    def test_model_v5_ignores_stale_caption_col_value(self):
        # v5 に単一 caption 列は無いため caption_col 欄は使わない。
        # 古いUI値（"caption" 等）が残っていても caption列フラグを一切渡さない。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker\na.wav,いう,SPK\n", encoding="utf-8")
            cmd = _pm_command("model_v5", caption_col="vc,sc", speaker_col="spk",
                              dataset=str(csv_path))
        self.assertNotIn("--caption-column", cmd)
        self.assertNotIn("--voice-caption-column", cmd)
        self.assertNotIn("--style-caption-column", cmd)
        i = cmd.index("--speaker-column")
        self.assertEqual(cmd[i + 1], "spk")

    def test_model_v4_command_unchanged(self):
        # 後方互換: v4 は --mode を付けない従来の挙動のまま
        cmd = _pm_command("model_v4", caption_col="caption", speaker_col="spk")
        self.assertNotIn("--mode", cmd)
        self.assertNotIn("--voice-caption-column", cmd)
        self.assertIn("--caption-column", cmd)

    def test_v5_uses_dim32_codec_repo(self):
        cmd = _pm_command("model_v5")
        i = cmd.index("--codec-repo")
        self.assertEqual(cmd[i + 1], "Aratako/Semantic-DACVAE-Japanese-32dim")

    # --- PMタブ: 列名の事前検証 ----------------------------------------------------------

    def test_validate_local_meta_columns_v5_missing_not_required(self):
        # v5契約では caption列は任意。標準列が無くても起動を妨げない。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker\na.wav,いう,SPK\n", encoding="utf-8")
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "speaker", "", prepare_mode="model_v5"
            )
        self.assertIsNone(error)

    def test_validate_local_meta_columns_v5_stale_caption_value_ignored(self):
        # v5 は caption 列指定欄を使わないため、古い値（連結形式を含む）は検証しない・誤検出しない。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text(
                "file_name,text,voice_captions,style_captions\na.wav,いう,[\"a\"],[\"b\"]\n",
                encoding="utf-8",
            )
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "", "voice_captions,style_captions",
                prepare_mode="model_v5",
            )
        self.assertIsNone(error)

    def test_validate_local_meta_columns_v5_bad_caption_not_blocking(self):
        # v5 で caption欄に存在しない列が残っていても起動を止めない（欄は使われない）。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker\na.wav,いう,SPK\n", encoding="utf-8")
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "speaker", "vc,sc", prepare_mode="model_v5"
            )
        self.assertIsNone(error)

    def test_validate_local_meta_columns_v5_present_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text(
                "file_name,text,speaker,voice_captions,style_captions\n"
                "a.wav,いう,SPK,,\n",
                encoding="utf-8",
            )
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "speaker", "", prepare_mode="model_v5"
            )
        self.assertIsNone(error)

    def test_validate_local_meta_columns_v4_unaffected(self):
        # 後方互換: v4 では v5 列チェックを行わない
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker,caption\na.wav,いう,SPK,c\n",
                                encoding="utf-8")
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "speaker", "caption", prepare_mode="model_v4"
            )
        self.assertIsNone(error)


# --- 学習タブ: v5 世代の config 合成とコマンド生成 ---------------------------------------

_V5_MODEL_SECTION = {
    "prefix_dim": 768,
    "prefix_layers": 8,
    "latent_dim": 32,
    "model_dim": 128,
    "num_layers": 2,
    "num_heads": 4,
}


def _ui_cfg_values(manifest, output_dir, overrides=None):
    """_config_from_ui の引数（UI値相当）を签名から組み立てる（並び順変更に強い）。"""
    import inspect

    from gui_src import train_tab

    values = {
        "batch_size": 1, "grad_accum": 1, "num_workers": 0,
        "persistent_workers": False, "prefetch_factor": 4,
        "allow_tf32": True, "compile_model": False, "precision": "bf16",
        "grad_checkpoint": False, "grad_ckpt_store_every": 0,
        "optimizer": "adamw", "muon_momentum": 0.95,
        "learning_rate": 1e-4, "weight_decay": 0.01,
        "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_eps": 1e-8,
        "lr_scheduler": "wsd", "warmup_steps": 10, "stable_steps": 10, "min_lr_scale": 0.01,
        "max_steps": 10, "max_text_len": 256,
        "text_dropout": 0.1, "speaker_dropout": 0.1, "timestep_stratified": True,
        "max_latent_steps": 750, "fixed_target_latent_steps": 0, "fixed_target_full_mask": False,
        "log_every": 100, "save_every": 1000,
        "wandb_enabled": False, "wandb_project": None, "wandb_run_name": None,
        "valid_ratio": 0.0, "valid_every": 0,
        "early_stopping": False, "es_patience": 10, "es_min_delta": 0.0,
        "use_ema": False, "ema_decay": 0.999, "seed": 0,
        # v5専用オプション (v2.61)。None = 未指定（YAML値を維持）。
        "max_voice_len": None, "max_style_len": None,
        "voice_probability_with_reference": None,
        "voice_condition_dropout": None, "style_condition_dropout": None,
        "style_condition_dropout_tagged": None,
        "length_bucket_enabled": None, "length_bucket_window_batches": None,
        "dataloader_cuda_prefetch": None,
    }
    if overrides:
        values.update(overrides)
    sig = inspect.signature(train_tab._config_from_ui)
    args = []
    for name in sig.parameters:
        if name == "manifest":
            args.append(manifest)
        elif name == "output_dir":
            args.append(output_dir)
        else:
            args.append(values[name])
    return args


class _FakePopen:
    """subprocess.Popen の代わり（学習プロセスを実際に起動しない）。"""

    def __init__(self, *a, **k):
        self.pid = 0
        self.stdout = iter(())

    def poll(self):
        return 0

    def wait(self):
        return 0


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class GradioTrainV5Tests(unittest.TestCase):
    def setUp(self):
        self.gradio_app = _gui_facade()

    def tearDown(self):
        self.gradio_app._TRAIN_PROC = None

    def _write_v5_config(self, tmp: Path) -> Path:
        import yaml

        cfg = {
            "model": dict(_V5_MODEL_SECTION),
            "train": {"batch_size": 2, "max_text_len": 512},
            "sampling": {"full_probability": 0.5},
        }
        path = tmp / "train_v5_like.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return path

    def test_detect_train_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_v5_config(Path(tmp))
            self.assertEqual(self.gradio_app._detect_train_generation(path), "v5")
            legacy = Path(tmp) / "legacy.yaml"
            legacy.write_text("model:\n  text_heads: 8\n", encoding="utf-8")
            self.assertNotEqual(self.gradio_app._detect_train_generation(legacy), "v5")
            self.assertIsNone(self.gradio_app._detect_train_generation(Path(tmp) / "nope.yaml"))

    def test_build_train_command_v5_passes_es_ema_flags(self):
        # v2.80: --early-stopping* / --ema-decay / --save-full は v5 CLI へも同名的に
        # 移植されたため、v5 でも渡す。渡さないのは metrics-log 系（v5 は別の配線）と
        # --attention-backend（v5 はモデル構成で決まる）のみ。
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_v5_config(Path(tmp))
            cmd = self.gradio_app._build_train_command(
                "m.jsonl", "out", str(path),
                True, 10, 0.0,  # early stopping（v5でも透過）
                True, 0.999,   # EMA（v5でも透過）
                True, str(Path(tmp) / "resume.pt"), "EMA + Full両方", 1, "flash2",
                metrics_log_enabled=False,  # v5メトリクスログ Off (v2.61)
            )
        self.assertIn("--config", cmd)
        self.assertIn("--resume", cmd)  # resume/init-checkpoint は v5 でも従来どおり
        self.assertIn("--early-stopping", cmd)
        self.assertIn("--early-stopping-patience", cmd)
        self.assertIn("10", cmd)
        self.assertIn("--early-stopping-min-delta", cmd)
        self.assertIn("--ema-decay", cmd)
        self.assertIn("--save-full", cmd)
        for flag in ("--metrics-log-dir", "--metrics-log", "--attention-backend"):
            self.assertNotIn(flag, cmd)

    def test_build_train_command_v5_metrics_and_resource_flags(self):
        # v2.61: v5 のメトリクスログ On で --metrics-log / --metrics-log-dir、
        # 診断ログ Off で --no-resource-logging を渡す。
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_v5_config(Path(tmp))
            cmd_on = self.gradio_app._build_train_command(
                "m.jsonl", "out", str(path),
                False, 10, 0.0, False, 0.999,
                False, "", "EMAのみ", 1, "sdpa",
                metrics_log_enabled=True, resource_logging=False,
            )
            cmd_off = self.gradio_app._build_train_command(
                "m.jsonl", "out", str(path),
                False, 10, 0.0, False, 0.999,
                False, "", "EMAのみ", 1, "sdpa",
                metrics_log_enabled=False, resource_logging=True,
            )
        self.assertIn("--metrics-log", cmd_on)
        self.assertIn("--metrics-log-dir", cmd_on)
        self.assertIn("--no-resource-logging", cmd_on)
        self.assertNotIn("--metrics-log", cmd_off)
        self.assertNotIn("--metrics-log-dir", cmd_off)
        self.assertNotIn("--no-resource-logging", cmd_off)

    def test_build_train_command_legacy_keeps_flags(self):
        cmd = self.gradio_app._build_train_command(
            "m.jsonl", "out", "configs/does_not_exist.yaml",
            True, 10, 0.0, True, 0.999,
            False, "", "Fullのみ", 1, "sdpa",
        )
        self.assertIn("--metrics-log-dir", cmd)
        self.assertIn("--early-stopping", cmd)
        self.assertIn("--ema-decay", cmd)
        self.assertIn("--save-full", cmd)

    def test_start_train_v5_preserves_model_and_filters_keys(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config_path = self._write_v5_config(tmp_path)
            configs_dir = tmp_path / "configs"
            logs_dir = tmp_path / "logs"
            ga = self.gradio_app
            ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"))
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
            try:
                with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                    status, cmd_str = ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(config_path),
                        False, 10, 0.0, False, 0.999,
                        False, "", "EMAのみ", 1, "sdpa",
                        "auto", True, True,
                        *ui_args,
                    )
                written = yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
            self.assertTrue(status.startswith("学習開始"))
            # model / sampling セクションは設定ファイルのまま保たれる（世代判定がv5のまま）
            self.assertEqual(written["model"], _V5_MODEL_SECTION)
            self.assertEqual(written["sampling"], {"full_probability": 0.5})
            # train は v5 TrainConfig のキーに限定して UI 値で上書き
            self.assertEqual(written["train"]["batch_size"], 1)  # UI値で上書き
            self.assertEqual(written["train"]["max_text_len"], 256)
            for legacy_only in ("max_latent_steps", "timestep_stratified",
                                "fixed_target_latent_steps", "fixed_target_full_mask"):
                self.assertNotIn(legacy_only, written["train"])
            # 起動コマンドも v5 形（レガシー専用フラグ無し）。v2.61 で v5 でも
            # メトリクスログ既定 On なので --metrics-log* は出力される。
            self.assertNotIn("--early-stopping", cmd_str)
            self.assertIn("--metrics-log-dir", cmd_str)

    def test_start_train_legacy_sanitizes_fixed_target_zero(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            configs_dir = tmp_path / "configs"
            logs_dir = tmp_path / "logs"
            ga = self.gradio_app
            ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"))
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
            try:
                with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                    ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(tmp_path / "absent.yaml"),
                        False, 10, 0.0, False, 0.999,
                        False, "", "EMAのみ", 1, "sdpa",
                        "auto", True, True,
                        *ui_args,
                    )
                written = yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
            # 0 は「未設定」扱い（train.py が 0 をエラーにするため None に正規化）
            self.assertIsNone(written["train"]["fixed_target_latent_steps"])

    def _write_v5_base_safetensors(self, tmp: Path) -> Path:
        """v5 推論 export 形式の小さな safetensors（config_json に推論設定を平坦混合）。"""
        import json

        import torch
        from safetensors.torch import save_file

        flat = dict(_V5_MODEL_SECTION)
        flat.update({"max_text_len": 256, "max_voice_len": 256, "max_style_len": 256,
                     "ref_max_seconds": 120.0, "sampling": {"full_probability": 0.5}})
        path = tmp / "model_v5_like.safetensors"
        save_file({"dummy": torch.zeros(1)}, str(path),
                  metadata={"config_json": json.dumps(flat)})
        return path

    def test_read_v5_base_model_config_splits_inference_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_v5_base_safetensors(Path(tmp))
            model_cfg = self.gradio_app._read_v5_base_model_config(str(path))
        self.assertIsNotNone(model_cfg)
        self.assertEqual(model_cfg.get("prefix_dim"), 768)
        # 推論設定（平坦混合部分）は model config に含めない
        for k in ("max_text_len", "max_voice_len", "max_style_len", "ref_max_seconds", "sampling"):
            self.assertNotIn(k, model_cfg)

    def test_build_train_command_v5_from_base_checkpoint(self):
        # 設定ファイルが無くても base checkpoint が v5 なら v5 形のコマンドになる
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._write_v5_base_safetensors(Path(tmp))
            cmd = self.gradio_app._build_train_command(
                "m.jsonl", "out", str(Path(tmp) / "absent.yaml"),
                True, 10, 0.0, True, 0.999,
                True, str(ckpt), "Fullのみ", 1, "sdpa",
                base_checkpoint=str(ckpt),
            )
        self.assertIn("--init-checkpoint", cmd)  # .safetensors は --resume ではない
        # v2.61: v5 でもメトリクスログ既定 On（診断ログは既定 Off=フラグ無し）
        self.assertIn("--metrics-log", cmd)
        self.assertNotIn("--no-resource-logging", cmd)
        # v2.80: ES/EMA/save-full は v5 CLI へも透過。レガシー専用は attention-backend のみ。
        for flag in ("--early-stopping", "--ema-decay", "--save-full"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--attention-backend", cmd)

    def test_start_train_v5_from_base_checkpoint_overrides_legacy_config(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = self._write_v5_base_safetensors(tmp_path)
            legacy_cfg = tmp_path / "legacy.yaml"
            legacy_cfg.write_text("model:\n  text_heads: 8\ntrain:\n  max_latent_steps: 750\n",
                                  encoding="utf-8")
            configs_dir = tmp_path / "configs"
            logs_dir = tmp_path / "logs"
            ga = self.gradio_app
            ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"))
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
            try:
                with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                    _status, cmd_str = ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(legacy_cfg),
                        False, 10, 0.0, False, 0.999,
                        True, str(ckpt), "EMAのみ", 1, "sdpa",
                        "auto", True, True,
                        *ui_args,
                    )
                written = yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
            # model は checkpoint の v5 記述（推論設定は分離済み）。
            # フル学習（train_mode='rf' 既定）では上流検証が use_duration_predictor=false を
            # 要求するため、推論 checkpoint の DP 記述は false に落とす（init で破棄監査）。
            self.assertEqual(written["model"], {**_V5_MODEL_SECTION, "use_duration_predictor": False})
            # レガシー config の train キーは使わず、v5 キーのみで UI 上書き
            self.assertNotIn("max_latent_steps", written["train"])
            self.assertEqual(written["train"]["batch_size"], 1)
            # v2.61: v5 でもメトリクスログ既定 On（診断ログ既定 Off=フラグ無し）
            self.assertIn("--metrics-log-dir", cmd_str)
            self.assertNotIn("--no-resource-logging", cmd_str)

    _V5_SAMPLING_STATE = {
        "max_clip_frames": 1500, "max_prefix_frames": 1500, "min_frames": 25,
        "full_probability": 0.4, "start_probability": 0.2,
        "target_max_probability": 0.6, "prefix_max_probability": 0.7,
    }
    _V5_LOADER_STATE = {
        "num_workers": 3, "dataloader_persistent_workers": True,
        "dataloader_prefetch_factor": 5, "dataloader_cuda_prefetch": False,
    }

    def _write_v5_train_ckpt_pt(self, tmp: Path) -> Path:
        """v5 学習 checkpoint（.pt）の最小ペイロード（DP あり / duration_only 継続の形）。"""
        import torch

        path = tmp / "checkpoint_final.pt"
        torch.save({
            "model_config": {**_V5_MODEL_SECTION, "use_duration_predictor": True},
            "model": {"dummy": torch.zeros(1)},
            "train_config": {"sampling": dict(self._V5_SAMPLING_STATE),
                             "length_repeat": None, "batch_size": 1,
                             "train_mode": "duration_only",
                             **self._V5_LOADER_STATE},
            "step": 3,
        }, str(path))
        return path

    def test_read_v5_resume_train_state_extracts_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._write_v5_train_ckpt_pt(Path(tmp))
            state = self.gradio_app._read_v5_resume_train_state(str(ckpt))
        self.assertIsNotNone(state)
        self.assertEqual(state["sampling"], self._V5_SAMPLING_STATE)
        self.assertIsNone(state["train"]["length_repeat"])
        self.assertEqual(state["train"]["train_mode"], "duration_only")
        for key, value in self._V5_LOADER_STATE.items():
            self.assertEqual(state["train"][key], value)
        # 一致不要な batch_size は写さない（UI 値のまま）
        self.assertNotIn("batch_size", state["train"])

    def test_start_train_v5_resume_pt_mirrors_checkpoint_state(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = self._write_v5_train_ckpt_pt(tmp_path)
            v5_cfg = tmp_path / "v5.yaml"
            v5_cfg.write_text(yaml.safe_dump({
                "model": dict(_V5_MODEL_SECTION),
                "train": {"batch_size": 1},
                "sampling": {"full_probability": 0.5},
            }), encoding="utf-8")
            configs_dir = tmp_path / "configs"
            logs_dir = tmp_path / "logs"
            ga = self.gradio_app
            ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"))
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
            try:
                with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                    _status, cmd_str = ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(v5_cfg),
                        False, 10, 0.0, False, 0.999,
                        True, str(ckpt), "EMAのみ", 1, "sdpa",
                        "auto", True, True,
                        *ui_args,
                    )
                written = yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
            # .pt resume はモデル構成も checkpoint に揃う（strict load するため）
            self.assertEqual(written["model"], {**_V5_MODEL_SECTION, "use_duration_predictor": True})
            # 上流 restore_resume_state は checkpoint の sampling/length_repeat との一致を
            # 要求するため、tmp config は checkpoint 側の値でミラーされている必要がある
            self.assertEqual(written["sampling"], self._V5_SAMPLING_STATE)
            self.assertIsNone(written["train"]["length_repeat"])
            # dataloader 状態の復元は保存時の worker 構成が必須（StatefulDataLoader）。
            # UI 値（num_workers=0）より checkpoint 値が優先されなければならない。
            for key, value in self._V5_LOADER_STATE.items():
                self.assertEqual(written["train"][key], value)
            # train_mode も継続対象の checkpoint 側に合わせる（DP 検証と直結）
            self.assertEqual(written["train"]["train_mode"], "duration_only")
            self.assertIn("--resume", cmd_str)

    def test_start_train_v5_resume_pt_keeps_dp_model_from_checkpoint(self):
        # resume .pt（DP あり）のときは model を checkpoint 記述のまま保ち、
        # train_mode ミラーと組み合わせて duration_only 継続の検証を成立させる
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = self._write_v5_train_ckpt_pt(tmp_path)
            legacy_cfg = tmp_path / "legacy.yaml"
            legacy_cfg.write_text("model:\n  text_heads: 8\n", encoding="utf-8")
            configs_dir = tmp_path / "configs"
            logs_dir = tmp_path / "logs"
            ga = self.gradio_app
            ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"))
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
            try:
                with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                    _status, _cmd = ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(legacy_cfg),
                        False, 10, 0.0, False, 0.999,
                        True, str(ckpt), "EMAのみ", 1, "sdpa",
                        "auto", True, True,
                        *ui_args,
                    )
                written = yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
            self.assertIs(written["model"]["use_duration_predictor"], True)
            self.assertEqual(written["train"]["train_mode"], "duration_only")

    def _write_v5_cfg_file(self, tmp_path: Path) -> Path:
        import yaml

        p = tmp_path / "v5.yaml"
        p.write_text(yaml.safe_dump({
            "model": dict(_V5_MODEL_SECTION),
            "train": {"batch_size": 1},
            "sampling": {"full_probability": 0.5},
        }), encoding="utf-8")
        return p

    def _run_start_train(self, tmp_path: Path, config_path, overrides=None, resume=("", False)):
        import yaml

        configs_dir = tmp_path / "configs"
        logs_dir = tmp_path / "logs"
        ga = self.gradio_app
        ui_args = _ui_cfg_values("m.jsonl", str(tmp_path / "out"), overrides)
        resume_enabled, resume_checkpoint = resume
        orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
        ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, logs_dir
        try:
            with unittest.mock.patch.object(ga.subprocess, "Popen", _FakePopen):
                ga._start_train(
                    "m.jsonl", str(tmp_path / "out"), str(config_path),
                    False, 10, 0.0, False, 0.999,
                    resume_enabled, resume_checkpoint, "EMAのみ", 1, "sdpa",
                    "auto", True, True,
                    *ui_args,
                )
            return yaml.safe_load((configs_dir / "_train_tmp.yaml").read_text(encoding="utf-8"))
        finally:
            ga.CONFIGS_DIR, ga.LOGS_DIR = orig

    def test_start_train_v5_disables_wandb_without_project(self):
        # 「ローカルメトリクスログ」欄（上流意味は W&B 有効化）の取り違えで、
        # プロジェクト名無しの実実行が init_wandb でクラッシュしないこと
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._write_v5_cfg_file(tmp_path)
            written = self._run_start_train(
                tmp_path, cfg,
                overrides={"wandb_enabled": True, "wandb_project": None},
            )
        self.assertFalse(written["train"]["wandb_enabled"])

    def test_start_train_v5_keeps_wandb_with_project(self):
        # 明示的なプロジェクト名指定は本物の W&B として有効のままであること
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._write_v5_cfg_file(tmp_path)
            written = self._run_start_train(
                tmp_path, cfg,
                overrides={"wandb_enabled": True, "wandb_project": "my-proj"},
            )
        self.assertTrue(written["train"]["wandb_enabled"])
        self.assertEqual(written["train"]["wandb_project"], "my-proj")

    # ── v2.61: モデル世代の明示選択・v5専用オプション・診断ログ ─────────────

    def test_train_generation_mismatch_validation(self):
        ga = self.gradio_app
        with tempfile.TemporaryDirectory() as tmp:
            v5_cfg = self._write_v5_config(Path(tmp))
            legacy_cfg = Path(tmp) / "legacy.yaml"
            legacy_cfg.write_text("model:\n  text_heads: 8\n", encoding="utf-8")

            # auto は従来通り検証しない
            self.assertEqual(ga._train_generation_mismatch("auto", str(v5_cfg)), "")
            self.assertEqual(ga._train_generation_mismatch("auto", str(legacy_cfg)), "")
            # 一致はOK
            self.assertEqual(ga._train_generation_mismatch("v5", str(v5_cfg)), "")
            self.assertEqual(ga._train_generation_mismatch("legacy", str(legacy_cfg)), "")
            # 不一致はエラー文言
            self.assertIn("不一致", ga._train_generation_mismatch("v5", str(legacy_cfg)))
            self.assertIn("不一致", ga._train_generation_mismatch("legacy", str(v5_cfg)))
            # base checkpoint が v5 なら v5 選択は一致になる
            ckpt = self._write_v5_base_safetensors(Path(tmp))
            self.assertEqual(
                ga._train_generation_mismatch("v5", str(legacy_cfg), str(ckpt)), "")
            self.assertIn(
                "不一致", ga._train_generation_mismatch("legacy", str(v5_cfg), str(ckpt)))

    def test_start_train_rejects_explicit_version_mismatch(self):
        ga = self.gradio_app
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy_cfg = tmp_path / "legacy.yaml"
            legacy_cfg.write_text("model:\n  text_heads: 8\n", encoding="utf-8")
            configs_dir = tmp_path / "configs"
            orig = (ga.CONFIGS_DIR, ga.LOGS_DIR)
            ga.CONFIGS_DIR, ga.LOGS_DIR = configs_dir, tmp_path / "logs"
            try:
                launched = []
                with unittest.mock.patch.object(
                    ga.subprocess, "Popen",
                    lambda *a, **k: launched.append(a) or _FakePopen(*a, **k),
                ):
                    status, _cmd = ga._start_train(
                        "m.jsonl", str(tmp_path / "out"), str(legacy_cfg),
                        False, 10, 0.0, False, 0.999,
                        False, "", "EMAのみ", 1, "sdpa",
                        "v5", True, True,
                        *_ui_cfg_values("m.jsonl", str(tmp_path / "out")),
                    )
            finally:
                ga.CONFIGS_DIR, ga.LOGS_DIR = orig
        self.assertIn("不一致", status)
        self.assertEqual(launched, [])

    def test_v5_options_flow_into_tmp_config_only_for_v5(self):
        ga = self.gradio_app
        overrides = {
            "max_voice_len": 128, "max_style_len": 96,
            "voice_probability_with_reference": 0.5,
            "voice_condition_dropout": 0.2, "style_condition_dropout": 0.3,
            "style_condition_dropout_tagged": 0.4,
            "length_bucket_enabled": True, "length_bucket_window_batches": 32,
            "dataloader_cuda_prefetch": True,
        }
        # cfg 生成段階では "_v5_train" 節に分離される（train 節には混ぜない）
        cfg = ga._config_from_ui(
            "m.jsonl", "out", *_ui_cfg_values("m.jsonl", "out", overrides)[2:])
        self.assertNotIn("max_voice_len", cfg["train"])
        self.assertEqual(cfg["_v5_train"]["max_voice_len"], 128)
        self.assertEqual(cfg["_v5_train"]["length_bucket_enabled"], True)

        # v5 実行では tmp config の train 節へ合成される
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_file = self._write_v5_cfg_file(tmp_path)
            written = self._run_start_train(tmp_path, cfg_file, overrides=overrides)
        self.assertEqual(written["train"]["max_voice_len"], 128)
        self.assertEqual(written["train"]["style_condition_dropout_tagged"], 0.4)
        self.assertEqual(written["train"]["length_bucket_window_batches"], 32)
        self.assertTrue(written["train"]["dataloader_cuda_prefetch"])
        self.assertNotIn("_v5_train", written)

        # レガシー実行では v5 キーは書き込まれない
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy_cfg = tmp_path / "legacy.yaml"
            legacy_cfg.write_text("model:\n  text_heads: 8\n", encoding="utf-8")
            written = self._run_start_train(tmp_path, legacy_cfg, overrides=overrides)
        self.assertNotIn("max_voice_len", written["train"])
        self.assertNotIn("_v5_train", written)

    def test_lora_generation_mismatch(self):
        ga = self.gradio_app
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._write_v5_base_safetensors(Path(tmp))
            # auto は検証しない
            self.assertEqual(ga._lora_generation_mismatch(str(ckpt), "auto"), "")
            # 一致はOK
            self.assertEqual(ga._lora_generation_mismatch(str(ckpt), "v5"), "")
            # v5ckpt + 旧世代選択 → エラー
            self.assertIn("不一致", ga._lora_generation_mismatch(str(ckpt), "v4"))
            # v5 選択 + v5でないモデル（未存在パスは検証しないので実在ファイルで）
            other = Path(tmp) / "plain.safetensors"
            import torch as _torch
            from safetensors.torch import save_file as _sf_save
            _sf_save({"dummy": _torch.zeros(1)}, str(other))
            self.assertIn("不一致", ga._lora_generation_mismatch(str(other), "v5"))
            self.assertEqual(ga._lora_generation_mismatch("", "v5"), "")

    def test_build_lora_train_command_resource_logging_flag(self):
        ga = self.gradio_app
        args = ("base.safetensors", "m.jsonl", "out", "run", 8, 16.0, 0.05, "auto",
                "EMAのみ", "sdpa",
                False, 3, 0.01, False, 0.999,
                False, "", 2, 1, 1e-4, "adamw", "none", 0,
                100, 50, 10, 0.0, 100, False, "", "", 0)
        cmd_on = ga._build_lora_train_command(*args, "auto", "auto", False, 0, True)
        cmd_off = ga._build_lora_train_command(*args, "auto", "auto", False, 0, False)
        self.assertIn("--resource-logging", cmd_on)
        self.assertNotIn("--no-resource-logging", cmd_on)
        self.assertIn("--no-resource-logging", cmd_off)
        # 世代不一致は ValueError（_start_lora_train がキャッチして文言化）
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._write_v5_base_safetensors(Path(tmp))
            with self.assertRaises(ValueError):
                ga._build_lora_train_command(
                    str(ckpt), "m.jsonl", "out", "run",
                    8, 16.0, 0.05, "auto", "EMAのみ", "sdpa",
                    False, 3, 0.01, False, 0.999,
                    False, "", 2, 1, 1e-4, "adamw", "none", 0,
                    100, 50, 10, 0.0, 100, False, "", "", 0,
                    "v4", "auto", False, 0, True)


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class GenerationLogUiToggleTests(unittest.TestCase):
    """学習タブの世代別ウィジェット表示を世代選択で切り替える配線 (v2.62, v2.80 拡張)。

    build_ui 内のネスト関数なので、ソースガードで不変量を固定する。
    v2.80 以降の対象: メトリクスログ系アコーディオンに加え、レガシー専用欄
    （Attention Backend・max_latent_steps・fixed_target 系）と v5 専用オプション欄の
    表示、オプティマイザ選択肢の版数別切替。EMA・早期停止欄は両世代共通で常時表示。
    """

    def setUp(self):
        import inspect

        from gui_src.ui import train as ui_train

        self.source = inspect.getsource(ui_train.build_train_tab)

    def test_generation_specific_metric_log_widgets_exist(self):
        # レガシー用は初期非表示（既定選択が v5）、v5 用は初期表示。
        self.assertRegex(
            self.source,
            r"visible=False\)\s*as t_legacy_metrics_acc",
        )
        self.assertRegex(
            self.source,
            r"visible=True\)\s*as t_v5_metrics_acc",
        )
        # v5 専用のメトリクスログ・診断ログのチェックボックスは v5 アコーディオン側にある。
        legacy_at = self.source.index("as t_legacy_metrics_acc")
        v5_at = self.source.index("as t_v5_metrics_acc")
        next_section_at = self.source.index("✅ バリデーション設定")
        self.assertLess(v5_at, next_section_at)
        for name in ("t_metrics_log", "t_resource_logging"):
            at = self.source.index(f"{name} = gr.Checkbox")
            self.assertGreater(at, v5_at, msg=f"{name} は v5 アコーディオン内")
            self.assertLess(at, next_section_at, msg=f"{name} は v5 アコーディオン内")

    def test_legacy_only_fields_start_hidden_and_v5_options_start_visible(self):
        # v2.80: v5 の TrainConfig に存在しない欄は初期（既定世代 v5）で非表示。
        for name in ("t_max_latent_steps", "t_fixed_target_latent_steps"):
            at = self.source.index(f"{name} ")
            self.assertIn("visible=False", self.source[at:at + 400], msg=name)
        at = self.source.index("t_fixed_target_full_mask= gr.Checkbox")
        self.assertIn("visible=False", self.source[at:at + 300])
        at = self.source.index("train_attention_backend = gr.Dropdown")
        self.assertIn("visible=False", self.source[at:at + 600])
        # v5 専用オプション欄はハンドル付きで初期表示。
        self.assertRegex(
            self.source,
            r"visible=True\)\s*as t_v5_options_acc",
        )
        # オプティマイザの初期選択肢は v5 向け（lion/ademamix/sgd はレガシー専用）。
        at = self.source.index("t_optimizer    = gr.Dropdown")
        head = self.source[at:at + 400]
        self.assertIn('choices=["muon", "adamw"]', head)
        for name in ("lion", "ademamix", "sgd"):
            self.assertNotIn(f'"{name}"', head.split("info=")[0], msg=name)
        # EMA・早期停止欄は世代共通（v2.80 で v5 へ移植済み）→ 表示ゲートなし。
        for name in ("t_early_stopping = gr.Checkbox", "t_use_ema  = gr.Checkbox"):
            at = self.source.index(name)
            self.assertNotIn("visible=", self.source[at:at + 300], msg=name)

    def test_toggle_is_wired_to_generation_dropdown_only_toggles_visibility(self):
        # 世代ドロップダウンの change に接続され、入力は世代選択のみ、
        # 出力は表示・選択肢の更新のみ（入力一覧を変えない。v2.80 で対象拡張）。
        self.assertRegex(
            self.source,
            r"train_model_version\.change\(\s*_toggle_generation_log_ui,\s*"
            r"inputs=\[train_model_version\],\s*"
            r"outputs=\[t_legacy_metrics_acc, t_v5_metrics_acc,\s*"
            r"train_attention_backend,\s*"
            r"t_max_latent_steps, t_fixed_target_latent_steps, t_fixed_target_full_mask,\s*"
            r"t_v5_options_acc,\s*"
            r"t_optimizer\],",
        )
        # 切替条件: legacy→レガシーのみ、v5→v5 のみ、auto（未確定）→両方。
        toggle_src = self.source[self.source.index("def _toggle_generation_log_ui"):]
        toggle_src = toggle_src[:toggle_src.index("train_model_version.change")]
        self.assertIn('_choice in ("legacy", "auto")', toggle_src)
        self.assertIn('_choice in ("v5", "auto")', toggle_src)
        # オプティマイザ選択肢の版数別切替（v5 側には lion 系を含めない）。
        self.assertIn(
            "choices=_LEGACY_OPTIMIZERS if show_legacy else _V5_OPTIMIZERS", toggle_src
        )
        v5_list = self.source[self.source.index('_V5_OPTIMIZERS = ['):]
        v5_list = v5_list[:v5_list.index("]\n")]
        self.assertIn('"adamw"', v5_list)
        self.assertIn('"muon"', v5_list)
        self.assertNotIn("lion", v5_list)
        # 従来の実行コマンド更新配線（世代選択を含む一覧）はそのまま残ること。
        self.assertRegex(
            self.source,
            r"for comp in \[[^\]]*train_model_version[^\]]*\]:\s*"
            r"comp\.change\(_update_train_cmd, inputs=_train_exec_inputs",
        )


# --- 推論タブ: ckpt先読み（MeanFlow判定）と Phase A3 のUIゲーティング -----------------------


class CheckpointPeekMeanflowTests(unittest.TestCase):
    """ckpt設定の軽量先読み: 版数判定と同じヘッダから flow_parameterization を読む。"""

    @staticmethod
    def _write_ckpt(tmp: Path, config: dict, name: str) -> Path:
        import json

        import torch
        from safetensors.torch import save_file

        path = tmp / name
        save_file({"dummy": torch.zeros(1)}, str(path),
                  metadata={"config_json": json.dumps(config)})
        return path

    def test_meanflow_peek_reads_flow_parameterization(self):
        from gui_src.runtime import (
            _peek_meanflow_from_checkpoint,
            _peek_model_version_from_checkpoint,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            meanflow = self._write_ckpt(
                tmp_path,
                {**_V5_MODEL_SECTION, "flow_parameterization": "meanflow"},
                "mf.safetensors",
            )
            rf = self._write_ckpt(tmp_path, dict(_V5_MODEL_SECTION), "rf.safetensors")
            # キー無しは rf_velocity（エンジン側 config.py と同じ既定）。
            self.assertTrue(_peek_meanflow_from_checkpoint(str(meanflow)))
            self.assertFalse(_peek_meanflow_from_checkpoint(str(rf)))
            # 判定不能（ファイル無し）は False。
            self.assertFalse(_peek_meanflow_from_checkpoint(str(tmp_path / "absent.safetensors")))
            # 同一ヘッダの版数判定は引き続き v5（回帰ガード）。
            self.assertEqual(_peek_model_version_from_checkpoint(str(meanflow)), "v5")


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class InferenceCkptGatingTests(unittest.TestCase):
    """推論タブの ckpt 種別による表示・有効化切り替え (Phase A3)。

    build_inference_tab 内のネスト関数なので、ソースガードで不変量を固定する。
    """

    def setUp(self):
        import inspect

        from gui_src.ui import inference as ui_inference

        self.source = inspect.getsource(ui_inference.build_inference_tab)

    def test_emoji_palette_has_visibility_handle_and_v5_note(self):
        # 表示切替にはハンドルが必要なため build_emoji_palette の戻り値を受け取る。
        self.assertRegex(
            self.source, r"emoji_palette = build_emoji_palette\(infer_text, open=False\)"
        )
        # v5 向け代替機能（インラインタグ）説明文は初期非表示。
        at = self.source.index("v5_tag_palette_note = gr.Markdown(")
        self.assertIn("visible=False", self.source[at:at + 600])

    def test_gating_wired_to_checkpoint_change_and_model_load(self):
        # ckpt 選択時のハンドラ: v5 アコーディオンに加えてゲーティング一覧を返す。
        self.assertRegex(
            self.source,
            r"(?s)def _on_infer_checkpoint_version_change\(.*?"
            r"is_v5, is_meanflow = _peek_ckpt_kind\(checkpoint\).*?"
            r"outputs=\[v5_accordion\] \+ _GATING_OUTPUTS,",
        )
        # モデル読み込み時も同じゲーティングを適用する。
        self.assertIn(
            "caption_vd_accordion, infer_ref_accordion, v5_accordion] + _GATING_OUTPUTS,",
            self.source,
        )

    def test_gated_components_match_the_fields_the_engine_ignores(self):
        # _MEANFLOW_GATED はエンジンが無視する CFG 系フィールドのみ（Phase A3 決裁どおり）。
        gated = self.source[self.source.index("_MEANFLOW_GATED = ["):]
        gated = gated[:gated.index("]\n")]
        for name in (
            "preset_normal", "preset_strong", "preset_calm", "preset_bright", "preset_whisper",
            "style_cfg_text", "style_cfg_speaker", "style_kv_scale", "style_trunc",
            "t_schedule_mode", "sway_coeff",
            "cfg_guidance_mode", "cfg_scale_text", "cfg_scale_speaker",
            "cfg_scale_raw", "cfg_min_t", "cfg_max_t",
            "rescale_k_raw", "rescale_sigma_raw",
            "speaker_kv_min_t_raw", "speaker_kv_max_layers_raw",
            "v5_cfg_scale_voice", "v5_cfg_scale_style", "v5_cfg_scale_tag",
        ):
            self.assertIn(name, gated, msg=f"{name} は MeanFlow で無効化する対象")
        # 無関係な制御（ステップ数・シード・候補数・分割生成・KVキャッシュ）は対象外。
        for name in ("num_steps", "seed_raw", "num_candidates", "multiline_mode",
                     "context_kv_cache", "decode_mode"):
            self.assertNotIn(name, gated, msg=f"{name} は MeanFlow でも有効なまま")

    def test_gating_updates_match_engine_behavior(self):
        gate = self.source[self.source.index("def _ckpt_gating_updates"):]
        gate = gate[:gate.index("hf_dl_btn.click")]
        # voice_caption は v5+MeanFlow でエンジンが ValueError 拒否 → 先回りして隠す。
        self.assertIn("visible=is_v5 and not is_meanflow", gate)
        # 絵文字パレットは v1〜v4 ckpt のみ表示（v5 は説明文へ差し替え）。
        self.assertIn("visible=not is_v5", gate)
        # 焼き込みCFGの説明は MeanFlow 判定時のみ表示。
        self.assertIn("visible=is_meanflow", gate)
        # CFG 系制御は MeanFlow で interactive=False（v5/v1〜v4 共通の判定）。
        self.assertIn("gr.update(interactive=enable)", gate)


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class LoraUiVersionGatingTests(unittest.TestCase):
    """LoRA学習タブの世代専用欄表示を世代選択で切り替える配線 (v2.85、Phase D)。

    build_lora_train_tab 内のネスト関数なので、ソースガードで不変量を固定する。
    対象: Attention Backend の表示、オプティマイザ選択肢、ターゲットモジュールの
    info 文。lora_train.py v5 経路の実際の契約（adamw/muon のみ、attention-backend 無視、
    上流プリセット名解決）と UI を一致させる。
    """

    def setUp(self):
        import inspect

        from gui_src.ui import lora_train as ui_lora_train

        self.source = inspect.getsource(ui_lora_train.build_lora_train_tab)

    def test_v5_only_defaults_start_hidden(self):
        # 既定の世代選択は v5 → Attention Backend は初期非表示。
        at = self.source.index("lora_attention_backend = gr.Dropdown")
        self.assertIn("visible=False", self.source[at:at + 600])
        # オプティマイザの初期選択肢は v5 向け（lion/ademamix を含めない）。
        at = self.source.index("lora_optimizer = gr.Dropdown")
        head = self.source[at:at + 500]
        self.assertIn('choices=["adamw", "muon"]', head)
        for name in ("lion", "ademamix"):
            self.assertNotIn(f'"{name}"', head.split("info=")[0], msg=name)
        # ターゲットモジュールの初期 info は v5 向け（プリセット名説明）。
        at = self.source.index("lora_target_modules = gr.Textbox")
        self.assertIn("diffusion_attn", self.source[at:at + 600])

    def test_toggle_wired_to_generation_dropdown(self):
        # 世代ドロップダウンの change に接続。入力は世代選択のみ、出力は表示・
        # 選択肢・info の更新のみ（実行時入力一覧 _lora_exec_inputs は変えない）。
        self.assertRegex(
            self.source,
            r"lora_model_version\.change\(\s*_toggle_lora_version_ui,\s*"
            r"inputs=\[lora_model_version\],\s*"
            r"outputs=\[lora_attention_backend, lora_optimizer, lora_target_modules\],\s*\)",
        )
        toggle_src = self.source[self.source.index("def _toggle_lora_version_ui"):]
        toggle_src = toggle_src[:toggle_src.index("lora_model_version.change")]
        self.assertIn('_choice == "v5"', toggle_src)
        self.assertIn("model_version.VERSION_AUTO", toggle_src)
        # v5 側選択肢に lion 系を含めない（lora_train.py v5 が ValueError で拒否する為）。
        v5_list = self.source[self.source.index('_LORA_V5_OPTIMIZERS = ['):]
        v5_list = v5_list[:v5_list.index("]\n")]
        self.assertIn('"adamw"', v5_list)
        self.assertIn('"muon"', v5_list)
        self.assertNotIn("lion", v5_list)
        legacy_list = self.source[self.source.index('_LORA_LEGACY_OPTIMIZERS = ['):]
        legacy_list = legacy_list[:legacy_list.index("]\n")]
        self.assertIn("lion", legacy_list)
        # 既存のコマンドプレビュー更新配線（世代選択を含む一覧）はそのまま残ること。
        self.assertRegex(
            self.source,
            r"for comp in \[[^\]]*lora_model_version[^\]]*\]:\s*"
            r"comp\.change\(_update_lora_cmd, inputs=_lora_exec_inputs",
        )


if __name__ == "__main__":
    unittest.main()
