"""Gradio GUI の v5 対応配線（データセット列仕様・manifestコマンド生成）。

gradio_app の純関数だけを検証する（サーバ起動・ネットワーク無し）。
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

_HAS_GRADIO = importlib.util.find_spec("gradio") is not None


def _pm_command(prepare_mode, caption_col="", speaker_col="",
                dataset="my_dataset/metadata.csv", data_source="local_csv"):
    import gradio_app

    return gradio_app._build_manifest_command(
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
        import gradio_app

        self.gradio_app = gradio_app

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

    def test_model_v5_custom_column_names(self):
        cmd = _pm_command("model_v5", caption_col="vc,sc", speaker_col="spk")
        i = cmd.index("--voice-caption-column")
        self.assertEqual(cmd[i + 1], "vc")
        i = cmd.index("--style-caption-column")
        self.assertEqual(cmd[i + 1], "sc")
        i = cmd.index("--speaker-column")
        self.assertEqual(cmd[i + 1], "spk")

    def test_model_v5_single_column_means_voice_only(self):
        cmd = _pm_command("model_v5", caption_col="vc")
        self.assertIn("--voice-caption-column", cmd)
        self.assertNotIn("--style-caption-column", cmd)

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

    def test_validate_local_meta_columns_v5_comma_format_accepted(self):
        # 案内されている「voice列,style列」形式は 2列として検証する（連結名で誤検出しない）。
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

    def test_validate_local_meta_columns_v5_explicit_bad_column_still_flagged(self):
        # 明示指定した caption列 が存在しない場合は従来どおり起動前に警告する。
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metadata.csv"
            csv_path.write_text("file_name,text,speaker\na.wav,いう,SPK\n", encoding="utf-8")
            error = self.gradio_app._validate_local_meta_columns(
                "local_csv", str(csv_path), "speaker", "vc,sc", prepare_mode="model_v5"
            )
        self.assertIsNotNone(error)
        self.assertIn("vc", error)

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


if __name__ == "__main__":
    unittest.main()
