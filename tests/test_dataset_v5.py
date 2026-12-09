"""データセットツールの v5 音声スタイルcaption対応（voice_captions / style_captions 列）。

dataset_tools の列仕様解決・tag応答解析・CSV往復と、prepare_manifest の
captionセル値解析を、LLM・Whisper・ネットワーク無しで検証する。
"""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dataset_tools
import prepare_manifest


class ResolveManifestColumnsTests(unittest.TestCase):
    @staticmethod
    def _resolve(model_version, **overrides):
        kwargs = dict(
            model_version=model_version,
            voice_design=False,
            speaker_id="SPK",
            voice_design_caption=None,
            caption_source=None,
            log_fn=lambda *_: None,
        )
        kwargs.update(overrides)
        return dataset_tools._resolve_manifest_columns(**kwargs)

    def test_v5_requests_speaker_and_caption_pair(self):
        want_speaker, want_caption, want_pair, caption_src = self._resolve("v5")
        self.assertEqual((want_speaker, want_caption, want_pair), (True, False, True))
        self.assertIsNone(caption_src)

    def test_v5_ignores_caption_source_with_guardrail(self):
        logs = []
        self._resolve("v5", caption_source="fixed", voice_design_caption=None,
                      log_fn=logs.append)
        self.assertTrue(any("ガードレール" in m for m in logs))

    def test_v5_voice_design_flag_is_ignored(self):
        logs = []
        want_speaker, want_caption, want_pair, _ = self._resolve(
            "v5", voice_design=True, log_fn=logs.append
        )
        self.assertFalse(want_caption)
        self.assertTrue(want_pair)
        self.assertTrue(any("--voice-design は無視" in m for m in logs))

    def test_v4_and_older_generations_unchanged(self):
        self.assertEqual(self._resolve("v4")[:3], (True, True, False))
        self.assertEqual(self._resolve("v3")[:3], (True, False, False))
        self.assertEqual(self._resolve("v3_voicedesign")[:3], (False, True, False))
        self.assertEqual(self._resolve("v1")[:3], (False, False, False))
        self.assertEqual(self._resolve("v2")[:3], (False, False, False))

    def test_unspecified_version_keeps_legacy_behaviour(self):
        # 従来 (--voice-design) 挙動: caption列のみ、pair列なし
        self.assertEqual(self._resolve(None, voice_design=True)[:3], (False, True, False))
        self.assertEqual(self._resolve(None)[:3], (True, False, False))

    def test_unknown_version_rejected(self):
        with self.assertRaises(ValueError):
            self._resolve("v6")


class ParseTagCaptionsTests(unittest.TestCase):
    def test_standard_two_line_answer(self):
        raw = "VOICE: 落ち着いた低めの男性の声\nSTYLE: 穏やかに、ゆっくりと話す"
        self.assertEqual(
            dataset_tools._parse_tag_captions(raw),
            ("落ち着いた低めの男性の声", "穏やかに、ゆっくりと話す"),
        )

    def test_lowercase_and_fullwidth_colon_and_extra_lines(self):
        raw = "はい、わかりました。\nvoice： 高めの明るい女性声\n説明です。\nstyle: 早口で明るく"
        self.assertEqual(
            dataset_tools._parse_tag_captions(raw),
            ("高めの明るい女性声", "早口で明るく"),
        )

    def test_empty_or_unparsable_returns_empty_pair(self):
        self.assertEqual(dataset_tools._parse_tag_captions(""), ("", ""))
        self.assertEqual(dataset_tools._parse_tag_captions("caption本文だけです"), ("", ""))

    def test_one_sided_answer_allowed(self):
        self.assertEqual(
            dataset_tools._parse_tag_captions("VOICE: 低め"), ("低め", "")
        )

    def test_overlong_caption_clamped(self):
        long_value = "あ" * (dataset_tools._TAG_MAX_LEN + 50)
        voice, _ = dataset_tools._parse_tag_captions(f"VOICE: {long_value}")
        self.assertEqual(len(voice), dataset_tools._TAG_MAX_LEN)

    def test_call_llm_tags_without_features_returns_empty(self):
        logs = []
        result = dataset_tools._call_llm_tags(
            {}, api_provider="lm_studio", log_fn=logs.append
        )
        self.assertEqual(result, ("", ""))
        self.assertTrue(any("TAG CAP SKIP" in m for m in logs))


class ParseCaptionListTests(unittest.TestCase):
    def test_plain_string_is_single_caption(self):
        self.assertEqual(
            prepare_manifest._parse_caption_list(" 落ち着いた声 "), ["落ち着いた声"]
        )

    def test_json_array_parsed(self):
        self.assertEqual(
            prepare_manifest._parse_caption_list('["a", "b"]'), ["a", "b"]
        )

    def test_list_and_tuple_accepted(self):
        self.assertEqual(prepare_manifest._parse_caption_list(["a"]), ["a"])
        self.assertEqual(prepare_manifest._parse_caption_list(("a", "b")), ["a", "b"])

    def test_empty_values_mean_no_caption(self):
        self.assertIsNone(prepare_manifest._parse_caption_list(None))
        self.assertIsNone(prepare_manifest._parse_caption_list(""))
        self.assertIsNone(prepare_manifest._parse_caption_list("   "))
        self.assertIsNone(prepare_manifest._parse_caption_list(float("nan")))
        self.assertIsNone(prepare_manifest._parse_caption_list([]))

    def test_invalid_values_rejected(self):
        for value in ('["a", ""]', "[1]", '["a", ', 42, ["ok", 3]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prepare_manifest._parse_caption_list(value)

    def test_nan_safety_of_math_isnan(self):
        # math.isnan の境界: 文字列 "nan" は caption として扱う
        self.assertEqual(prepare_manifest._parse_caption_list("nan"), ["nan"])
        self.assertTrue(math.isnan(float("nan")))


class WriteCsvPairColumnsTests(unittest.TestCase):
    def _read(self, path):
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            return [row for row in reader]

    def test_pair_columns_written_and_serialized(self):
        records = [
            {"text": "あ", "audio_path": "x/a.wav", "speaker": "SPK",
             "voice_captions": ["落ち着いた声", "低め"], "style_captions": "ゆっくり"},
            {"text": "い", "audio_path": "x/b.wav", "speaker": "SPK",
             "voice_captions": "", "style_captions": []},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.csv"
            dataset_tools._write_csv(
                records, path,
                speaker_mode=True, caption_pair_mode=True,
            )
            rows = self._read(path)
        self.assertEqual(
            rows[0], ["file_name", "text", "speaker", "voice_captions", "style_captions"]
        )
        self.assertEqual(rows[1][3], '["落ち着いた声", "低め"]')
        self.assertEqual(rows[1][4], "ゆっくり")
        self.assertEqual(rows[2][3], "")
        self.assertEqual(rows[2][4], "[]")

    def test_legacy_call_signature_unchanged(self):
        # caption_mode のみの旧呼び出しでは pair 列を出さない
        records = [{"text": "あ", "audio_path": "x/a.wav", "speaker": "SPK"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.csv"
            dataset_tools._write_csv(records, path, speaker_mode=True, caption_mode=True)
            rows = self._read(path)
        self.assertEqual(rows[0], ["file_name", "text", "speaker", "caption"])


class EmojiCaptionV5Tests(unittest.TestCase):
    """emoji_caption の v5 経路（text列は不変・voice/style列のみ生成）。"""

    FEATURES = {
        "pitch_mean_hz": 120.0,
        "energy_mean": 0.01,
        "speech_rate_syllables_per_sec": 6.0,
    }

    def _make_dataset(self, tmp, rows):
        wav_dir = Path(tmp) / "wavs"
        wav_dir.mkdir()
        for row in rows:
            (wav_dir / row["file_name"]).write_bytes(b"RIFF")
        csv_path = Path(tmp) / "metadata.csv"
        fieldnames = ["file_name", "text", "speaker", "voice_captions", "style_captions"]
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        return csv_path, wav_dir

    def _read_csv(self, path):
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _run(self, csv_path, wav_dir, tags_result, **kwargs):
        calls = []

        def fake_tags(features, **kwargs_):
            calls.append((features, kwargs_))
            return tags_result

        def no_emoji(*args, **kwargs_):
            raise AssertionError("v5 で絵文字caption呼び出しを行ってはいけない")

        with patch.object(dataset_tools, "_extract_acoustic_features",
                         return_value=dict(self.FEATURES)), \
             patch.object(dataset_tools, "_call_llm_tags", fake_tags), \
             patch.object(dataset_tools, "_call_llm_emoji", no_emoji):
            results = dataset_tools.emoji_caption(
                csv_path, wav_dir,
                api_provider="lm_studio",
                model_version="v5",
                log_fn=lambda *_: None,
                **kwargs,
            )
        return results, calls

    def test_v5_tag_caption_generates_pair_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, wav_dir = self._make_dataset(tmp, [
                {"file_name": "a.wav", "text": "そのままのtext", "speaker": "SPK"},
            ])
            results, calls = self._run(
                csv_path, wav_dir, ("落ち着いた低めの声", "穏やかに話す"),
                tag_caption=True,
            )
            written = self._read_csv(csv_path)
        self.assertEqual(len(results), 1)
        # LLMには音響特徴量のみ（textは渡さない）
        features, kwargs = calls[0]
        self.assertEqual(features, self.FEATURES)
        self.assertIsInstance(kwargs["system_prompt"], str)
        self.assertTrue(kwargs["system_prompt"])
        # CSV: text不変・pair列生成・speaker維持
        self.assertEqual(written[0]["text"], "そのままのtext")
        self.assertEqual(written[0]["voice_captions"], "落ち着いた低めの声")
        self.assertEqual(written[0]["style_captions"], "穏やかに話す")
        self.assertEqual(written[0]["speaker"], "SPK")

    def test_v5_generation_failure_keeps_existing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, wav_dir = self._make_dataset(tmp, [
                {"file_name": "a.wav", "text": "t", "speaker": "SPK",
                 "voice_captions": "既存voice", "style_captions": "既存style"},
            ])
            self._run(csv_path, wav_dir, ("", ""), tag_caption=True)
            written = self._read_csv(csv_path)
        self.assertEqual(written[0]["voice_captions"], "既存voice")
        self.assertEqual(written[0]["style_captions"], "既存style")

    def test_v5_without_tag_caption_preserves_columns_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, wav_dir = self._make_dataset(tmp, [
                {"file_name": "a.wav", "text": "t", "speaker": "SPK",
                 "voice_captions": "既存voice", "style_captions": ""},
            ])
            results, calls = self._run(csv_path, wav_dir, ("出てはいけない", "x"))
            written = self._read_csv(csv_path)
        self.assertEqual(calls, [])
        self.assertEqual(written[0]["voice_captions"], "既存voice")
        self.assertEqual(written[0]["style_captions"], "")

    def test_v5_adds_missing_pair_columns_to_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_dir = Path(tmp) / "wavs"
            wav_dir.mkdir()
            (wav_dir / "a.wav").write_bytes(b"RIFF")
            csv_path = Path(tmp) / "metadata.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["file_name", "text", "speaker"])
                writer.writeheader()
                writer.writerow({"file_name": "a.wav", "text": "t", "speaker": "SPK"})
            self._run(csv_path, wav_dir, ("v", "s"), tag_caption=True)
            written = self._read_csv(csv_path)
        self.assertEqual(written[0]["voice_captions"], "v")
        self.assertEqual(written[0]["style_captions"], "s")

    def test_tag_caption_flag_ignored_for_v4_with_guardrail(self):
        logs = []
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, wav_dir = self._make_dataset(tmp, [
                {"file_name": "a.wav", "text": "t", "speaker": "SPK"},
            ])

            def fake_emoji(text, features, **kwargs):
                return text + "😀"

            def no_tags(*args, **kwargs):
                raise AssertionError("v4 で tag 呼び出しを行ってはいけない")

            with patch.object(dataset_tools, "_extract_acoustic_features",
                              return_value=dict(self.FEATURES)), \
                 patch.object(dataset_tools, "_call_llm_emoji", fake_emoji), \
                 patch.object(dataset_tools, "_call_llm_tags", no_tags):
                dataset_tools.emoji_caption(
                    csv_path, wav_dir,
                    api_provider="lm_studio",
                    model_version="v4",
                    tag_caption=True,
                    log_fn=logs.append,
                )
            written = self._read_csv(csv_path)
        self.assertTrue(any("--tag-caption は無視" in m for m in logs))
        # v4後方互換: 絵文字captionでtext更新、pair列は出力しない
        self.assertEqual(written[0]["text"], "t😀")
        self.assertNotIn("voice_captions", written[0])


class LoadTagCaptionRulesTests(unittest.TestCase):
    def test_default_prompt_file_exists_and_nonempty(self):
        rules = dataset_tools.load_tag_caption_rules()
        self.assertIn("VOICE:", rules)
        self.assertIn("STYLE:", rules)

    def test_custom_file_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.txt"
            path.write_text("カスタムルール VOICE: STYLE:", encoding="utf-8")
            rules = dataset_tools.load_tag_caption_rules(path)
        self.assertEqual(rules, "カスタムルール VOICE: STYLE:")


if __name__ == "__main__":
    unittest.main()
