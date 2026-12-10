"""マージ系UIの部分マージ グループ露出の版数連動（フォーク拡張: v5機能差対照 Phase B）。

検証対象:
- ckpt / LoRAアダプタの版数を軽量先読みするヘルパ（モデルはロードしない）。
- group_methods / lora_targets の構築（共通4群は従来通り、v5専用群は v5 判定時のみ追加、
  「（未指定 → 既定）」はエンジン既定へ委ね実行ログ注記だけを返す）。
- _run_merge_ui の GUI 経路で v5 指定群がエンジンへ分流し、レガシー ckpt では
  4 群のみ・注記なしの従来挙動のままになること。
- build_merge_tab / build_lora_merge_tab の共通4群欄が従来位置のまま（v5欄で覆われていない）こと。
エンジン（merge.py / lora_merge.py）の挙動そのものは tests/test_merge_v5.py が担う。
"""

import importlib.util
import inspect
import json
import tempfile
import unittest
import unittest.mock
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

import gui_src.merge_tab as merge_tab
import merge
from tests.support import tiny_config, v41_config
from tests.test_merge_v5 import V4_ADAPTER_KEYS, V5_ADAPTER_KEYS, _make_adapter

_HAS_GRADIO = importlib.util.find_spec("gradio") is not None

V5_CFG = asdict(tiny_config())
V4_CFG = v41_config()

V5_ONLY = [g for g in merge.LAYER_GROUPS_V5 if g not in merge.LAYER_GROUPS]
COMMON = list(merge.LAYER_GROUPS)


def _write_v5_ckpt(path: Path) -> str:
    save_file(
        {"in_proj.weight": torch.zeros(2, 4)},
        str(path),
        metadata={"config_json": json.dumps(V5_CFG)},
    )
    return str(path)


def _write_v4_ckpt(path: Path) -> str:
    save_file(
        {"in_proj.weight": torch.zeros(2, 4)},
        str(path),
        metadata={"config_json": json.dumps(V4_CFG)},
    )
    return str(path)


class VersionPeekTests(unittest.TestCase):
    """ckpt / アダプタの版数先読み（v5/legacy/判定不能）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_v5_ckpt_safetensors(self):
        p = _write_v5_ckpt(self.root / "gen_model_v5.safetensors")
        self.assertTrue(merge_tab.ckpt_indicates_v5(p))

    def test_v5_ckpt_pt(self):
        p = self.root / "G_5.pt"
        torch.save({"model_config": V5_CFG}, str(p))
        self.assertTrue(merge_tab.ckpt_indicates_v5(str(p)))

    def test_legacy_ckpt_is_not_v5(self):
        p = _write_v4_ckpt(self.root / "gen_model_v41.safetensors")
        self.assertFalse(merge_tab.ckpt_indicates_v5(p))

    def test_bad_header_is_safely_legacy(self):
        p = self.root / "broken.safetensors"
        p.write_bytes(b"\x00" * 8)
        self.assertFalse(merge_tab.ckpt_indicates_v5(str(p)))
        self.assertFalse(merge_tab.ckpt_indicates_v5(str(self.root / "missing.pt")))
        self.assertFalse(merge_tab.ckpt_indicates_v5(""))

    def test_adapter_peek(self):
        v5 = _make_adapter(self.root / "a_v5", V5_ADAPTER_KEYS, V5_CFG)
        v4 = _make_adapter(self.root / "b_v4", V4_ADAPTER_KEYS, V4_CFG)
        self.assertTrue(merge_tab.adapter_indicates_v5(str(v5)))
        self.assertFalse(merge_tab.adapter_indicates_v5(str(v4)))
        self.assertFalse(merge_tab.adapter_indicates_v5(str(self.root / "missing")))
        self.assertFalse(merge_tab.adapter_indicates_v5(""))

    def test_merge_inputs_indicate_v5(self):
        p = _write_v5_ckpt(self.root / "gen_model_v5.safetensors")
        q = _write_v4_ckpt(self.root / "gen_model_v41.safetensors")
        self.assertTrue(merge_tab.merge_inputs_indicate_v5(q, p))
        self.assertFalse(merge_tab.merge_inputs_indicate_v5(q, q, ""))
        self.assertFalse(merge_tab.merge_inputs_indicate_v5())


class PartialGroupMethodsTests(unittest.TestCase):
    """group_methods 構築（共通4群は従来通り、v5専用群は条件付き）。"""

    def _common_specs(self):
        return {
            "text":          ("task_arithmetic", 0.5, 0.3, 0.7),
            "speaker":       ("weighted_average", 0.25, 0.5, 0.5),
            "diffusion_core": ("slerp", 0.6, 0.5, 0.5),
            "io":            ("weighted_average", 0.5, 0.5, 0.5),
        }

    def _v5_specs(self, **overrides):
        specs = {
            name: (merge_tab.V5_METHOD_UNSPECIFIED, 0.5, 0.5, 0.5)
            for name in V5_ONLY
        }
        specs.update(overrides)
        return specs

    def test_legacy_path_unchanged(self):
        gm, note = merge_tab.build_partial_group_methods(
            self._common_specs(), self._v5_specs(), is_v5=False,
        )
        self.assertEqual(set(gm), set(COMMON))
        self.assertEqual(note, "")
        # task_arithmetic の λ 正規化など従来式と同一の値になる。
        self.assertEqual(
            gm["text"], {"method": "task_arithmetic", "lambda_a": 0.3, "lambda_b": 0.7},
        )
        self.assertEqual(gm["speaker"], {"method": "weighted_average", "alpha": 0.25})
        self.assertEqual(gm["diffusion_core"], {"method": "slerp", "alpha": 0.6})

    def test_v5_specified_groups_included(self):
        gm, note = merge_tab.build_partial_group_methods(
            self._common_specs(),
            self._v5_specs(
                prefix=("slerp", 0.3, 0.5, 0.5),
                caption=("task_arithmetic", 0.5, 0.5, 0.5),
            ),
            is_v5=True,
        )
        self.assertEqual(set(gm), set(COMMON) | {"prefix", "caption"})
        self.assertEqual(gm["prefix"], {"method": "slerp", "alpha": 0.3})
        self.assertEqual(
            gm["caption"], {"method": "task_arithmetic", "lambda_a": 0.5, "lambda_b": 0.5},
        )
        # 指定した群は注記に出ず、未指定の残りだけが既定動作として明示される。
        self.assertNotIn("prefix", note)
        self.assertNotIn("caption", note)
        self.assertIn("、".join(g for g in V5_ONLY if g not in ("prefix", "caption")), note)

    def test_v5_unspecified_defers_to_engine_with_note(self):
        gm, note = merge_tab.build_partial_group_methods(
            self._common_specs(), self._v5_specs(), is_v5=True,
        )
        self.assertEqual(set(gm), set(COMMON))
        self.assertIn("グループ未指定のため既定動作", note)
        self.assertIn("、".join(V5_ONLY), note)

    def test_group_without_widget_row_defers_silently(self):
        # UI に欄が無い新しい群は辞書へ入れず注記にも出さない（エンジン既定）。
        specs = self._v5_specs(prefix=("slerp", 0.3, 0.5, 0.5))
        del specs["duration"]
        gm, note = merge_tab.build_partial_group_methods(
            self._common_specs(), specs, is_v5=True,
        )
        self.assertEqual(set(gm), set(COMMON) | {"prefix"})
        self.assertNotIn("duration", note)
        self.assertIn(
            "、".join(g for g in V5_ONLY if g not in ("prefix", "duration")), note,
        )

    def test_empty_specs_returns_none(self):
        gm, note = merge_tab.build_partial_group_methods({}, {}, is_v5=True)
        self.assertIsNone(gm)
        self.assertEqual(note, "")


class LoraTargetGroupsTests(unittest.TestCase):
    """LoRA的差分注入の対象グループ一覧（v5 時は v5専用群を追記）。"""

    def test_legacy_ignores_v5_checks(self):
        targets = merge_tab.build_lora_target_groups(
            {"text": True, "speaker": True, "diffusion_core": False, "io": False},
            {"text_backbone": True, "caption": True},
            is_v5=False,
        )
        self.assertEqual(targets, ["text", "speaker"])

    def test_v5_appends_checked_groups(self):
        targets = merge_tab.build_lora_target_groups(
            {"text": True, "speaker": False, "diffusion_core": False, "io": True},
            {"text_backbone": True, "caption": False, "style": True},
            is_v5=True,
        )
        self.assertEqual(targets, ["text", "io", "text_backbone", "style"])


def _merge_ui_args(**overrides):
    """_run_merge_ui の引数一式（GUI の既定値と同じ設定）。"""
    args = dict(
        path_a="", path_b="",
        method="weighted_average", alpha=0.5,
        lambda_a=0.5, lambda_b=0.5, base_path_ta="",
        use_partial=False,
        text_method="weighted_average", text_alpha=0.5, text_lam_a=0.5, text_lam_b=0.5,
        speaker_method="weighted_average", speaker_alpha=0.5, speaker_lam_a=0.5, speaker_lam_b=0.5,
        diffusion_method="weighted_average", diffusion_alpha=0.5, diffusion_lam_a=0.5, diffusion_lam_b=0.5,
        io_method="weighted_average", io_alpha=0.5, io_lam_a=0.5, io_lam_b=0.5,
        use_lora=False, lora_base="", lora_donor="", lora_scale=1.0,
        lora_grp_text=True, lora_grp_speaker=True, lora_grp_diffusion=False, lora_grp_io=False,
        output_format=".pt", output_dir="",
    )
    args.update({
        "pg_tb_m": merge_tab.V5_METHOD_UNSPECIFIED, "pg_tb_a": 0.5, "pg_tb_la": 0.5, "pg_tb_lb": 0.5,
        "pg_cap_m": merge_tab.V5_METHOD_UNSPECIFIED, "pg_cap_a": 0.5, "pg_cap_la": 0.5, "pg_cap_lb": 0.5,
        "pg_sty_m": merge_tab.V5_METHOD_UNSPECIFIED, "pg_sty_a": 0.5, "pg_sty_la": 0.5, "pg_sty_lb": 0.5,
        "pg_pre_m": merge_tab.V5_METHOD_UNSPECIFIED, "pg_pre_a": 0.5, "pg_pre_la": 0.5, "pg_pre_lb": 0.5,
        "pg_dur_m": merge_tab.V5_METHOD_UNSPECIFIED, "pg_dur_a": 0.5, "pg_dur_la": 0.5, "pg_dur_lb": 0.5,
        "lora_grp_tb": False, "lora_grp_cap": False, "lora_grp_sty": False,
        "lora_grp_pre": False, "lora_grp_dur": False,
    })
    args.update(overrides)
    return args


class MergeUiHandlerTests(unittest.TestCase):
    """GUI ハンドラ経由でエンジンの group_methods / lora_targets が分流すること。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.v5_a = _write_v5_ckpt(self.root / "a_v5.safetensors")
        self.v5_b = _write_v5_ckpt(self.root / "b_v5.safetensors")
        self.v4_a = _write_v4_ckpt(self.root / "a_v41.safetensors")
        self.v4_b = _write_v4_ckpt(self.root / "b_v41.safetensors")

    def tearDown(self):
        self._tmp.cleanup()

    def _capture_run_merge(self, ok=True, message="✅ 統合完了"):
        captured = {}

        def fake_run_merge(**kwargs):
            captured.update(kwargs)
            return ok, message

        patcher = unittest.mock.patch.object(merge_tab, "run_merge", fake_run_merge)
        patcher.start()
        self.addCleanup(patcher.stop)
        return captured

    def test_v5_partial_merge_routes_v5_groups(self):
        captured = self._capture_run_merge()
        msg = merge_tab._run_merge_ui(**_merge_ui_args(
            path_a=self.v5_a, path_b=self.v5_b,
            use_partial=True,
            pg_pre_m="slerp", pg_pre_a=0.3,
        ))
        self.assertEqual(captured["use_partial"], True)
        gm = captured["group_methods"]
        self.assertEqual(set(gm), set(COMMON) | {"prefix"})
        self.assertEqual(gm["prefix"], {"method": "slerp", "alpha": 0.3})
        self.assertIn("グループ未指定のため既定動作", msg)
        self.assertIn("text_backbone", msg)

    def test_legacy_partial_merge_keeps_four_groups(self):
        captured = self._capture_run_merge()
        msg = merge_tab._run_merge_ui(**_merge_ui_args(
            path_a=self.v4_a, path_b=self.v4_b,
            use_partial=True,
            # v5欄がUIに無い（hidden）場合と同じ既定値でも、レガシーでは4群のまま。
            pg_pre_m="slerp", pg_pre_a=0.3,
        ))
        gm = captured["group_methods"]
        self.assertEqual(set(gm), set(COMMON))
        self.assertNotIn("グループ未指定のため既定動作", msg)

    def test_v5_lora_inject_appends_v5_groups(self):
        captured = self._capture_run_merge()
        merge_tab._run_merge_ui(**_merge_ui_args(
            path_a=self.v5_a, path_b=self.v5_b,
            use_lora=True, lora_base=self.v5_a, lora_donor=self.v5_b,
            lora_grp_tb=True,
        ))
        self.assertEqual(
            captured["lora_target_groups"],
            ["text", "speaker", "text_backbone"],
        )

    def test_legacy_lora_inject_unchanged(self):
        captured = self._capture_run_merge()
        merge_tab._run_merge_ui(**_merge_ui_args(
            path_a=self.v4_a, path_b=self.v4_b,
            use_lora=True, lora_base=self.v4_a, lora_donor=self.v4_b,
            lora_grp_tb=True,  # 表示されない欄なので無視される
        ))
        self.assertEqual(captured["lora_target_groups"], ["text", "speaker"])

    def test_note_not_appended_on_failure(self):
        self._capture_run_merge(ok=False, message="❌ 失敗")
        msg = merge_tab._run_merge_ui(**_merge_ui_args(
            path_a=self.v5_a, path_b=self.v5_b, use_partial=True,
        ))
        self.assertEqual(msg, "❌ 失敗")


@unittest.skipUnless(_HAS_GRADIO, "gradio が未インストール")
class MergeUiLayoutGuardTests(unittest.TestCase):
    """部分マージ欄のレイアウト回帰ガード（共通4群は従来位置、v5欄のみ条件表示）。"""

    def test_merge_tab_common_groups_ungated(self):
        from gui_src.ui import merge as ui_merge

        src = inspect.getsource(ui_merge.build_merge_tab)
        gate = src.index("with gr.Group(visible=v5_partial_visible)")
        for name in ("pg_text_method", "pg_spk_method", "pg_diff_method", "pg_io_method"):
            self.assertLess(src.index(name), gate, msg=f"{name} は共通欄（無条件）のまま")
        lora_gate = src.index("with gr.Row(visible=v5_lora_visible)")
        self.assertLess(src.index("lora_grp_io"), lora_gate)
        # 初期表示は選択値の軽量先読みから決める（回ってこない初期値では無い）。
        self.assertIn("v5_partial_visible = merge_inputs_indicate_v5", src)
        self.assertIn("merge_inputs_indicate_v5(default_lora_base, default_ckpt_a)", src)
        # 共通群の手法 choices に「未指定」を混ぜない（エンジン既定の意味はv5欄だけ）。
        self.assertIn(
            '_method_choices = ["weighted_average", "slerp", "task_arithmetic"]', src,
        )
        self.assertIn(
            "_v5_method_choices = [V5_METHOD_UNSPECIFIED] + _method_choices", src,
        )
        self.assertIn("value=V5_METHOD_UNSPECIFIED", src)

    def test_lora_merge_tab_common_groups_ungated(self):
        from gui_src.ui import lora_merge as ui_lora_merge

        src = inspect.getsource(ui_lora_merge.build_lora_merge_tab)
        ll_gate = src.index("with gr.Group(visible=ll_v5_visible)")
        self.assertLess(src.index("ll_pg_text_m"), ll_gate)
        self.assertLess(src.index("ll_pg_io_m"), ll_gate)
        a_gate = src.index("with gr.Row(visible=lm_v5_visible) as lm_pbake_a_v5_row")
        self.assertLess(src.index("lm_pbake_a_text"), a_gate)
        b_gate = src.index("with gr.Row(visible=lm_v5_visible) as lm_pbake_b_v5_row")
        self.assertLess(src.index("lm_pbake_b_text"), b_gate)
        pg_gate = src.index("with gr.Group(visible=lm_v5_visible)")
        self.assertLess(src.index("lm_pg_text_m"), pg_gate)
        # LoRA-LoRA 欄はアダプタの版数、焼き込み欄はベース ckpt の版数で連動する。
        self.assertIn("ll_v5_visible = (", src)
        self.assertIn("adapter_indicates_v5(", src)
        self.assertIn("lm_v5_visible = ckpt_indicates_v5", src)
        self.assertIn('_ll_mc = ["weighted_average", "slerp", "task_arithmetic"]', src)
        self.assertIn('_lm_mc = ["weighted_average", "slerp", "task_arithmetic"]', src)
        self.assertIn("_ll_v5_mc = [V5_METHOD_UNSPECIFIED] + _ll_mc", src)
        self.assertIn("_lm_v5_mc = [V5_METHOD_UNSPECIFIED] + _lm_mc", src)


if __name__ == "__main__":
    unittest.main()
