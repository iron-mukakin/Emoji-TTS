"""学習ループのリソース診断（resource_logging / resources=・timings= ログ行）。

実行検証（学習そのもの）は行わず、診断機構の純粋な振る舞いと、
GUI ライブメトリクスの行フィルタ（step= と loss= の両方を含む行のみ）を
新ログ行が汚染しないことをオフラインで確認する。
"""

import inspect
import unittest

import torch

from irodori_tts.training import resource_logging
from irodori_tts.training.loop import Trainer


class ResourceProbeTests(unittest.TestCase):
    def test_param_counts_splits_trainable(self):
        model = torch.nn.Linear(10, 10)  # 10*10 weight + 10 bias = 110
        model.bias.requires_grad_(False)
        total, trainable = resource_logging.param_counts(model)
        self.assertEqual((total, trainable), (110, 100))

    def test_gpu_snapshot_none_on_cpu(self):
        self.assertIsNone(resource_logging.gpu_snapshot(torch.device("cpu")))

    def test_system_snapshot_reports_positive_totals(self):
        snapshot = resource_logging.system_snapshot()
        self.assertIsNotNone(snapshot)
        self.assertGreater(snapshot["sys_total"], 0)
        self.assertGreaterEqual(snapshot["sys_available"], 0)

    def test_resources_line_always_safe(self):
        line = resource_logging.resources_line(torch.device("cpu"), "start")
        self.assertTrue(line.startswith("resources start:"))


class FormatGuardTests(unittest.TestCase):
    GPU = {
        "name": "FakeGPU",
        "total": 16 * 2**30,
        "free": 1 * 2**30,
        "alloc": 12 * 2**30,
        "reserved": 13 * 2**30,
        "peak": 14 * 2**30,
    }
    SYSTEM = {"rss": 5 * 2**30, "sys_total": 32 * 2**30, "sys_available": 8 * 2**30}

    def test_format_includes_device_and_process_fields(self):
        body = resource_logging.format_resources(self.GPU, self.SYSTEM)
        for needle in (
            "device_used=15.00GiB/16.00GiB",
            "device_free=1.00GiB",
            "proc_cuda alloc=12.00GiB",
            "proc_rss=5.00GiB",
            "sys_used=24.00GiB/32.00GiB",
        ):
            self.assertIn(needle, body)

    def test_missing_probe_fields_are_omitted_not_raised(self):
        body = resource_logging.format_resources(None, None)
        self.assertEqual(body, "")
        partial = resource_logging.format_resources(None, self.SYSTEM)
        self.assertNotIn("gpu[", partial)

    def test_diagnostic_lines_never_match_gui_metrics_filter(self):
        # gradio_app のライブメトリクスは "step=" と "loss=" を同一行に含む
        # 行だけを選ぶ。resources=/timings= 行がそれを通過すると誤読になる。
        source = inspect.getsource(Trainer._write_resource_diagnostics)
        self.assertIn("step=", source)
        self.assertNotIn("loss=", source)
        # 部分スナップショットでも同じ不变量（loss= を含まない）。
        body = resource_logging.format_resources(self.GPU, self.SYSTEM)
        self.assertNotIn("loss=", body)


class TinyTemplateTests(unittest.TestCase):
    """configs/train_v5_small_tiny.yaml が v5 学習パイプラインとして読めること。"""

    def test_template_loads_and_classifies_as_v5(self):
        from pathlib import Path

        import train
        from irodori_tts.training.cli import load_run_config, parse_args
        from irodori_tts.training.config_checks import validate_run_config

        ROOT = Path(__file__).resolve().parents[1]

        config = ROOT / "configs" / "train_v5_small_tiny.yaml"
        self.assertTrue(config.is_file())
        info = train._classify_train_generation(["--config", str(config)])
        self.assertIsNotNone(info)
        self.assertEqual(info.key, "v5")

        args = parse_args(
            [
                "--config", str(config),
                "--manifest", str(ROOT / "my_manifest" / "train_manifest.jsonl"),
                "--output-dir", "F:/Python_Cache/temp/opencode/tiny_cfg_check",
            ]
        )
        run = load_run_config(args, is_main_process=False)
        self.assertEqual(validate_run_config(run), [])
        self.assertLessEqual(run.train_cfg.max_steps, 50)
        self.assertEqual(run.train_cfg.log_every, 1)


if __name__ == "__main__":
    unittest.main()
