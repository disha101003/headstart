"""CPU-only regression checks for the repository launcher."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from headstart.eval.campaign import BUDGETS, calibration_id, context_fit, model_plan, probe_spec
from scripts import run_experiments as launcher


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "study"
        launcher.prepare(self.work)

    def test_prepare_only_writes_schedules(self):
        self.assertEqual({p.name for p in self.work.rglob("*") if p.is_file()},
                         {"whole.json", "grid.json", "profile.json"})
        grid = launcher.read(self.work / "grid.json")
        whole = launcher.read(self.work / "whole.json")
        self.assertEqual(len(grid), 49)
        self.assertEqual(len(whole), len(grid))
        self.assertEqual(sum(row[3] for row in grid), 7 * 3230)
        for row, task in zip(grid, whole):
            opts = task["opts"]
            self.assertEqual(row, [opts["STOCK_PAIR"], opts["STOCK_SUITE"],
                                   int(opts["STOCK_OFFSET"]), int(opts["STOCK_PROMPTS"])])
        with self.assertRaises(FileExistsError):
            launcher.prepare(self.work)

    def test_evaluate_routes_both_devices_to_the_same_group(self):
        for gpus, action in ((1, "grid"), (2, "two-gpu")):
            args = SimpleNamespace(gpus=gpus, pair="8b-dspark", suite="lcb")
            with patch.object(launcher, "run") as run:
                launcher.evaluate(args, self.work)
            run.assert_called_once()
            selected, work = run.call_args.args
            self.assertEqual(selected.action, action)
            self.assertEqual(launcher.command_for(selected)[0], "-m")
            self.assertEqual(launcher.read(work / "grid.json")[selected.index],
                             ["8b-dspark", "lcb", 0, 880])

    def test_both_modes_use_only_native_drafters(self):
        root = self.work / "weights"
        paths = launcher.checkpoint_layout()
        self.assertFalse(any("/adapter/" in key or key.endswith("selected.safetensors")
                             for key in paths | set(dict(launcher.drafter_metadata()))))
        for key in paths:
            (root / key).mkdir(parents=True, exist_ok=True)
        for action in ("grid", "two-gpu"):
            args = SimpleNamespace(action=action, checkpoint_dir=root, checkpoints=None)
            self.assertEqual(set(dict(launcher.checkpoint_sources(args))), paths)
        for pair, cfg in model_plan()["pairs"].items():
            self.assertEqual(probe_spec(pair)["draft"], cfg["native"])
            self.assertNotIn("capture_checkpoint", probe_spec(pair))
            self.assertNotIn("adaptive", cfg)
            self.assertTrue(cfg["context_tap"])
        dspark = model_plan()["pairs"]["8b-dspark"]
        self.assertIn("-pairfitprobe-", dspark["variant"])
        self.assertEqual(calibration_id("8b-dspark", dspark["context_tap"]), "16772478")

    def test_context_fits_for_published_schedules(self):
        pairs = model_plan()["pairs"]
        used = set()

        def check(pair, tap):
            fit_id = calibration_id(pair, tap)
            fit = context_fit(fit_id)
            entry = fit["estimates"][str(tap)] if "estimates" in fit else fit
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            if tap == pairs[pair]["context_tap"]:
                self.assertEqual(fit.get("context_point", "layer_output"), "layer_output")
            used.add(fit_id)

        for pair, cfg in pairs.items():
            check(pair, cfg["context_tap"])
        for task in launcher.read(self.work / "whole.json"):
            opts = task["opts"]
            pair = opts["STOCK_PAIR"]
            check(pair, int(opts.get("STOCK_CONTEXT_TAP", pairs[pair]["context_tap"])))
            if "STOCK_B16_FIRST_H29" in opts:
                check(pair, 29)
            if "STOCK_FIT_TAIL_CONTEXT" in opts:
                check(pair, 32)
        self.assertEqual(used, set(launcher.read(launcher.INPUTS / "context_fits.json")))
        self.assertEqual(len(used), 9)
        self.assertEqual(sum(k.startswith("context/") for k in launcher.checkpoint_layout()), 9)

    def test_model_and_probe_settings(self):
        plan = model_plan()
        for pair, preset in launcher.read(launcher.MODEL_PRESETS).items():
            spec = probe_spec(pair)
            for key in ("variant", "context_tap"):
                self.assertEqual(plan["pairs"][pair][key], preset[key])
            self.assertEqual(spec["layers"], [plan["probe_layers"][pair]])
            self.assertEqual(set(preset["candidates"]), set(BUDGETS))
        self.assertEqual(probe_spec("4b-dflash")["draft"], plan["pairs"]["4b-dflash"]["native"])
        self.assertEqual(probe_spec("4b-dflash")["block_size"], 8)

    def test_prepare_rejects_changed_prompt(self):
        root = self.work.parent
        (root / "prompt_hashes.json").write_text(json.dumps({"prompt": "0" * 64}))
        (root / "prompt").write_text("changed")
        with patch.object(launcher, "REPO", root), patch.object(launcher, "INPUTS", root):
            with self.assertRaisesRegex(ValueError, "Prompt data differs"):
                launcher.prepare(root / "other")
        self.assertFalse((root / "other").exists())
