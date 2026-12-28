"""Offline tests for the local Qwen command line and per-sample accounting."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import run_qwen_local as local


class LocalBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base = root / "our_bmk" / "test"
        self.base.parent.mkdir()
        for n in ("01", "03", "08"):
            d = root / n
            d.mkdir()
            (d / "prompt.txt").write_text("Move the cube.")
            Image.new("RGB", (16, 16), "blue").save(d / "first_frame.png")
        self.enterContext(patch.object(local, "ROOT", root))
        self.enterContext(patch.dict(os.environ, VC_OPENVID_ROOT=str(root)))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.preflight = self.enterContext(patch.object(local.g, "blender_preflight", return_value={"ok": True}))
        self.check = self.enterContext(patch.object(local, "check"))
        self.run_one = self.enterContext(patch.object(local.adapter, "run_one", side_effect=self.simulate))
        self.status = {}

    def simulate(self, base, number, cfg, preflight):
        self.assertTrue(cfg["enhancement"]["enabled"])
        self.assertEqual(cfg["agent"]["step_limit"], 40)
        self.assertIs(preflight, self.preflight.return_value)
        directory = base / number
        directory.mkdir()
        status = self.status.get(number, "accepted")
        if status == "accepted":
            (directory / "output.mp4").touch()
        return status

    def test_single_and_multiple(self):
        for name, ids in [("one", ["01"]), ("many", ["08", "01", "03"])]:
            with self.subTest(name=name):
                self.assertEqual(local.main(["--run-id", name, *ids]), 0)
                self.preflight.assert_called_once()
                self.check.assert_called_once()
                self.assertEqual([c.args[1] for c in self.run_one.call_args_list], ids)
                for number in ids:
                    d = self.base.parent / name / number
                    self.assertTrue(json.loads((d / "timing.json").read_text())["published"])
                self.preflight.reset_mock()
                self.check.reset_mock()
                self.run_one.reset_mock()

    def test_failures_and_timing(self):
        self.status.update({"03": "LimitsExceeded", "01": "ProtocolError"})
        self.assertEqual(local.main(["--run-id", "test", "03", "01", "08"]), 1)
        self.assertEqual([c.args[1] for c in self.run_one.call_args_list], ["03", "01"])
        for number in ("03", "01"):
            self.assertFalse(json.loads((self.base / number / "timing.json").read_text())["published"])
        self.assertFalse((self.base / "08").exists())

    def test_check_and_invalid_batches(self):
        local.main(["--check"])
        self.check.assert_called_once()
        for args in ([], ["01"], ["--check", "01"], ["--run-id", "test"],
                     ["--run-id", "test", "09"], ["--run-id", "test", "01", "01"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                local.main(args)
            self.assertEqual(exc.exception.code, 2)
        with self.assertRaises(ValueError):
            local.main(["--run-id", "test", "01", "02"])
        self.assertFalse(self.base.exists())
        self.base.mkdir()
        with self.assertRaises(FileExistsError):
            local.main(["--run-id", "test", "01"])
        self.preflight.assert_not_called()
        self.run_one.assert_not_called()
