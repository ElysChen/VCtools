"""Offline reference binding checks with a synthetic 2D region."""
from unittest.mock import patch
from pathlib import Path
import shutil
from test_prompt_enhance import Offline, enhanced, action
from video_coder_harness import reference_layout as ref
from video_coder_harness.tasks import file_sha256


def example(image, dest):
    data = dict(IMAGE={"width":32,"height":32}, CAMERA={}, OBJECTS={"obj_01":{}},
                RELATIONS=[], BLENDER_LAYOUT={})
    (dest/ref.LAYOUT).write_text(ref.encode(data))
    shutil.copy(image, dest/ref.ANNOTATED)
    return data


class TestReference(Offline):
    def test_same_data(self):
        with patch.object(ref, "RUNTIME", self.d), patch.object(ref, "PYTHON", Path(__file__)), \
                patch.object(ref, "analyze", side_effect=example):
            r, calls, t = self.run_fake([enhanced(), action("env", 1)])
        td = self.d / "run/tasks/synthetic"
        layout = (td/"reference"/ref.LAYOUT).read_text()
        a, b = [c.kwargs["input"][1]["content"] for c in calls]
        self.assertEqual([v["type"] for v in a].count("input_image"), 2)
        self.assertEqual([v["type"] for v in b].count("input_image"), 1)
        self.assertIn(layout, a[2]["text"])
        self.assertIn(layout, b[0]["text"])
        self.assertNotIn(self.task.prompt, b[0]["text"])
        self.assertFalse((td/"workspace"/"main.py").exists())
        proof = r["enhancement"]["reference"]
        digest = file_sha256(Path(self.task.images[0]))
        self.assertEqual(ref.verify(td, digest, proof), layout)
        with self.assertRaises(ValueError):
            ref.verify(td, "different", proof)
        (td/"reference"/ref.LAYOUT).write_text("changed")
        with self.assertRaises(ValueError):
            ref.verify(td, digest, proof)

    def test_no_image_processor(self):
        with patch.object(ref, "PYTHON", self.d/"missing"):
            r, calls, t = self.run_fake([enhanced(), action("env", 1)])
        self.assertEqual(r["enhancement"]["reference"]["status"], "unavailable")
        self.assertIn("No measurements", calls[1].kwargs["input"][1]["content"][0]["text"])
        self.assertEqual(len(calls), 2)

