import base64
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from sft import export_turns as e


def call(i, command="check_script main.py"):
    return {"type": "function_call", "call_id": str(i), "name": "bash",
            "arguments": json.dumps({"command": command})}


def text(s):
    return {"type": "input_text", "text": s}


def image(s):
    return {"type": "input_image", "image_url": s}


def feedback(i, preview=False):
    parts = [text("[image 1 attached below]"), image("preview")] if preview else "done"
    return {"type": "function_call_output", "output": parts, "call_id": str(i)}


class ExportTests(unittest.TestCase):
    def test_preserve_command_and_strip_teacher_only_data(self):
        command = "cat > main.py <<'EOF'\nprint('测试\\\\')\nEOF"
        reasoning = {"type": "reasoning", "encrypted_content": "internal"}
        msg = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Edit"}]}
        result = e.to_chat([reasoning, msg, call(1, command), feedback(1, True)], lambda x: x)
        self.assertNotIn("internal", e.json_line(result))
        self.assertEqual(result[0]["content"], "Edit")
        self.assertEqual(result[0]["tool_calls"][0]["function"]["arguments"], {"command": command})
        self.assertEqual(result[1]["role"], "tool")
        self.assertEqual(result[1]["content"][1]["image"], "preview")
        with self.assertRaises(e.Rejected):
            e.to_chat([call(1), feedback(2)], lambda x: x)
        with self.assertRaises(e.Rejected):
            e.action([call(1), call(2)])

    def test_preview_outside_window_and_format_correction(self):
        history = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        for i in range(6):
            history.extend([{"object": "response", "output": [call(i)]}, feedback(i, i == 0)])
        history.append({"role": "user", "content": [text("retry")],
                        "extra": {"interrupt_type": "FormatError"}})
        ctx = {"workspace_parts": [text("current"), text("old preview")], "recent_indices": list(range(4, 14)),
               "latest_preview_index": 3, "correction_index": 14}
        items = e.expected_input(history, ctx)
        chat = e.to_chat(items, lambda x: x)
        self.assertEqual(chat[2]["content"][-1], {"type": "image", "image": "preview"})
        self.assertEqual(chat[-1], {"role": "user", "content": "retry"})
        self.assertEqual([m["tool_call_id"] for m in chat if m["role"] == "tool"], list("12345"))
        history[13] = feedback(5, True)
        history[11] = feedback(4, True)
        with self.assertRaises(e.Rejected):
            e.expected_input(history, ctx)
        ctx["latest_preview_index"] = 13
        chat = e.to_chat(e.expected_input(history, ctx), lambda x: x)
        self.assertEqual(chat[-4]["content"], "[earlier image omitted]")
        self.assertEqual(chat[-2]["content"][-1]["image"], "preview")

    def test_stable_splits_and_no_cross_split_recaption(self):
        def group(frame, prompt):
            return e.group_key({"input_sha256": {"images": [frame], "text": prompt}})
        self.assertEqual(group("frame", "a"), group("frame", "b"))
        first = e.split_groups({"a", "b", "c"}, 0.2, 10, [])
        self.assertEqual(list(first.values()).count("val"), 1)
        pinned = [{"group_id": k, "split": v} for k, v in first.items()]
        second = e.split_groups({"a", "b", "c", "d"}, 0.5, 99, pinned)
        self.assertTrue(first.items() <= second.items())
        with self.assertRaises(e.Rejected):
            e.split_groups(set(first), 0.2, 10, pinned + [{"group_id": "a", "split": "bad"}])

    def test_snapshot_cross_check_and_image_paths(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            for part in ("input", "image", "output"):
                (d / part).mkdir()
            stream = BytesIO()
            Image.new("RGB", (1, 1)).save(stream, "PNG")
            data = stream.getvalue()
            (d / "image/01.png").write_bytes(data)
            data_url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
            system = {"role": "system", "content": "S"}
            history = [system, {"role": "user", "content": [image(data_url)]}]
            req = {"tools": [e.ASTRA_TOOL], "input": [
                system, {"role": "user", "content": [image("<image_01>")]}]}
            ctx = {"recent_indices": [], "workspace_parts": None, "latest_preview_index": None,
                   "correction_index": None}
            target = {"output": [call(42)], "status": "completed", "extra": {"input_context": ctx}}
            (d / "input/request.json").write_text(e.json_line(req))
            (d / "input/images.json").write_text(e.json_line({
                "<image_01>": {"path": "image/01.png", "mime": "image/png"}}))
            (d / "output/response.json").write_text(e.json_line({"output": [call(42)], "status": "ok",
                                                               "attempts": 2}))
            chat, images, files = e.load_turn(d, history, target, e.digest(data))
            self.assertEqual(chat[-1]["content"], "")
            self.assertEqual(images, list(files))
            self.assertEqual(len(chat), 3)
            with self.assertRaises(e.Rejected):
                e.load_turn(d, history, target, "bad")
            with self.assertRaises(e.Rejected):
                e.load_turn(d, [{"role": "system", "content": "changed"}, history[1]], target, e.digest(data))
            with self.assertRaises(e.Rejected):
                e.inside(d, "..")
            (d / "image/01.png").unlink()
            with self.assertRaises(FileNotFoundError):
                e.load_turn(d, history, target, e.digest(data))

    def test_submit_without_normal_feedback_and_nonzero(self):
        submit = e.action([call(4, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")])
        history = [{}, {"role": "exit", "extra": {"exit_status": "Submitted"}}]
        self.assertIsNone(e.return_code(history, 0, submit))
        with self.assertRaises(e.Rejected):
            e.return_code(history, 0, e.action([call(4)]))
        history[1] = {**feedback(4), "extra": {"returncode": 1}}
        self.assertEqual(e.return_code(history, 0, e.action([call(4)])), 1)


if __name__ == "__main__":
    unittest.main()
