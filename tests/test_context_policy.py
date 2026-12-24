"""No live model or credentials. Test the exact window passed to both adapters."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from video_coder_harness.context_policy import build_context
from run_siliconflow import chat_messages
from minisweagent.models.litellm_response_model import LitellmResponseModel


class TestWindow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.source = "# full code\n" * 1400
        self.history = [dict(role="system", content="rules"), dict(role="user", content=[
            dict(type="input_text", text="LAYOUT"), dict(type="input_image", image_url="REF")])]
        self.previews = []

    def add(self, index, render=False, ok=True, name="main.py"):
        call = str(index)
        self.history.append(dict(object="response", output=[
            dict(type="function_call", call_id=call, name="bash", arguments='{"command":"ls"}')]))
        output = '{"output":"feedback"}'
        if render:
            self.previews.append(dict(call_id=call, script=name, ok=ok,
                                       script_sha256=sha256(self.source.encode()).hexdigest()))
            output = [dict(type="input_text", text='{"output":"[image 1 attached below]"}'),
                      dict(type="input_text", text="Frame 1"),
                      dict(type="input_image", image_url="IMG" + call)]
        self.history.append(dict(type="function_call_output", output=output, call_id=call))

    def check(self, expected):
        before = deepcopy(self.history)
        selected = build_context(self.history, self.path, self.previews)
        self.assertEqual(self.history, before)
        flat = LitellmResponseModel._prepare_messages_for_api(None, selected)
        chat = chat_messages(flat)
        urls = [p["image_url"]["url"] for m in chat if isinstance(m["content"], list)
                for p in m["content"] if p["type"] == "image_url"]
        self.assertEqual(urls, ["REF", expected])
        self.assertEqual([x["tool_call_id"] for x in chat if x["role"] == "tool"],
                         [c["id"] for m in chat for c in m.get("tool_calls", [])])
        return selected, chat

    def test_latest_and_stale(self):
        p = self.path / "main.py"
        p.write_text(self.source)
        self.add(1, True)
        self.add(2, True, False)
        window, _ = self.check("IMG2")
        self.assertIn(self.source, window[2]["content"][0]["text"])
        self.assertIn("matches current", str(window[2]))
        self.assertIn("failed", str(window[2]))
        self.assertNotIn("attached below", window[4]["output"])
        for i in range(3, 9):
            self.add(i)
        p.write_text("replacement")
        window, chat = self.check("IMG2")
        self.assertIn("STALE", str(window[2]))
        self.assertEqual([m["tool_call_id"] for m in chat if m["role"] == "tool"], list("45678"))
        self.add(9, True, name="debug.py")
        p.unlink()
        window, _ = self.check("IMG9")
        self.assertIn("other script", str(window[2]))
        self.assertIn("does not exist", str(window[2]))

    def test_corrections_do_not_evict_bash(self):
        for i in range(5):
            self.add(i, i==0)
        self.history.append(dict(role="user", content=[dict(type="input_text", text="retry")],
                                 extra=dict(interrupt_type="FormatError")))
        window, chat = self.check("IMG0")
        self.assertEqual(len([x for x in chat if x["role"]=="tool"]), 5)
        self.assertEqual(window[-1], self.history[-1])

