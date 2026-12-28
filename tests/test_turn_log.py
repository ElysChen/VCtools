"""Compare exported turns with the requests observed at both API boundaries."""
import base64
import json
import os
from unittest.mock import patch

import httpx
from PIL import Image
import run_qwen_local as local
from test_prompt_enhance import Offline, Response, action, enhanced
from video_coder_harness import generate as g
from video_coder_harness.models import image_data_url


def load(path):
    return json.loads(path.read_text())


def restore(turn):
    images = load(turn / "input/images.json")
    request = load(turn / "input/request.json")
    for marker, meta in images.items():
        data = base64.b64encode((turn / meta["path"]).read_bytes()).decode()
        url = f'data:{meta["mime"]};base64,{data}'
        request = json.loads(json.dumps(request).replace(json.dumps(marker), json.dumps(url)))
    return request


def message(text):
    return dict(type="message", role="assistant", content=[dict(type="output_text", text=text)])


class TestTurnLog(Offline):
    def setUp(self):
        super().setUp()
        self.root = self.d / "run/tasks/synthetic/run01"

    def test_responses_window_and_commands(self):
        self.cfg["agent"]["step_limit"] = 8
        answers = [action("wc -l main.py" if n % 2 else f"echo x={n} > main.py", n)
                   for n in range(8)]
        answers[0]["output"].insert(0, message("先创建文件。"))
        answers[0]["output"] += action("cat main.py", 99)["output"]
        _, calls, _ = self.run_fake([enhanced()] + answers)
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(list(self.root.iterdir())), 8)
        for i, call in enumerate(calls[1:], 1):
            turn = self.root / f"{i:02d}"
            request = restore(turn)
            self.assertEqual(request["input"], call.kwargs["input"])
            self.assertEqual(request["tools"], call.kwargs["tools"])
            self.assertNotIn("api_base", request)
            self.assertEqual(load(turn / "output/response.json")["output"], answers[i-1]["output"])
        first = load(self.root / "01/output/response.json")
        self.assertEqual(first["text"], "先创建文件。")
        self.assertEqual(first["commands"], ["echo x=0 > main.py", "cat main.py"])

    def test_format_error_and_retry(self):
        self.cfg["agent"]["step_limit"] = 2
        bad = Response(object="response", status="completed", output=[message("Missing call")])
        _, calls, _ = self.run_fake([enhanced(), bad, TimeoutError(), action("wc -l main.py", 1)])
        first = load(self.root / "01/output/response.json")
        self.assertEqual((first["text"], first["error"], first["commands"]),
                         ("Missing call", "FormatError", []))
        self.assertEqual(restore(self.root / "02")["input"], calls[-1].kwargs["input"])
        self.assertEqual(load(self.root / "02/output/response.json")["attempts"], 2)
        self.assertFalse((self.root / "03").exists())

    def test_no_billed_retry_on_disk_error(self):
        with patch("video_coder_harness.turn_log._write", side_effect=OSError()):
            r, calls, _ = self.run_fake([enhanced(), action("env", 1)])
        self.assertEqual((r["exit_status"], len(calls)), ("TurnLogError", 1))

    def test_raw_prompt_malformed_tool_and_no_response(self):
        self.cfg["enhancement"]["enabled"] = False
        self.cfg["agent"]["step_limit"] = 2
        broken = action("env", 1)
        broken["output"][0]["arguments"] = "{broken"
        broken["output"].insert(0, message("Inspect the workspace."))
        _, calls, _ = self.run_fake([broken] + [TimeoutError("private") for _ in range(3)])
        self.assertEqual(restore(self.root / "01")["input"], calls[0].kwargs["input"])
        first = load(self.root / "01/output/response.json")
        self.assertEqual(first["output"], broken["output"])
        self.assertEqual(first["commands"], [])
        last = load(self.root / "02/output/response.json")
        self.assertEqual((last["status"], last["attempts"], last["output"]), ("error", 3, []))
        self.assertNotIn("private", str(last))

    def test_local_chat_adapter(self):
        preview = self.d / "preview.jpg"
        Image.new("RGB", (16, 16), "blue").save(preview)
        ref, frame = image_data_url(self.task.images[0]), image_data_url(preview)
        items = [
            dict(role="system", content="rules"),
            dict(role="user", content=[dict(type="input_image", image_url=ref)]),
            action("run_blender main.py", 1),
            dict(type="function_call_output", call_id="c1", output=[
                dict(type="input_text", text="Preview"),
                dict(type="input_image", image_url=frame),
                dict(type="input_image", image_url=ref)]),
        ]
        reply = dict(choices=[dict(finish_reason="tool_calls", message=dict(
            content="Read the scene.", tool_calls=[dict(id="next", type="function",
            function=dict(name="bash", arguments=json.dumps(dict(command="cat main.py"))))]))])
        root = self.d / local.__name__ / "run01"
        model = g.get_model(config=local.config()["model"])
        wrapped = g.BudgetedModel(model, g.CallBudget(1), turn_log=g.TurnLog(root))
        with patch.dict(os.environ, OPENAI_API_KEY="synthetic-key"), \
             patch("httpx.post", return_value=httpx.Response(200, json=reply)) as post, \
             patch.object(model, "_calculate_cost", return_value={"cost": 0}):
            wrapped.query(items)
        turn = root / "01"
        body = post.call_args.kwargs["json"]
        self.assertEqual(restore(turn), body)
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertFalse(post.call_args.kwargs["trust_env"])
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        tool = body["messages"][-1]
        self.assertEqual((tool["role"], tool["tool_call_id"]), ("tool", "c1"))
        self.assertEqual([p["image_url"]["url"] for p in tool["content"] if p["type"] == "image_url"],
                         [frame, ref])
        request = (turn / "input/request.json").read_text()
        self.assertNotIn("base64", request)
        self.assertNotIn("synthetic-key", request)
        self.assertEqual([v["path"] for v in load(turn / "input/images.json").values()],
                         ["image/01.png", "image/02.jpg", "image/03.png"])
        output = load(turn / "output/response.json")
        self.assertEqual((output["text"], output["commands"]), ("Read the scene.", ["cat main.py"]))
