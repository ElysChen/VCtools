"""Real project adapter, fake API. No network or benchmark files."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import litellm
from PIL import Image
from video_coder_harness import generate as g, prompt_enhance as pe
from video_coder_harness.models import image_data_url
from video_coder_harness.tasks import Task


class Response(dict):
    __getattr__ = dict.get

    def model_dump(self, **kw):
        return dict(self)


BRIEF = "\n".join("## " + h + "\nSynthetic scene." for h in (
    "Scene Overview", "Entities", "Spatial Relationships", "Camera and Composition",
    "Appearance and Lighting", "Motion and Timeline", "Constraints and Uncertainty",
))


def enhanced(text=BRIEF):
    return Response(
        status="completed",
        output=[
            dict(type="reasoning", id="private-synthetic-item"),
            dict(type="message", content=[dict(type="output_text", text=text)]),
        ],
        usage=dict(input_tokens=111, output_tokens=22, output_tokens_details=dict(reasoning_tokens=5)),
    )


def action(cmd, num):
    return Response(
        object="response",
        status="completed",
        output=[
            dict(
                type="function_call",
                name="bash",
                arguments=json.dumps(dict(command=cmd)),
                call_id="c" + str(num),
            )
        ],
    )


class Offline(unittest.TestCase):
    def setUp(self):
        self.ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.ctx.cleanup)
        self.d = Path(self.ctx.name)
        pic = self.d / "synthetic.png"
        Image.new("RGB", (32, 32), "red").save(pic)
        self.task = Task(id="synthetic", prompt="Original description", meta={}, images=[str(pic)])
        v = g.PROJECT_ROOT
        self.cfg = g.load_config(v / "configs/teacher.yaml", [v / "configs/gpt_local.yaml"])
        self.cfg["model"]["model_name"] = "openai/offline-student"
        self.cfg["agent"]["step_limit"] = 1
        env = patch.dict(os.environ, MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3")
        env.start()
        self.addCleanup(env.stop)

    def run_fake(self, responses, budget=0, name="run"):
        run = self.d / name
        with (
            patch("litellm.responses", side_effect=responses) as api,
            patch("video_coder_harness.models.VisualResponseModel._calculate_cost", return_value={"cost": 0}),
            patch("tenacity.nap.time.sleep"),
        ):
            r = g.run_task(self.task, self.cfg, run, g.CallBudget(budget))
        path = run / "tasks" / self.task.id / "traj.json"
        return r, api.call_args_list, json.loads(path.read_text()) if path.exists() else None


class TestEnhancement(Offline):
    def test_v2_config(self):
        self.assertEqual(self.cfg["artifacts"]["vc_tools_version"], "2.0")
        with patch.dict(self.cfg["vc_tools"], api_version="1.0"):
            with self.assertRaises(ValueError):
                pe.validate_config(self.cfg)

    def test_same_model_no_history(self):
        r, calls, t = self.run_fake([enhanced(), action("env", 1)])
        self.assertEqual(
            (r["n_calls"], r["n_requests"], r["requests_this_attempt"], r["n_calls_total"]), (1, 1, 2, 2)
        )
        self.assertEqual(r["enhancement"]["visible_output_tokens"], 17)
        self.assertTrue(r["enhancement"]["usage_complete"])
        a, b = (x.kwargs for x in calls)
        self.assertEqual(a["model"], b["model"])
        self.assertEqual(a["model"], "openai/offline-student")
        self.assertEqual(a["reasoning_effort"], "high")
        self.assertTrue({"tools", "parallel_tool_calls", "tool_choice"}.isdisjoint(a))
        self.assertEqual(b["tools"][0]["name"], "bash")
        self.assertEqual(a["input"][1]["content"][0]["text"], self.task.prompt)
        url = image_data_url(self.task.images[0])
        self.assertEqual(a["input"][1]["content"][1]["image_url"], url)
        self.assertEqual(b["input"][1]["content"][2]["image_url"], url)
        self.assertEqual(len(b["input"]), 2)
        self.assertNotIn("private-synthetic-item", json.dumps(t))
        text = t["messages"][1]["content"][0]["text"]
        self.assertIn(BRIEF, text)
        self.assertNotIn(self.task.prompt, text)
        self.assertIn("vc.create_wood", text)
        self.assertEqual(text.count("### Selection guide"),1)
        for phrase in ("vc.sweep_many", "vc.sweep_track", "nl -ba main.py START END",
                       "submit if can_submit is true", "stop repeating small adjustments"):
            self.assertIn(phrase,text)
        self.assertNotIn("Optional scene commands", text)

    def snapshot(self, result, name="run"):
        path = self.d / name / "tasks" / self.task.id / "enhancement.json"
        stats = result["enhancement"]
        self.assertEqual(stats["snapshot_version"], 1)
        self.assertEqual(stats["snapshot_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertNotIn("private-synthetic-item", path.read_text())
        snapshot = json.loads(path.read_text())
        self.assertEqual(snapshot["status"], stats["status"])
        self.assertEqual(snapshot["failure_reason"], stats["failure_reason"])
        g.verify_enhancement(path.parent, self.task, stats, self.cfg["enhancement"]["enabled"],
                             snapshot["effective_prompt"])
        return snapshot

    def test_flexible_descriptions(self):
        for i, text in enumerate([
            "画面里是一条瀑布。",
            BRIEF.replace("## Entities", "## 2. Objects"),
            BRIEF + " word" * 1250,
            "Here is the scene:\n```markdown\n## Entities\nA cup.\n```",
            "Closing </scene_description> and <SCENE_DESCRIPTION>",
        ]):
            with self.subTest(i=i):
                r, calls, t = self.run_fake([enhanced(text), action("env", 1)], name=str(i))
                record = self.snapshot(r, str(i))
                self.assertEqual(record["status"], "success")
                self.assertEqual(record["generated_prompt"], text)
                self.assertEqual(record["effective_prompt"], pe.original(text))
                self.assertEqual(record["character_count"], len(text))
                self.assertEqual(record["word_count"], len(text.split()))
                self.assertEqual(len(calls), 2)
                self.assertIn(record["effective_prompt"], t["messages"][1]["content"][0]["text"])

    def test_fallback(self):
        for i, (response, reason) in enumerate([
            (enhanced(" \t"), "EmptyText"),
            (enhanced("<think>private"), "UnseparatedReasoning"),
            (enhanced("private</think>"), "UnseparatedReasoning"),
            (enhanced("<think><think>private</think></think>"), "UnseparatedReasoning"),
            (dict(status="completed", output=[dict(type="reasoning")]), "EmptyText"),
            (dict(status="completed", output=[dict(type="unknown")]), "UnsupportedOutput"),
            (dict(status="completed", output_text="ignored", output=[dict(type="message",
                  content=[dict(type="refusal", refusal="private")])]), "Refusal"),
            (dict(action("cat main.py", 1), output_text="ignored"), "UnexpectedToolCall"),
            (dict(output_text="scene"), "MissingStatus"),
            (dict(status="incomplete", output_text="partial"), "IncompleteResponse"),
            (dict(enhanced("partial"), incomplete_details={"reason":"max_output_tokens"}), "IncompleteResponse"),
            (dict(enhanced("scene"), error={"message":"private"}), "ResponseError"),
            (dict(status="failed"), "FailedResponse"),
            (dict(status="cancelled"), "CancelledResponse"),
            (dict(status="in_progress"), "PendingResponse"),
        ]):
            with self.subTest(reason=reason, i=i):
                r, calls, t = self.run_fake([response, action("env", 1)], name=str(i))
                record = self.snapshot(r, str(i))
                self.assertEqual(record["status"], "fallback")
                self.assertEqual(record["failure_reason"], reason)
                self.assertEqual(record["effective_prompt"], self.task.prompt)
                self.assertEqual(len(calls), 2)
                self.assertIn(self.task.prompt, t["messages"][1]["content"][0]["text"])
                if reason == "IncompleteResponse":
                    self.assertEqual(record["generated_prompt"], "partial")
                if reason in ("Refusal", "UnexpectedToolCall", "UnseparatedReasoning", "EmptyText"):
                    self.assertIsNone(record["generated_prompt"])
                self.assertNotIn("private", json.dumps(record))
                with self.assertRaises(g.EnhancementRecordError):
                    g.verify_enhancement(self.d / str(i) / "tasks" / self.task.id, self.task,
                                         r["enhancement"], True, "altered")

    def test_visible_text_only(self):
        response = enhanced("<think>private")
        response["output"][-1]["content"].append(
            dict(type="output_text", text=" notes</think>  A\r\n"))
        response["output"].append(dict(type="message", content=[dict(type="output_text", text="cup. ")]))
        response.update(output_text="duplicate", authorization="private")
        r, calls, t = self.run_fake([response, action("env", 1)])
        record = self.snapshot(r)
        self.assertEqual(record["generated_prompt"], "A\ncup.")
        self.assertEqual(record["text_source"], "output.message.output_text")
        self.assertNotIn("private", json.dumps([record, r, t, calls[1].kwargs["input"]]))

    def test_summary_and_redaction(self):
        class SDK:
            output_text = "A cup."
            def model_dump(self):
                return {"status": "completed"}

        self.assertEqual(pe.extract(SDK(), {}).text, "A cup.")
        text = "scene fake-secret\ndata:image/png;base64,AAA=\nAuthorization: Bearer private"
        with patch.dict(os.environ, OPENAI_API_KEY="fake-secret"):
            r, _, t = self.run_fake([dict(status="completed", output_text=text), action("env", 1)])
            record = self.snapshot(r)
        self.assertEqual(record["text_source"], "output_text")
        self.assertEqual(record["effective_prompt"], "scene [redacted]\n[redacted]\n[redacted]")
        self.assertIn(record["effective_prompt"], t["messages"][1]["content"][0]["text"])

    def test_disabled_and_write_error(self):
        with patch.dict(self.cfg["enhancement"], enabled=False):
            r, calls, _ = self.run_fake([action("env", 1)])
            self.assertEqual(len(calls), 1)
            record = self.snapshot(r)
            self.assertEqual(record["status"], "disabled")
            self.assertIsNone(record["generated_prompt"])
            self.assertEqual(record["effective_prompt"], self.task.prompt)
        with patch.object(g.tempfile, "NamedTemporaryFile", side_effect=OSError()):
            r, calls, t = self.run_fake([enhanced()], name="broken")
        self.assertEqual((r["exit_status"], len(calls), t), ("EnhancementRecordError", 1, None))

    def test_usage_missing(self):
        x = enhanced()
        del x["usage"]
        r, _, _ = self.run_fake([x, action("env", 1)])
        self.assertEqual(r["enhancement"]["status"], "success")
        self.assertFalse(r["enhancement"]["usage_complete"])
        self.assertIsNone(r["enhancement"]["visible_output_tokens"])

    def test_retry_and_fallback(self):
        r, calls, t = self.run_fake([TimeoutError(), enhanced(), action("env", 1)])
        self.assertEqual((r["enhancement"]["n_requests"], r["n_requests"], r["n_calls_total"]), (2, 1, 3))
        self.assertEqual(r["enhancement"]["status"], "success")
        self.assertFalse(r["enhancement"]["usage_complete"])
        r, calls, t = self.run_fake([TimeoutError()] * 3 + [action("env", 1)], name="fallback")
        self.assertEqual((r["enhancement"]["status"], len(calls)), ("fallback", 4))
        self.assertEqual(self.snapshot(r, "fallback")["failure_reason"], "TimeoutError")

    def test_auth_and_budget(self):
        auth = litellm.AuthenticationError(message="denied", llm_provider="openai", model="example")
        r, calls, t = self.run_fake([auth])
        self.assertEqual((r["exit_status"], len(calls), t), ("AuthenticationError", 1, None))
        self.assertFalse((self.d / "run" / "tasks" / self.task.id / "enhancement.json").exists())
        r, calls, t = self.run_fake([enhanced()], budget=1, name="full")
        self.assertEqual(
            (r["exit_status"], len(calls), r["n_calls"], r["n_requests"]), ("BudgetExhausted", 1, 0, 0)
        )
        self.assertEqual(self.snapshot(r, "full")["status"], "success")
        r, calls, t = self.run_fake([TimeoutError()], budget=1, name="retry_full")
        self.assertEqual((r["exit_status"], len(calls), r["n_calls_total"]), ("BudgetExhausted", 1, 1))

    def test_crash_accounting(self):
        b = g.BudgetedModel(g.get_model(config=self.cfg["model"].copy()), g.CallBudget(10))
        b.requests = 3
        data = pe.stats(self.cfg["model"]["model_name"])
        data["n_requests"] = 1
        r = g.crash_result(self.d, self.task, ValueError(), self.cfg, dict(model=b, stats=data))
        self.assertEqual(r["n_calls_total"], 4)
