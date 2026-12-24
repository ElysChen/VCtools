"""Exercise actual messages passed to the API adapter, including errors and retries."""

import json
from test_prompt_enhance import Offline, Response, action, enhanced
from video_coder_harness.turn_budget import turn_state
from video_coder_harness import generate as g


class TestBudget(Offline):
    def test_numbered_read_and_edit_feedback(self):
        commands = ["cat > main.py <<'EOF'\nx = 1\n\ny = 2\nEOF",
                    "nl -ba main.py 2 3", "sed -i '1cfoo=1\\\nbar=2' main.py", "wc -l main.py"]
        self.cfg["agent"]["step_limit"] = len(commands)
        r, calls, t = self.run_fake([enhanced()] + [action(s,i) for i,s in enumerate(commands,1)])
        self.assertEqual((len(calls),r["n_calls"]), (5,4))
        outputs = [json.loads(m["output"]) for m in t["messages"] if m.get("type")=="function_call_output"]
        self.assertIn("     2\t\n     3\ty = 2", outputs[1]["output"])
        self.assertIn("Line offset: +1", outputs[2]["output"])
        self.assertEqual(outputs[2],json.loads(calls[4].kwargs["input"][-1]["output"]))
        self.assertEqual(outputs[2]["turn_budget"]["remaining_including_next"],1)

    def test_all_turns(self):
        self.cfg["agent"]["step_limit"] = 100

        def cmd(i):
            return (
                "cat > main.py <<'EOF'\n" + "x=0\n" * (1 + i % 2 * 10) + "EOF" if i % 2 else "wc -l main.py"
            )

        r, calls, t = self.run_fake([enhanced()] + [action(cmd(i), i) for i in range(1, 101)])
        self.assertEqual((r["n_calls"], len(calls), r["exit_status"]), (100, 101, "LimitsExceeded"))
        self.assertIn("Turn 1/100.", calls[1].kwargs["input"][1]["content"][0]["text"])
        for i in range(2, 101):
            out = calls[i].kwargs["input"][-1]["output"]
            self.assertEqual(json.loads(out)["turn_budget"], turn_state(100, i - 1, False))
        self.assertIsNone(json.loads(t["messages"][-2]["output"])["turn_budget"]["next_turn"])
        self.assertEqual(turn_state(100, 90, False)["priority"], "finish")
        self.assertEqual(turn_state(100, 96, True)["priority"], "submit")
        self.assertIsNone(turn_state(0, 1, True)["remaining_including_next"])

    def test_format_and_retry(self):
        self.cfg["agent"]["step_limit"] = 3
        r, calls, t = self.run_fake(
            [
                enhanced(),
                Response(object="response", status="completed", output=[]),
                TimeoutError("synthetic"),
                action("env", 2),
                action("env", 3),
            ]
        )
        self.assertEqual((r["n_calls"], r["n_requests"], r["n_format_errors"]), (3, 4, 1))
        self.assertEqual(calls[2].kwargs["input"], calls[3].kwargs["input"])
        correction = calls[3].kwargs["input"][-1]["content"][0]["text"]
        self.assertEqual(json.loads(correction.split("turn_budget: ")[-1]), turn_state(3, 1, False))
        self.assertEqual(
            json.loads(calls[4].kwargs["input"][-1]["output"])["turn_budget"], turn_state(3, 2, False)
        )

    def test_multi_runs_sequentially_in_one_turn(self):
        self.cfg["agent"]["step_limit"] = 2
        m = action("echo x=1 > main.py", 1)
        m["output"] += action("wc -l main.py", 2)["output"]
        r, calls, t = self.run_fake([enhanced(), m, action("env", 3)])
        self.assertEqual(r["n_calls"], 2)
        results = calls[-1].kwargs["input"][-2:]
        self.assertIn("1 main.py", json.loads(results[-1]["output"])["output"])
        for item in results:
            observation = json.loads(item["output"])
            self.assertEqual(observation["returncode"], 0)
            self.assertEqual(observation["turn_budget"], turn_state(2, 1, False))

    def test_cuts_and_repeat(self):
        self.cfg["agent"]["step_limit"] = 9
        r, calls, t = self.run_fake([enhanced()] + [action("env", i) for i in range(6)])
        self.assertEqual((r["exit_status"], r["max_repeats"]), ("RepeatedActions", 6))
        model = g.get_model(config=self.cfg["model"].copy())
        msg = dict(extra={"actions": [dict(tool_call_id="abc")]})
        for n in (9999, 10000, 10001):
            state = turn_state(100, 98, False)
            m = model.format_observation_messages(
                msg, [dict(output="x" * n, returncode=0, exception_info="")], {"turn_budget": state}
            )[0]
            out = json.loads(m["output"])
            self.assertEqual(out["turn_budget"], state)
            if n < 10000:
                self.assertEqual(len(out["output"]), n)
            else:
                self.assertEqual(
                    (len(out["output_head"]), len(out["output_tail"]), out["elided_chars"]),
                    (5000, 5000, n - 10000),
                )
