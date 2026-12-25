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

    def test_code_quotes_round_trip(self):
        model = g.get_model(config=self.cfg["model"].copy())
        msg = dict(extra={"actions": [dict(tool_call_id="c")]})
        # A quote, a literal escape, double quotes and a trailing backslash.
        source = r"""cam = new('Cam')  # "\u0027" """ + "\\\n"
        for raw in (source, source + "x" * 10000 + source):
            out = model.format_observation_messages(
                msg, [dict(output=raw, returncode=0, exception_info="")],
                {"turn_budget": turn_state(5, 2, False)}
            )[0]["output"]
            self.assertIn("new('Cam')", out)
            data = json.loads(out)
            if len(raw) < 10000:
                self.assertEqual(data["output"], raw)
            else:
                self.assertEqual(data["output_head"], raw[:5000])
                self.assertEqual(data["output_tail"], raw[-5000:])

    def test_edit_on_failure_and_no_match(self):
        commands = [
            "printf 'first\\nsecond\\nthird\\n' > main.py",
            "sed -i '1c\\\nnew' main.py\nsed -i '3cend' main.py\nfalse",
            "sed -i 's/absent/present/' main.py",
            "echo fourth >> main.py",
            "restore_last_good",
        ]
        self.cfg["agent"]["step_limit"] = len(commands)
        _, _, traj = self.run_fake([enhanced()] + [action(c,i) for i,c in enumerate(commands,1)])
        feedback = [json.loads(m["output"]) for m in traj["messages"] if m.get("type")=="function_call_output"]
        change = feedback[1]
        self.assertEqual(change["returncode"], 1)
        for part in ("Line offset: +0", "-1: first", "+1: new", "-3: third", "+3: end"):
            self.assertIn(part, change["output"])
        self.assertNotIn("second", change["output"])
        self.assertIn("not changed", feedback[2]["output"])
        self.assertIn("Line offset: +1", feedback[3]["output"])
        self.assertIn("nl -ba", feedback[3]["output"])
        self.assertIn("No successful", feedback[4]["output"])
        self.assertEqual((self.d/"run/tasks/synthetic/workspace/main.py").read_text(),
                         "new\nsecond\nend\nfourth\n")

    def test_checkpoint_uses_rendered_bytes(self):
        from unittest.mock import patch
        from pathlib import Path
        from hashlib import sha256
        from video_coder_harness import execution_policy as ep

        snapshot = ep.SceneCheckpoint(self.d)
        main = self.d/"main.py"
        main.write_text("original\n")

        def preview(cmd, seconds, env, cwd):
            body = (Path(cwd)/cmd[1]).read_bytes()
            directory = 'previews/' + sha256(body).hexdigest()[:12]
            (Path(cwd)/directory).mkdir(parents=True)
            ok = b'broken' not in body
            report = dict(ok=ok, directory=directory, script_sha256=sha256(body).hexdigest())
            return int(not ok), 'VC_REPORT ' + json.dumps(report) + '\npreview'

        with patch.object(ep, 'child', side_effect=preview):
            for cmd in ("run_blender main.py\necho broken > main.py",
                        "run_blender main.py", "echo other > test.py\nrun_blender test.py"):
                ep.allowed_command(cmd,self.d,{},15,checkpoint=snapshot)
        self.assertEqual(main.read_text(),"broken\n")
        self.assertEqual(snapshot.path.read_text(),"original\n")
        snapshot.restore()
        self.assertEqual(main.read_text(),"original\n")
        snapshot.path.write_text("changed\n")
        with self.assertRaises(ValueError):
            snapshot.restore()
        self.assertEqual(main.read_text(),"original\n")

    def test_line_counts(self):
        from video_coder_harness.static_check import check_source
        for source, count in (("",0), ("a=1",1), ("a=1\n",1), ("a=1\n\n",2),
                              ("a=1\r\nb=2\r\n",2), ("# \u2028\n",1)):
            self.assertEqual(check_source(source)["stats"]["lines"], count)
