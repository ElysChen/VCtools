"""Exercise actual messages passed to the API adapter, including errors and retries."""

import json
from unittest.mock import patch
from PIL import Image
from video_coder_harness.execution_policy import allowed_command, digest
from test_prompt_enhance import Offline, Response, action, enhanced
from video_coder_harness.turn_budget import turn_state, reconstruction_focus
from video_coder_harness import generate as g


class TestBudget(Offline):
    def test_reconstruction_focus(self):
        for start, end, keyword in [(1,6,'complete scene'), (7,13,'framing'), (14,20,'geometry'),
                                    (21,27,'textures'), (28,34,'background'), (35,38,'critical'), (39,40,'Submit')]:
            for turn in (start, end):
                self.assertIn(keyword, reconstruction_focus(turn_state(40, turn-1, True, 6, 2)))

    def test_preview_window(self):
        workspace = self.d / 'workspace'
        workspace.mkdir()
        colors = iter(['blue', None, 'green'])

        def execute(command, directory, harness, timeout):
            if command != 'render_first_frame main.py':
                return allowed_command(command, directory, harness, timeout)
            color = next(colors)
            if not color:
                return 1, 'PREVIEW FAILED', {'ok': False}
            (directory / color).mkdir()
            Image.new('RGB', (8, 8), color).save(directory / color / 'frame-001.jpg')
            return 0, 'OK', dict(ok=True, directory=color, script_sha256=digest(directory / 'main.py'),
                                 vc_tools_sha256=self.cfg['artifacts']['vc_tools_sha256'])

        render = 'render_first_frame main.py'
        commands = ["cat > main.py <<'EOF'\nx = 1\nEOF", render, "sed -i '1s/1/2/' main.py", render,
                    render, render, render, render, 'echo FIRST_FRAME_COMPLETE']
        with patch('video_coder_harness.agent.allowed_command', side_effect=execute), patch(
            'litellm.responses', side_effect=[action(command, number) for number, command in enumerate(commands)]
        ) as api, patch('video_coder_harness.models.VisualResponseModel._calculate_cost', return_value={'cost': 0}):
            self.assertTrue(g.reconstruct(self.task, self.cfg, self.d, g.CallBudget(0), {}))
        inputs = [call.kwargs['input'] for call in api.call_args_list]
        images = [[part['image_url'] for msg in request if isinstance(msg.get('content'), list)
                   for part in msg['content'] if part['type'] == 'input_image'] for request in inputs]
        self.assertEqual(list(map(len, images)), [1, 1, 2, 2, 2, 2, 2, 2, 2])
        self.assertIn('Unchanged main.py already rendered', str(inputs[-1]))
        self.assertIn('WARNING: 3 consecutive', str(inputs[-1]))
        self.assertIn('"can_submit": true', inputs[-1][-1]['content'][-1]['text'])
        self.assertEqual(images[2], images[4])
        self.assertIn('older code', str(inputs[4]))
        self.assertNotEqual(images[4][-1], images[5][-1])
        self.assertNotIn('older code', str(inputs[5]))

    def test_reconstruction_window_and_log(self):
        (self.d / 'workspace').mkdir()
        commands = ['vc_help mesh', "cat > main.py <<'EOF'\nx = 123\nEOF", 'wc -l main.py',
                    'vc_help mesh', "sed -i '1s/123/456/' main.py", 'vc_help unknown', 'ls']
        responses = [action(command, number) for number, command in enumerate(commands, 1)]
        invalid = enhanced('plain text instead of a call')
        invalid['object'] = 'response'
        responses.extend([invalid, action('wc -l main.py', 9)])
        self.cfg['reconstruction']['step_limit'] = len(responses)
        with patch('litellm.responses', side_effect=responses) as api, patch(
            'video_coder_harness.models.VisualResponseModel._calculate_cost', return_value={'cost': 0}
        ):
            g.reconstruct(self.task, self.cfg, self.d, g.CallBudget(0), {})
        requests = api.call_args_list
        self.assertEqual(len(requests), 9)
        prompt = requests[-1].kwargs['input'][1]['content'][0]['text']
        self.assertLess(prompt.index('## Bash Tool'), prompt.index('## VCtools'))
        state = requests[-1].kwargs['input'][-1]['content'][0]['text']
        self.assertEqual(state.count('vc.mesh(vertices,'), 1)
        self.assertIn('1 x = 456', state)
        self.assertNotIn('Turn 2:', state)
        self.assertIn('Turn 3:', state)
        self.assertIn('vc_help unknown', state)
        self.assertIn('FormatError', state)
        self.assertNotIn('vc_help mesh\nreturncode', state)
        self.assertIn('[body omitted]', requests[2].kwargs['input'][-1]['content'][0]['text'])
        records = [json.loads(line) for line in (self.d / 'model_calls.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 9)
        self.assertEqual(records[7]['status'], 'FormatError')
        self.assertIn('plain text instead of a call', str(records[7]['response']))
        self.assertIn('x = 123', (self.d / 'reconstruction_traj.json').read_text())

    def test_numbered_read_and_edit_feedback(self):
        commands = ["cat > main.py <<'EOF'\nx = 1\n\ny = 2\nEOF",
                    "nl -ba main.py 2 3", "sed -i '1cfoo=1\nbar=2' main.py", "wc -l main.py"]
        self.cfg["agent"]["step_limit"] = len(commands)
        r, calls, t = self.run_fake([enhanced()] + [action(s,i) for i,s in enumerate(commands,1)])
        self.assertEqual((len(calls),r["n_calls"]), (5,4))
        outputs = [json.loads(m["output"]) for m in t["messages"] if m.get("type")=="function_call_output"]
        self.assertIn("    2 \n    3 y = 2", outputs[1]["output"])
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

    def test_multi_rejected_once(self):
        self.cfg["agent"]["step_limit"] = 2
        m = action("cat main.py", 1)
        m["output"] += action("wc -l main.py", 2)["output"]
        r, calls, t = self.run_fake([enhanced(), m, action("env", 3)])
        self.assertEqual(r["n_calls"], 2)
        for item in calls[-1].kwargs["input"][-2:]:
            observation = json.loads(item["output"])
            self.assertEqual(observation["returncode"], 1)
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
