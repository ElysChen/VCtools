"""Offline processor tests. No weights, model generation or shell execution."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from sft.dataset import IndexedDataset, collate
from sft.qwen_format import EMPTY_THINK, END, encode, load_processor, native_prompt

MODEL = Path(os.environ.get("SFT_TEST_MODEL", "envs/runtime/models/Qwen3.8-27B"))
LOG = os.getenv("SFT_TEST_QWEN_REQUEST")


def call(text, command, uid):
    fn = {"name": "bash", "arguments": {"command": command}}
    return {"role": "assistant", "content": text,
            "tool_calls": [{"id": uid, "type": "function", "function": fn}]}


def store(root, content, ext=".png"):
    rel = f"images/{sha256(content).hexdigest()}{ext}"
    (root / rel).write_bytes(content)
    return rel


@unittest.skipUnless(MODEL.is_dir(), "set SFT_TEST_MODEL to a local Qwen3.8 processor")
class FormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_processor(MODEL)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "agent"
        (self.root / "images").mkdir(parents=True)
        refs = []
        for color in ("blue", "yellow"):
            path = self.root / f"{color}.png"
            Image.new("RGB", (64, 64), color).save(path)
            refs.append(store(self.root, path.read_bytes()))
        images = [{"type": "image", "image": name} for name in refs]
        self.cmd = "cat <<'PY'\nprint('a', \"b\", '\\n')\nPY\n"
        self.row = dict(
            id="a", source="agent", images=refs,
            tools=[{"type": "function", "function": {"name": "bash"}}],
            messages=[
                {"role": "system", "content": "Use one tool"},
                {"role": "user", "content": [{"type": "text", "text": "draw"}, images[0]]},
                call("old turn", "cat main.py", "prev"),
                {"role": "tool", "tool_call_id": "prev",
                 "content": [{"type": "text", "text": "feedback"}, images[1]]},
                call("Current", self.cmd, "last"),
            ],
        )

    def test_current_only(self):
        for explanation in ["Current", ""]:
            self.row["messages"][-1]["content"] = explanation
            batch, info = encode(self.row, self.root, self.p)
            labels = batch["labels"][0]
            start, count = info["prompt_tokens"], info["target_tokens"]
            self.assertTrue(labels[:start].eq(-100).all())
            self.assertTrue(labels[start + count:].eq(-100).all())
            self.assertTrue(self.p.tokenizer.decode(batch["input_ids"][0, :start]).endswith(EMPTY_THINK))
            actual = self.p.tokenizer.decode(labels[labels.ne(-100)])
            self.assertEqual(actual, (explanation + "\n\n" if explanation else "") +
                             "<tool_call>\n<function=bash>\n<parameter=command>\n" +
                             self.cmd + "\n</parameter>\n</function>\n</tool_call>" + END)
            self.assertEqual(info["image_count"], 2)

    def test_reject_images_and_ambiguous_commands(self):
        self.row["messages"][-1]["tool_calls"][0]["function"]["arguments"]["command"] = "</parameter>"
        with self.assertRaises(ValueError):
            encode(self.row, self.root, self.p)
        self.row["messages"][-1] = call("Current", self.cmd, "last")
        self.row["images"].reverse()
        with self.assertRaisesRegex(ValueError, "ordered images"):
            encode(self.row, self.root, self.p)
        self.row["images"].reverse()
        path = self.root / self.row["images"][0]
        path.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "image hash"):
            encode(self.row, self.root, self.p)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            encode(self.row, self.root, self.p)

    def test_general_and_mixed_padding(self):
        qa = dict(source="general", images=[], mode="answer", messages=[
            {"role": "user", "content": "Three plus four?"},
            {"role": "assistant", "content": "Seven."}])
        answer, info = encode(qa, self.root, self.p)
        action, _ = encode(self.row, self.root, self.p)
        both = collate([answer, action], self.p.tokenizer.pad_token_id)
        self.assertTrue(both["labels"][0, info["total_tokens"]:].eq(-100).all())
        self.assertTrue(both["attention_mask"][0, info["total_tokens"]:].eq(0).all())
        self.assertEqual(both["image_grid_thw"].size(0), 2)
        self.assertTrue(both["pixel_values"].equal(action["pixel_values"]))
        first = both["labels"][0]
        self.assertEqual(self.p.tokenizer.decode(first[first.ne(-100)]), "Seven." + END)

    def test_native_prompt_hash_and_supervision(self):
        row = dict(source="general", mode="native", images=self.row["images"][:1],
                   messages=self.row["messages"][1:2], reasoning_effort="medium",
                   processor_sha256=self.p.sft_sha256)
        _, row["prompt_sha256"] = native_prompt(row, self.root, self.p)
        row["answer_ids"] = self.p.tokenizer.encode(
            "A blue square.\n</think>\n\nBlue." + END, add_special_tokens=False)
        batch, info = encode(row, self.root, self.p)
        labels = batch["labels"][0]
        self.assertEqual(labels[labels.ne(-100)].tolist(), row["answer_ids"])
        self.assertEqual(info["target_tokens"], len(row["answer_ids"]))
        row["reasoning_effort"] = "low"
        with self.assertRaisesRegex(ValueError, "prompt hash"):
            encode(row, self.root, self.p)
        row["processor_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            encode(row, self.root, self.p)

    def test_byte_index(self):
        batch, info = encode(self.row, self.root, self.p)
        data = self.root / "train.jsonl"
        line = (json.dumps(self.row) + "\n").encode()
        earlier = '{"id":"一"}\n'.encode()
        data.write_bytes(earlier + line)
        rec = dict(info, source="agent", id="a", offset=len(earlier),
                   processor_sha256=self.p.sft_sha256, sha256=sha256(line).hexdigest())
        (self.root / "train.index.jsonl").write_text(json.dumps(rec) + "\n")
        ds = IndexedDataset(self.root.parent, "agent", "train", self.p, self.p.sft_sha256)
        self.assertTrue(batch["labels"].equal(ds[0]["labels"]))
        self.assertEqual(ds.target_lengths, [info["target_tokens"]])
        data.write_bytes(earlier + b" " + line)
        with self.assertRaisesRegex(ValueError, "changed after indexing"):
            ds[0]

    @unittest.skipUnless(LOG, "set SFT_TEST_QWEN_REQUEST to an archived Qwen input/request.json")
    def test_logged_qwen_prefix(self):
        path = Path(LOG)
        request = json.loads(path.read_text())
        refs = json.loads(path.with_name("images.json").read_text())
        row = self.row
        row.update(messages=request["messages"], tools=request["tools"], images=[])
        for msg in row["messages"]:
            for item in msg.get("tool_calls", []):
                fn = item["function"]
                fn["arguments"] = json.loads(fn["arguments"])
        baseline = self.p.apply_chat_template(
            deepcopy(row["messages"]), tools=row["tools"], tokenize=False,
            add_generation_prompt=True, **request["chat_template_kwargs"])
        for msg in row["messages"]:
            if isinstance(msg["content"], list):
                for part in msg["content"]:
                    if part["type"] == "image_url":
                        rel = refs[part.pop("image_url")["url"]]["path"]
                        src = (path.parent.parent / rel).resolve(strict=True)
                        self.assertTrue(src.is_relative_to(path.parent.parent.resolve()))
                        name = store(self.root, src.read_bytes(), src.suffix)
                        part.update(type="image", image=name)
                        row["images"].append(name)
        row["messages"].append(call("Current", self.cmd, "last"))
        batch, info = encode(row, self.root, self.p)
        prefix = batch["input_ids"][0, :info["prompt_tokens"]]
        decoded = self.p.tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
        for count in (batch["image_grid_thw"].prod(-1) // self.p.image_processor.merge_size**2).tolist():
            baseline = baseline.replace(self.p.image_token, "{picture}" * count, 1)
        self.assertEqual(decoded, baseline.replace("{picture}", self.p.image_token))


if __name__ == "__main__":
    unittest.main()
