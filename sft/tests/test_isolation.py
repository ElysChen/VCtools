"""Integration checks on CPU. No network, real model weights, or Shell tool execution."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image

from sft.build_index import build, length_flags
from sft.evaluate import score, validate
from sft.export_turns import BASH_TOOL
from sft.general import import_general
from sft.qwen_format import load_processor
from sft.settings import DEFAULT, read_config, check_index
from sft.train import engine_config, lr_at, prepare, train_update, publish_state, optimizer_groups

MODEL = Path(os.environ.get("SFT_TEST_MODEL", "envs/runtime/models/Qwen3.8-27B"))


class Boundaries(unittest.TestCase):
    def test_offline_imports(self):
        for path in DEFAULT.parents[1].glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
                    for module in modules:
                        self.assertNotIn((module or "").split(".")[0], {
                            "video_coder_harness", "run_qwen_local", "qwen_adapter", "run_our_bmk",
                            "subprocess", "openai", "requests", "httpx", "vllm"})

    def test_reject_general_leak_or_empty_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "qa.jsonl"
            row = dict(id="1", group_id="g", question="what", answer="a")
            for rows in ([dict(row, answer="")], [row, dict(row, id="2", split="val")],
                         [dict(row, mode="native")], [dict(row, images=["../invalid.png"])]):
                src.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.assertRaises(ValueError):
                    import_general(src, root)
                self.assertFalse((root / "general").exists())

    def test_only_own_completed_state_rotates(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            other = out / "states" / "unrelated"
            other.mkdir(parents=True)
            def save(i, keep=False):
                tag = f"update-{i:08d}"
                folder = out / "states" / tag
                folder.mkdir()
                publish_state(out, dict(step=i, signature="test", tag=tag), keep)
                return folder
            first = save(1)
            second = save(2)
            self.assertFalse(first.exists())
            third = save(3, keep=True)
            self.assertTrue(second.exists())
            (third / "sft_state.json").unlink()
            save(4)
            self.assertTrue(third.exists())
            self.assertTrue(other.exists())
            self.assertEqual(json.loads((out / "resume.json").read_text())["step"], 4)

    def test_limits_and_schedule(self):
        cfg = read_config(DEFAULT, Path("."))
        self.assertEqual(cfg["general_loss_weight"], 0)
        self.assertEqual(engine_config(cfg, 32)["train_batch_size"], 64)
        ok = dict(total_tokens=73728, prompt_tokens=57344, target_tokens=16384, image_count=9)
        self.assertEqual(length_flags(ok, "agent", cfg), [])
        self.assertEqual(length_flags(dict(ok, prompt_tokens=57345), "agent", cfg), ["cannot_reserve"])
        self.assertIn("target_over_limit", length_flags(dict(ok, target_tokens=16385), "agent", cfg))
        self.assertIn("total_over_limit", length_flags(dict(ok, total_tokens=73729), "general", cfg))
        self.assertAlmostEqual(lr_at(0, 100, cfg), cfg["learning_rate"] / 3)
        self.assertLess(lr_at(99, 100, cfg), lr_at(50, 100, cfg))


class CpuEngine(torch.nn.Module):
    """Tiny stand-in for the DeepSpeed accumulation boundary, not a GPU integration test."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.opt = torch.optim.AdamW((p for g in optimizer_groups(model) for p in g['params']), lr=1e-3)
        self.micro = 0

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def backward(self, loss, scale_wrt_gas):
        if scale_wrt_gas:
            raise AssertionError("loss normalized twice")
        loss.backward()

    def step(self):
        self.micro += 1
        if self.micro == 2:
            self.opt.step()


def tiny_qwen():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=248320, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, layer_types=["full_attention"],
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                          "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]}),
        vision_config=dict(hidden_size=32, intermediate_size=48, num_heads=2,
                           depth=1, out_hidden_size=32, num_position_embeddings=256))
    model = Qwen3_5ForConditionalGeneration(cfg)
    model.model.visual.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


@unittest.skipUnless(MODEL.is_dir(), "set SFT_TEST_MODEL to a Qwen3.8 processor directory")
class OfflineUpdate(unittest.TestCase):
    def test_index_to_tiny_update_and_audit(self):
        torch.manual_seed(12)
        cfg = read_config(DEFAULT, MODEL, "joint")
        proc = load_processor(MODEL)
        fp = proc.sft_sha256
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            agent = data / "agent"
            agent.mkdir()
            content = "printf 'example'"
            call = dict(type="function", id="c", function=dict(name="bash", arguments={"command": content}))
            for split in ("train", "val"):
                row = dict(id=split, group_id=split, source="agent", tools=[BASH_TOOL], images=[],
                           messages=[dict(role="user", content="Give a command."),
                                     dict(role="assistant", content="Test", tool_calls=[call])])
                (agent / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
            build(data, "agent", cfg, proc, fp)
            with self.assertRaises(FileNotFoundError):
                prepare(data, cfg, proc, 1)
            Image.new("RGB", (64, 64), "red").save(data / "img.png")
            raw = data / "qa.jsonl"
            raw.write_text(json.dumps(dict(id="g1", images=["img.png"], question="Color?", answer="Red.")) + "\n")
            self.assertEqual(import_general(raw, data), 1)
            with self.assertRaises(FileExistsError):
                import_general(raw, data)
            build(data, "general", cfg, proc, fp)
            train, val, sampler, _ = prepare(data, cfg, proc, 1)
            model = tiny_qwen()
            engine = CpuEngine(model)
            end = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
            before = model.get_output_embeddings().weight[end].detach().clone()
            update = next(sampler.epoch(0))
            result = train_update(engine, update, train, cfg, 0, 1, "cpu", proc.tokenizer.pad_token_id)
            self.assertEqual(engine.micro, 2)
            self.assertEqual(set(result), {"agent", "general"})
            self.assertTrue(all(v["nll"] > 0 for v in result.values()))
            self.assertFalse(torch.equal(before, model.get_output_embeddings().weight[end]))
            self.assertTrue(all(p.grad is None for p in model.model.visual.parameters()))
            self.assertEqual(validate(model, val, "cpu")["agent"]["rows"], 1)
            prediction = data / "prediction.jsonl"
            text = "<tool_call>\n<function=bash>\n<parameter=command>\n" + content
            text += "\n</parameter>\n</function>\n</tool_call><|im_end|>"
            prediction.write_text(json.dumps({"id": "val", "text": text}) + "\n")
            self.assertEqual(score(data, prediction, data / "audit.jsonl")["command_exact_rate"], 1)
            (agent / "val.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                check_index(data, "agent", cfg, fp)


if __name__ == "__main__":
    unittest.main()
