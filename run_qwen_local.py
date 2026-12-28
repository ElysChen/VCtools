#!/usr/bin/env python3
"""Run one or more samples serially against the local Qwen3.8-27B BF16 vLLM server.

Start the server on 127.0.0.1:8000 with --served-model-name Qwen/Qwen3.8-27B
--enable-auto-tool-choice --tool-call-parser qwen3_coder. Then run
    envs/CGUA/bin/python -IBu run_qwen_local.py --run-id local_demo 01 02 03
Use --check to exercise local vision and tool calling without running any benchmark.
"""
import argparse
import base64
import io
import json
import logging
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "Video-Coder-RL/uni-agent/examples/video_coder"
BASE = "http://127.0.0.1:8000/v1"
MODEL = "Qwen/Qwen3.8-27B"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                presence_penalty=1.5, repetition_penalty=1.0,
                chat_template_kwargs={"enable_thinking": False})


def bootstrap():
    env = ROOT / "envs/CGUA"
    runtime = ROOT / "envs/runtime"
    if Path(sys.prefix) != env or not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        sys.exit("Use envs/CGUA/bin/python -IBu run_qwen_local.py")
    keep = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "VC_CUDA_STORE")
            if k in os.environ}
    os.environ.clear()
    os.environ.update(keep)
    os.environ.update(
        PATH=f"{env}/bin:/usr/bin:/bin", LANG="C.UTF-8", LC_ALL="C.UTF-8",
        HOME=str(runtime / "home"), TMPDIR=str(runtime / "tmp"),
        XDG_CACHE_HOME=str(runtime / "cache"), VC_RENDER_DEVICE="GPU",
        VC_COLOR_ROOT=str(ROOT), VC_OPENVID_ROOT=str(ROOT.parent.parent / "our_input_vc"),
        VC_MODEL=MODEL, GPT_API_BASE=BASE, PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1", PYTHONSAFEPATH="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True", MSWEA_SILENT_STARTUP="1",
        MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="6")
    os.chdir(ROOT)


if __name__ == "__main__":
    bootstrap()

sys.path[:0] = [str(ROOT), str(CODE)]
import httpx
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from video_coder_harness.models import VisualResponseModel
from video_coder_harness import generate as g
import run_our_bmk as batch
import qwen_adapter as adapter
from qwen_adapter import ProtocolError, parts

if adapter.MODEL != MODEL:
    raise RuntimeError("The shared response parser expects a different model ID")


def chat_messages(items):
    """Translate the transient input only. Keep every frame with its own tool call."""
    messages = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            messages[-1].setdefault("tool_calls", []).append({
                "type": "function", "id": item["call_id"],
                "function": {"name": item["name"], "arguments": item["arguments"]},
            })
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item["call_id"],
                             "content": parts(item["output"])})
        else:
            messages.append({"role": item["role"], "content": parts(item["content"])})
    return messages


class LocalQwenModel(VisualResponseModel):
    abort_exceptions = [*VisualResponseModel.abort_exceptions, ProtocolError]

    def request(self, items, tools, limit):
        messages = chat_messages(items)
        body = dict(model=MODEL, messages=messages, stream=False, max_tokens=limit, **SAMPLING)
        if tools:
            body.update(tools=[BASH_TOOL], parallel_tool_calls=False)
            if self.turn_log is not None:
                self.turn_log.request(body)
        try:
            reply = httpx.post(BASE + "/chat/completions", json=body,
                               timeout=600, trust_env=False, follow_redirects=False)
        except httpx.TimeoutException:
            raise TimeoutError("Local vLLM timeout") from None
        except httpx.TransportError:
            raise ConnectionError("Local vLLM transport error") from None
        if reply.status_code == 429 or reply.status_code >= 500:
            raise ConnectionError(f"Local vLLM HTTP {reply.status_code}")
        if reply.status_code != 200:
            raise ProtocolError(f"Local vLLM HTTP {reply.status_code}")
        try:
            result = adapter.to_response(reply.json())
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            raise ProtocolError("Malformed local Chat Completions response") from None
        count = sum(p["type"] == "image_url" for m in messages
                    if m["role"] == "tool" and isinstance(m["content"], list) for p in m["content"])
        logging.getLogger(adapter.__name__).info(
            "local Qwen %s thinking=false tool_images=%d status=%s usage=%s",
            "agent" if tools else "enhancement", count, result["status"], result["usage"])
        return result

    def describe(self, messages):
        return self.request(messages, False, 4096)

    def _query(self, messages, **kwargs):
        return self.request(messages, True, 16384)


def config():
    cfg = g.load_config(CODE / "configs/teacher.yaml", [CODE / "configs/gpt_local.yaml"])
    cfg["model"].update(model_class=__name__ + ".LocalQwenModel", model_name=MODEL,
                        model_kwargs=dict(api_base=BASE, parallel_tool_calls=False, **SAMPLING))
    cfg["local_qwen"] = dict(api="chat/completions", script_sha256=g.file_sha256(Path(__file__)),
                             adapter_sha256=g.file_sha256(Path(adapter.__file__)),
                             enhancement_max_tokens=4096, agent_max_tokens=16384)
    if not cfg["enhancement"]["enabled"]:
        raise RuntimeError("Prompt enhancement must be enabled")
    return cfg


def check(cfg):
    """Verify two tool images in order. Never execute the synthetic command."""
    from PIL import Image
    model = g.get_model(config=cfg["model"])
    outputs = [dict(type="input_text", text="Preview rendered successfully.")]
    for color in ("blue", "yellow"):
        buf = io.BytesIO()
        Image.new("RGB", (128, 128), color).save(buf, "PNG")
        outputs.append(dict(type="input_image", image_url="data:image/png;base64," +
                            base64.b64encode(buf.getvalue()).decode("ascii")))
    items = [
        dict(role="user", content="Inspect the two solid-color frames from the preview. "
             "Call bash once with command echo COLOR1 COLOR2 using the English color names in order."),
        dict(type="function_call", call_id="call_preview", name="bash",
             arguments=json.dumps({"command": "run_blender main.py"})),
        dict(type="function_call_output", call_id="call_preview", output=outputs),
    ]
    response = model.request(items, True, 256)
    actions = model._parse_actions(response)
    if len(actions) != 1 or not re.fullmatch(
            r"echo\s+['\"]?blue\s+yellow['\"]?", actions[0]["command"].strip(), re.I):
        raise ProtocolError("Tool image order or bash call failed verification")
    print("LOCAL_TOOL_IMAGES_OK", response["usage"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("samples", nargs="*", help="Distinct IDs 01–08, executed in the order given")
    args = parser.parse_args(argv)
    if args.check:
        if args.samples or args.run_id is not None:
            parser.error("--check takes no sample or run ID")
        return check(config())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id or ""):
        parser.error("Supply --run-id NAME")
    if (not args.samples or len(set(args.samples)) != len(args.samples)
            or any(not re.fullmatch(r"0[1-8]", n) for n in args.samples)):
        parser.error("Supply one or more distinct sample IDs 01–08")
    os.environ["VC_CUDA_CACHE_ID"] = args.run_id
    cfg = config()
    for number in args.samples:
        batch.benchmark_record(number)
    base = ROOT / "our_bmk" / args.run_id
    base.mkdir(exist_ok=False)
    print("LOCAL BF16", MODEL, BASE, "output:", base)
    preflight = g.blender_preflight(cfg["harness"])
    batch.save(base / "preflight.json", dict(fingerprint=g.fingerprint(cfg), report=preflight))
    check(cfg)
    failed = []
    for number in args.samples:
        print("START", number, flush=True)
        clock = batch.start_clock()
        try:
            status = adapter.run_one(base, number, cfg, preflight)
        finally:
            if (base / number).is_dir():
                batch.finish_clock(base / number, clock)
        print("END", number, status, flush=True)
        if status != "accepted":
            failed.append(number)
            if status in g.FATAL_ERRORS or status in ("ProtocolError", "ThinkingDetected"):
                break
    if failed:
        print("Failures", failed, "Not started", [n for n in args.samples if not (base / n).exists()])
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
