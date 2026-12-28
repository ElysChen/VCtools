#!/usr/bin/env python3
"""Run the v2 harness with SiliconFlow Qwen3.8-27B, thinking disabled.

    python3 run_siliconflow.py --check
    python3 run_siliconflow.py --run-id qwen_01 01

Set SILICONFLOW_API_KEY or enter it at the hidden prompt. Use VC_OPENVID_ROOT
to override the sample directory. --check uses two small paid synthetic requests.
"""
import argparse
import base64
from contextlib import closing
import getpass
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "Video-Coder-RL/uni-agent/examples/video_coder"
MODEL = "Qwen/Qwen3.8-27B"
BASE = "https://api.siliconflow.cn/v1"


def bootstrap():
    """Use the repository interpreter and a private runtime, independent of Astra."""
    env = ROOT / "envs/vcColor"
    runtime = ROOT / "envs/runtime"
    python = env / "bin/python"
    for path in (env, ROOT / "envs/blender-libs", ROOT / "our_bmk", CODE,
                 *(runtime / name for name in ("home", "cache", "tmp", "processes"))):
        if not path.is_dir() or path.resolve() != path:
            sys.exit(f"Missing or linked directory: {path}. Check the v2 installation.")
    if not python.is_file() or python.resolve().parent != env / "bin":
        sys.exit("Missing project Python. See use_readme.md.")
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode or Path(sys.prefix) != env:
        keep = {k: os.environ[k] for k in ("SILICONFLOW_API_KEY", "VC_SF_PROXY", "VC_SF_STDIN", "VC_CUDA_STORE", "VC_RENDER_DEVICE", "CUDA_VISIBLE_DEVICES", "VC_OPENVID_ROOT") if k in os.environ}
        os.execve(python, [str(python), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]], keep)
    samples = os.environ.get("VC_OPENVID_ROOT") or "openvid_samples"
    if samples == "openvid_samples" and "VC_OPENVID_ROOT" not in os.environ and not (ROOT / samples).exists():
        samples = str(ROOT.parent.parent / "openvid_samples")
    token = os.environ.get("SILICONFLOW_API_KEY", "")
    proxy = os.environ.get("VC_SF_PROXY") or None
    device_env = {k: os.environ[k] for k in ("VC_SF_STDIN", "VC_CUDA_STORE", "VC_RENDER_DEVICE", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    os.environ.clear()
    os.environ.update(device_env)
    os.environ.update(
        PATH=f"{env}/bin:/usr/bin:/bin", LANG="C.UTF-8", LC_ALL="C.UTF-8",
        HOME=str(runtime / "home"), TMPDIR=str(runtime / "tmp"), XDG_CACHE_HOME=str(runtime / "cache"),
        VC_COLOR_ROOT=str(ROOT), VC_OPENVID_ROOT=samples, VC_MODEL=MODEL, GPT_API_BASE=BASE,
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONSAFEPATH="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True", MSWEA_SILENT_STARTUP="1",
        MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="8",
    )
    os.chdir(ROOT)
    return token, proxy


if __name__ == "__main__":
    _token, _proxy = bootstrap()
else:
    _proxy = None

sys.path[:0] = [str(ROOT), str(CODE)]
import httpx
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from video_coder_harness.models import VisualResponseModel
from video_coder_harness import generate as g
import run_our_bmk as batch


class ProtocolError(RuntimeError):
    """Do not retry an invalid response or leak its contents in the logs."""


class ThinkingDetected(ProtocolError):
    pass


class Response(dict):
    """Minimal Responses format consumed by the existing parser and serializer."""

    def model_dump(self, **kwargs):
        return dict(self)

    @property
    def output(self):
        return self["output"]


def parts(content):
    if isinstance(content, str):
        return content
    result = []
    for item in content:
        if item["type"] == "input_image":
            result.append({"type": "image_url", "image_url": {"url": item["image_url"]}})
        elif item["type"] in ("input_text", "output_text"):
            result.append({"type": "text", "text": item["text"]})
        else:
            raise ProtocolError("Unsupported multimodal part")
    if not any(p["type"] == "image_url" for p in result):
        return "\n".join(p["text"] for p in result)
    return result


def chat_messages(items):
    """Map flattened Responses history to Chat without changing the stored trajectory."""
    messages = []
    previews = []
    for item in items:
        kind = item.get("type")
        # Chat requires all replies to a multi-call turn before the next user message.
        if kind != "function_call_output" and previews:
            messages.extend(previews)
            previews.clear()
        if kind == "function_call":
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            messages[-1].setdefault("tool_calls", []).append({
                "type": "function", "id": item["call_id"],
                "function": {"name": item["name"], "arguments": item["arguments"]},
            })
        elif kind == "function_call_output":
            # Chat tool messages carry text. Keep captions and frames together
            # in the following multimodal user message, as in VisualChatUserModel.
            output = item["output"]
            text = output if isinstance(output, str) else output[0]["text"]
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": text})
            if isinstance(output, list) and len(output) > 1:
                previews.append({"role": "user", "content": parts(output[1:])})
        else:
            messages.append({"role": item["role"], "content": parts(item["content"])})
    return messages + previews


def to_response(data):
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage") or {}
    detail = usage.get("completion_tokens_details") or {}
    reasoning = detail.get("reasoning_tokens", usage.get("reasoning_tokens"))
    text = msg.get("content") or ""
    calls = msg.get("tool_calls") or []
    if (any(msg.get(k) for k in ("reasoning_content", "reasoning", "reasoning_details", "thinking"))
            or reasoning not in (None, 0) or usage.get("reasoning_tokens") not in (None, 0)
            or re.search(r"<\s*/?\s*think(?:ing)?\b", text + json.dumps(calls), re.I)):
        raise ThinkingDetected("Thinking detected. Response discarded before storage.")
    if data.get("model") not in (None, MODEL):
        raise ProtocolError("Unexpected model ID")
    finish = choice.get("finish_reason")
    output = []
    if text:
        output.append(dict(type="message", role="assistant", content=[dict(type="output_text", text=text)]))
    if msg.get("refusal") or finish == "content_filter":
        raise ProtocolError("Request refused")
    if finish in ("stop", "tool_calls"):
        for call in calls:
            fn = call["function"]
            if not call.get("id") or not isinstance(fn.get("arguments"), str):
                raise ProtocolError("Missing tool ID or JSON arguments")
            output.append(dict(type="function_call", call_id=call["id"], name=fn["name"],
                               arguments=fn["arguments"]))
        status = "completed"
    elif finish == "length":
        status = "incomplete"
    else:
        raise ProtocolError("Unknown finish_reason")
    details = usage.get("prompt_tokens_details") or {}
    tokens = dict(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                  total_tokens=usage.get("total_tokens"),
                  input_tokens_details={"cached_tokens": details.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))},
                  output_tokens_details={"reasoning_tokens": reasoning})
    for value in (tokens["input_tokens"], tokens["output_tokens"], tokens["total_tokens"],
                  tokens["input_tokens_details"]["cached_tokens"], reasoning):
        if value is not None and (type(value) is not int or value < 0):
            raise ProtocolError("Invalid token usage")
    result = Response(object="response", model=MODEL, status=status, output=output, usage=tokens)
    if status == "incomplete":
        result["incomplete_details"] = {"reason": "max_output_tokens"}
    return result


class SiliconFlowModel(VisualResponseModel):
    abort_exceptions = [*VisualResponseModel.abort_exceptions, ProtocolError]

    def request(self, items, tools, limit):
        try:
            return self._send(items, tools, limit)
        except (ProtocolError, ConnectionError, TimeoutError) as exc:
            # Only fixed local messages or HTTP status numbers, never server bodies.
            logging.getLogger(__name__).error("SiliconFlow %s: %s",
                                             "agent" if tools else "enhancement", exc)
            raise

    def _send(self, items, tools, limit):
        body = dict(model=MODEL, messages=chat_messages(items), stream=False,
                    enable_thinking=False, max_tokens=limit)
        if tools:
            body.update(tools=[BASH_TOOL], parallel_tool_calls=False)
            if self.turn_log is not None:
                self.turn_log.request(body)
        try:
            reply = httpx.post(
                BASE + "/chat/completions", json=body, timeout=600, trust_env=False, proxy=_proxy,
                headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
            )
        except httpx.TimeoutException:
            raise TimeoutError("SiliconFlow timeout") from None
        except httpx.TransportError:
            raise ConnectionError("SiliconFlow transport error") from None
        if reply.status_code == 429 or reply.status_code >= 500:
            raise ConnectionError(f"SiliconFlow HTTP {reply.status_code}")
        if reply.status_code != 200:
            raise ProtocolError(f"SiliconFlow HTTP {reply.status_code}")
        try:
            result = to_response(reply.json())
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            raise ProtocolError("Malformed Chat Completions response") from None
        logging.getLogger(__name__).info("SiliconFlow %s thinking=false status=%s usage=%s",
                     "agent" if tools else "enhancement", result["status"], result["usage"])
        return result

    def describe(self, messages):
        return self.request(messages, False, 4096)

    def _query(self, messages, **kwargs):
        return self.request(messages, True, 16384)


def config():
    cfg = g.load_config(CODE / "configs/teacher.yaml", [CODE / "configs/gpt_local.yaml"])
    cfg["model"].update(
        model_class=__name__ + ".SiliconFlowModel", model_name=MODEL,
        model_kwargs=dict(api_base=BASE, enable_thinking=False, parallel_tool_calls=False),
    )
    cfg["siliconflow"] = dict(api="chat/completions", script_sha256=g.file_sha256(Path(__file__)),
                              enhancement_max_tokens=4096, agent_max_tokens=16384)
    return cfg


def check(cfg):
    """Small paid protocol check. Never load a benchmark or execute a command."""
    from PIL import Image

    model = g.get_model(config=cfg["model"])
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), "red").save(buf, "PNG")
    picture = dict(type="input_image", image_url="data:image/png;base64," +
                   base64.b64encode(buf.getvalue()).decode("ascii"))
    items = [dict(role="user", content=[
        dict(type="input_text", text="Answer with only the English name of the color of this image."),
        picture,
    ])]
    response = model.request(items, False, 128)
    candidate = g.enhancement.extract(response, g.enhancement.stats(MODEL))
    if candidate.reason or "red" not in candidate.text.lower():
        raise ProtocolError("Synthetic vision check failed")
    print("SF_PROBE_VISION_OK", response["usage"])

    items = [
        dict(role="user", content="Inspect the preview. If red, call bash once with command wc -l main.py."),
        dict(type="function_call", call_id="call_preview", name="bash",
             arguments=json.dumps({"command": "run_blender main.py"})),
        dict(type="function_call_output", call_id="call_preview", output=[
            dict(type="input_text", text='{"returncode":0,"output":"preview"}'),
            dict(type="input_text", text="Preview frame:"), picture]),
    ]
    response = model.request(items, True, 256)
    actions = model._parse_actions(response)
    if len(actions) != 1 or actions[0]["command"].strip() != "wc -l main.py":
        raise ProtocolError("Synthetic tool check failed")
    print("SF_PROBE_TOOL_OK", response["usage"])


def run_one(base, number, cfg, preflight):
    directory = base / number
    directory.mkdir()
    tasks = directory / "tasks.json"
    batch.save(tasks, [batch.benchmark_record(number)])
    task, = batch.load_tasks(tasks, benchmark=True)
    run = directory / "run"
    progress = {}
    with g.lock_run_dir(run), closing(logging.FileHandler(directory / "run.log", mode="x")) as log:
        log.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger = logging.getLogger(__name__)
        logger.addHandler(log)
        logger.setLevel(logging.INFO)
        try:
            g.write_manifest(run, cfg, tasks, [task], preflight)
            try:
                result = g.run_task(task, cfg, run, g.CallBudget(0), progress=progress)
            except Exception as exc:
                result = g.crash_result(run, task, exc, cfg, progress)
            counts = {result["status"]: 1}
            stats = result["enhancement"]
            batch.save(run / "summary.json", dict(
                enhancement_requests=stats["n_requests"],
                enhancement_fallbacks=int(stats["status"] == "fallback"),
                this_run=counts, all_selected_tasks=counts, api_calls_used_total=g.calls_used(run),
            ))
            logger.info("%s %s %s", task.id, result["status"], result["exit_status"])
            if result["status"] != "accepted":
                return result["exit_status"]
            batch.require(batch.benchmark_record(number) == batch.read(tasks)[0], "Input changed")
            batch.publish(directory, task, cfg, 0)
            return "accepted"
        finally:
            logger.removeHandler(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="Fresh directory under our_bmk (default: timestamp)")
    parser.add_argument("--check", action="store_true", help="Two paid synthetic API checks, no benchmark")
    parser.add_argument("ids", nargs="*", help="One or more sample numbers 01–08")
    args = parser.parse_args()
    name = args.run_id or time.strftime("sf_qwen38_27b_%Y%m%d_%H%M%S")
    if args.check and (args.ids or args.run_id):
        parser.error("--check cannot be combined with sample IDs or --run-id")
    if not args.check and (not args.ids or len(args.ids) != len(set(args.ids))
                           or any(not re.fullmatch(r"0[1-8]", n) for n in args.ids)):
        parser.error("Supply distinct sample numbers 01–08, or --check.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        parser.error("Invalid run ID")
    if not args.check:
        os.environ["VC_CUDA_CACHE_ID"] = name
    cfg = config()
    if not args.check:
        base = ROOT / "our_bmk" / name
        if base.exists() or base.is_symlink():
            parser.error("Use a fresh run ID")
        for n in args.ids:
            batch.benchmark_record(n)
        base.mkdir()
        print(f"SiliconFlow {MODEL}, enable_thinking=false, output: {base}")
        preflight = g.blender_preflight(cfg["harness"])
        batch.save(base / "preflight.json", dict(fingerprint=g.fingerprint(cfg), report=preflight))
    key = _token.strip()
    if not key and os.environ.get("VC_SF_STDIN") == "1" and not sys.stdin.isatty():
        key = sys.stdin.readline().strip()
    if not key:
        if not sys.stdin.isatty():
            parser.error("Set SILICONFLOW_API_KEY or use an interactive terminal")
        key = getpass.getpass("SiliconFlow API key (hidden): ").strip()
    if not key:
        parser.error("Empty SiliconFlow API key")
    if args.check:
        os.environ["OPENAI_API_KEY"] = key
        check(cfg)
        return
    os.environ["OPENAI_API_KEY"] = key  # Also used by the harness redactor.
    failed = []
    for n in args.ids:
        print("START", n)
        clock = batch.start_clock()
        try:
            status = run_one(base, n, cfg, preflight)
        finally:
            batch.finish_clock(base / n, clock)
        if status == "accepted":
            print("ACCEPTED", n)
        else:
            print("FAILED", n, status)
            failed.append(n)
            if status in g.FATAL_ERRORS or status in ("ProtocolError", "ThinkingDetected"):
                break
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except ProtocolError as exc:
        sys.exit(f"SF_PROBE_ERROR {type(exc).__name__}: {exc}")
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
