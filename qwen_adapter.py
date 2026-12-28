"""Convert local Qwen Chat Completions to harness responses and run one sample."""
from contextlib import closing
import json
import logging
import re

import run_our_bmk as batch
from video_coder_harness import generate as g

MODEL = "Qwen/Qwen3.8-27B"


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
