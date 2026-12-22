"""A single independent multimodal task. Never log the completion or attach its history."""

import logging
import re
import time
from jinja2 import Template, StrictUndefined
from minisweagent.models.utils.retry import retry

from .artifact_versions import API_VERSION, document, text_digest
from .models import image_data_url

HEADINGS = (
    "Scene Overview",
    "Entities",
    "Spatial Relationships",
    "Camera and Composition",
    "Appearance and Lighting",
    "Motion and Timeline",
    "Constraints and Uncertainty",
)
BOUNDARY = re.compile(r"</?scene_description>", re.I)
# Tenacity's default retry logger includes exception messages; avoid logging API payloads.
quiet = logging.getLogger(__name__ + ".attempts")
quiet.propagate = False
quiet.addHandler(logging.NullHandler())


def original(text):
    return BOUNDARY.sub(lambda m: m.group().replace("<", "&lt;").replace(">", "&gt;"), text)


def validate_config(cfg):
    opt = cfg["enhancement"]
    lo, hi = opt["target_words"]
    if (
        type(opt["enabled"]) is not bool
        or opt["on_invalid"] != "original"
        or not all(type(n) is int for n in (lo, hi, opt["max_words"]))
        or not 0 < lo <= hi <= opt["max_words"]
        or opt["template"] != "prompt_enhance.md"
        or cfg["vc_tools"] != {"documentation": "vc_tools.md", "api_version": API_VERSION}
    ):
        raise ValueError("Unsupported enhancement or library configuration")
    instructions(cfg)


def instructions(cfg):
    h = cfg["harness"]
    opt = cfg["enhancement"]
    lo, hi = opt["target_words"]
    return Template(document(opt["template"]), undefined=StrictUndefined).render(
        frame_count=h["frame_count"],
        fps=h["fps"],
        duration=h["frame_count"] / h["fps"],
        min_words=lo,
        max_words=hi,
    )


def stats(model):
    return dict(
        status="pending",
        model_name=model,
        n_requests=0,
        seconds=0.0,
        input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        visible_output_tokens=None,
        usage_complete=False,
        failure_reason=None,
    )


def record_usage(data, usage):
    if not isinstance(usage, dict):
        return
    for key in ("input_tokens", "output_tokens"):
        if type(usage.get(key)) is int and usage[key] >= 0:
            data[key] = usage[key]
    details = usage.get("output_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    total = data["output_tokens"]
    if type(reasoning) is int and total is not None and 0 <= reasoning <= total:
        data["reasoning_tokens"] = reasoning
        data["visible_output_tokens"] = total - reasoning
        data["usage_complete"] = data["input_tokens"] is not None and data["n_requests"] == 1


def valid_brief(text, maximum):
    if not text.startswith("## ") or BOUNDARY.search(text) or "```" in text or len(text.split()) > maximum:
        return False
    headings = list(re.finditer(r"^## ([^\n]+)$", text, re.M))
    if tuple(m.group(1) for m in headings) != HEADINGS:
        return False
    ends = [m.start() for m in headings[1:]] + [len(text)]
    return all(text[m.end() : end].strip() for m, end in zip(headings, ends))


def extract(response, data, maximum):
    r = response.model_dump() if hasattr(response, "model_dump") else response
    if not isinstance(r, dict):
        return None
    record_usage(data, r.get("usage"))
    if r.get("status") != "completed" or not isinstance(r.get("output"), list):
        return None
    chunks = []
    for item in r["output"]:
        if not isinstance(item, dict):
            return None
        if item.get("type") == "reasoning":
            continue
        if item.get("type") != "message" or not isinstance(item.get("content"), list):
            return None
        for part in item["content"]:
            if (
                not isinstance(part, dict)
                or part.get("type") != "output_text"
                or not isinstance(part.get("text"), str)
            ):
                return None
            chunks.append(part["text"])
    text = "".join(chunks).replace("\r\n", "\n").strip()
    return text if valid_brief(text, maximum) else None


def enhance(cfg, task, model, data):
    opt = cfg["enhancement"]
    if not opt["enabled"]:
        data["status"] = "disabled"
        return original(task.prompt)
    start = time.monotonic()
    data["status"] = "error"
    try:
        messages = [
            {"role": "system", "content": instructions(cfg)},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": task.prompt},
                    {"type": "input_image", "image_url": image_data_url(task.images[0])},
                ],
            },
        ]
        try:
            for attempt in retry(logger=quiet, abort_exceptions=model.abort_exceptions):
                with attempt:
                    result = model.description_request(messages, data)
        except Exception as exc:
            data["failure_reason"] = type(exc).__name__
            if isinstance(exc, tuple(model.abort_exceptions)) or not model.recoverable(exc):
                raise
        else:
            brief = extract(result, data, opt["max_words"])
            if brief is not None:
                data["status"] = "success"
                return brief
            data["failure_reason"] = "InvalidBrief"
        data["status"] = "fallback"
        return original(task.prompt)
    except Exception as exc:
        data["failure_reason"] = type(exc).__name__
        raise
    finally:
        data["seconds"] = round(time.monotonic() - start, 3)


def bind(data, effective, prompts):
    data.update(
        effective_prompt_sha256=text_digest(effective),
        system_sha256=text_digest(prompts["system_template"]),
        instance_sha256=text_digest(prompts["instance_template"]),
    )
