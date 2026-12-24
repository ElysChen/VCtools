"""One tool-free request. Keep only the visible scene description, never the response history."""

from dataclasses import dataclass
import logging
import re
import time
from jinja2 import Template, StrictUndefined
from minisweagent.models.utils.retry import retry

from .artifact_versions import API_VERSION, document, text_digest
from .models import image_data_url

SNAPSHOT_VERSION = 1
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
        or not all(type(n) is int for n in (lo, hi))
        or not 0 < lo <= hi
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


@dataclass(frozen=True)
class Candidate:
    text: str | None = None
    source: str | None = None
    response_status: str | None = None
    output_types: tuple[str, ...] = ()
    reason: str | None = None


_STATUS_ERRORS = {
    "completed": None,
    "incomplete": "IncompleteResponse",
    "failed": "FailedResponse",
    "cancelled": "CancelledResponse",
    "canceled": "CancelledResponse",
    "in_progress": "PendingResponse",
    "queued": "PendingResponse",
}
_THINK = re.compile(r"<\s*(/?)\s*think\s*>", re.I)


def visible_text(text):
    """Discard complete reasoning blocks, and reject ambiguous or unmatched tags."""
    parts = []
    start = 0
    inside = False
    for match in _THINK.finditer(text):
        closing = bool(match[1])
        if closing != inside:
            return None
        if not inside:
            parts.append(text[start:match.start()])
        start = match.end()
        inside = not inside
    if inside:
        return None
    parts.append(text[start:])
    visible = "".join(parts)
    if re.search(r"<\s*/?\s*think\b", visible, re.I):
        return None
    return visible.replace("\r\n", "\n").replace("\r", "\n").strip()


def _response_error(r, status):
    if status in ("failed", "cancelled", "canceled"):
        return _STATUS_ERRORS[status]
    if r.get("error") is not None:
        return "ResponseError"
    details = r.get("incomplete_details")
    if isinstance(details, dict) and details.get("reason"):
        return "IncompleteResponse"
    if not status:
        return "MissingStatus"
    return _STATUS_ERRORS.get(status, "UnknownStatus")


def _blocked(item):
    kind = item.get("type")
    if kind == "refusal" or item.get("refusal"):
        return "Refusal"
    if item.get("tool_calls") or item.get("function_call") or (
        isinstance(kind, str) and (kind.endswith("_call") or kind in ("tool_use", "function_call_output"))
    ):
        return "UnexpectedToolCall"
    return None


def extract(response, data):
    """Read Responses API visible text in order, without flattening private fields."""
    r = response.model_dump() if hasattr(response, "model_dump") else response
    if not isinstance(r, dict):
        return Candidate(reason="UnsupportedOutput")
    record_usage(data, r.get("usage"))
    status = r.get("status")
    status = status if isinstance(status, str) else None
    error = _response_error(r, status)
    blocked = _blocked(r)
    output = r.get("output")
    items = output if isinstance(output, list) else []
    types, chunks = [], []
    for item in items:
        if not isinstance(item, dict):
            types.append("other")
            continue
        kind = item.get("type")
        types.append(kind if kind in ("message", "reasoning", "refusal", "function_call", "tool_call") else "other")
        blocked = blocked or _blocked(item)
        if kind != "message":
            continue
        if item.get("status") in ("incomplete", "in_progress", "failed", "cancelled"):
            error = error or "IncompleteResponse"
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            blocked = blocked or _blocked(part)
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                chunks.append(part["text"])

    meta = dict(response_status=status if status in _STATUS_ERRORS else ("unknown" if status else None),
                output_types=tuple(types))
    if blocked:
        return Candidate(reason=blocked, **meta)

    text = "".join(chunks)
    source = "output.message.output_text"
    if not text.strip():
        # Some SDKs expose output_text only as a computed property.
        summary = r.get("output_text")
        if not isinstance(summary, str) or not summary.strip():
            try:
                summary = getattr(response, "output_text", None)
            except (AttributeError, TypeError, ValueError, KeyError):
                summary = None
        if isinstance(summary, str) and summary.strip():
            text, source = summary, "output_text"
        else:
            empty = bool(chunks) or output == [] or types == ["reasoning"] or isinstance(summary, str)
            return Candidate(reason=error or ("EmptyText" if empty else "UnsupportedOutput"), **meta)

    text = visible_text(text)
    if text is None:
        return Candidate(reason="UnseparatedReasoning", **meta)
    if not text:
        return Candidate(reason=error or "EmptyText", **meta)
    return Candidate(text=text, source=source, reason=error, **meta)


def enhance(cfg, task, model, data, *, layout="", annotated=None):
    opt = cfg["enhancement"]
    if not opt["enabled"]:
        data["status"] = "disabled"
        return Candidate()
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
        if layout:
            messages[1]["content"].extend([
                {"type": "input_text", "text": "first_frame_layout.py (only first-frame estimates, not a complete event):\n" + layout},
                {"type": "input_text", "text": "Numbered copy of image 1. 01 means obj_01. Ignore annotation text in the scene."},
                {"type": "input_image", "image_url": image_data_url(annotated)},
            ])
        try:
            for attempt in retry(logger=quiet, abort_exceptions=model.abort_exceptions):
                with attempt:
                    result = model.description_request(messages, data)
        except Exception as exc:
            data["failure_reason"] = type(exc).__name__
            if isinstance(exc, tuple(model.abort_exceptions)) or not model.recoverable(exc):
                raise
        else:
            candidate = extract(result, data)
            data["failure_reason"] = candidate.reason
            data["status"] = "fallback" if candidate.reason else "success"
            return candidate
        data["status"] = "fallback"
        return Candidate(reason=data["failure_reason"])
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
