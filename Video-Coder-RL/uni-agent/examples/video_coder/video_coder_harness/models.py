"""mini-swe-agent model classes that pass images printed by tools (run_blender's rendered frames) to the model.

A tool prints an image as mini-swe-agent's multimodal tag, usually after a caption line:
    Frame 18 (t = 0.71 s):
    <MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>data:image/jpeg;base64,...</MSWEA_MULTIMODAL_CONTENT>
The tags are cut out of the text *before* the observation template runs (the template truncates long outputs),
and the images are attached to the tool result as real image parts, each preceded by its caption:
    Responses API: function_call_output.output = [input_text, input_text(caption), input_image, ...]
    Chat Completions: tool message content = [text, text(caption), image_url, ...]
Select with `model_class: video_coder_harness.models.VisualResponseModel` (teacher) or `video_coder_harness.models.VisualChatModel` (vLLM students).
`video_coder_harness.models.VisualChatUserModel` is the fallback for Chat APIs that reject images inside `tool` messages: the tool message keeps
the text, and one `user` message right after it carries the images.

Image input: the agent can also be given reference images (e.g. a first-frame image) together with the text task.
`GuardedAgent.run(..., reference_images=[...])` calls `set_reference_images(...)` on the model; the images are
attached to the first `user` message as real image parts right after the task text:
    Responses API: content = [input_text(task), input_text(caption), input_image, ...]
    Chat Completions: content = [text(task), text(caption), image_url, ...]
An image can be a local file path, a data URL, or a dict {"path"|"url"|"data_url": ..., "caption": ...}.
"""

import base64
import json
import mimetypes
import re
from pathlib import Path

from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_response_model import LitellmResponseModel
from minisweagent.models.utils.actions_toolcall_response import BASH_TOOL_RESPONSE_API
from minisweagent.models.utils.openai_multimodal import DEFAULT_MULTIMODAL_REGEX

_TAG = re.compile(DEFAULT_MULTIMODAL_REGEX)

DEFAULT_REFERENCE_CAPTION = (
    "Reference image (input, first frame): use this image as the visual reference for the video. "
    "The opening frame of the rendered video should match its composition, objects, colors, materials, lighting and camera view. Build real 3D geometry."
)


def image_data_url(path: str | Path) -> str:
    """Read a local image file and return a base64 data URL (the gateway cannot access local file paths)."""
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def normalize_reference_images(images) -> list[dict]:
    """Normalize reference images to [{"url": data URL, "caption": str}, ...]."""
    normalized = []
    for image in images or []:
        if isinstance(image, str):
            url = image if image.startswith("data:") else image_data_url(image)
            caption = DEFAULT_REFERENCE_CAPTION
        elif isinstance(image, dict):
            raw = image.get("data_url") or image.get("url") or image.get("path")
            if not raw:
                raise ValueError(f"reference image needs 'path', 'url' or 'data_url': {image!r}")
            url = raw if str(raw).startswith("data:") else image_data_url(raw)
            caption = image.get("caption") or DEFAULT_REFERENCE_CAPTION
        else:
            raise TypeError(f"unsupported reference image: {image!r}")
        normalized.append({"url": url, "caption": caption})
    return normalized


class ReferenceImagesMixin:
    """Attach reference images to the first user message (the task message)."""

    _text_part_type = "text"

    def format_observation_messages(self, message, outputs, template_vars=None):
        # Tool messages are JSON, not HTML. Preserve apostrophes and literal backslashes.
        variables = {**(template_vars or {}), "json_text": json.dumps}
        return super().format_observation_messages(message, outputs, variables)

    def set_reference_images(self, images=None) -> None:
        self._reference_images = normalize_reference_images(images)

    def _reference_parts(self, images: list[dict]) -> list[dict]:
        raise NotImplementedError

    def _attach_reference_images(self, msg: dict) -> dict:
        images = getattr(self, "_reference_images", None)
        if not images or msg.get("role") != "user" or not isinstance(msg.get("content"), str):
            return msg
        msg["content"] = [{"type": self._text_part_type, "text": msg["content"]}, *self._reference_parts(images)]
        self._reference_images = []
        return msg

    def format_message(self, **kwargs) -> dict:
        return self._attach_reference_images(super().format_message(**kwargs))


def placeholder(k: int) -> str:
    return f"[image {k} attached below]"


def split_images(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace multimodal tags with numbered placeholders; return the text and [(caption, image URL)]."""
    images: list[tuple[str, str]] = []

    def repl(m: re.Match) -> str:
        if m.group(1).strip() != "image_url":
            return m.group(0)
        before = text[: m.start()].rstrip().splitlines()
        caption = before[-1].strip() if before else ""
        images.append((caption, m.group(2).strip()))
        return placeholder(len(images))

    return _TAG.sub(repl, text), images


def _strip_outputs(outputs: list[dict]) -> tuple[list[dict], list[list[tuple[str, str]]]]:
    stripped, images = [], []
    for out in outputs:
        text=out.get("output") or ""
        imgs=[]
        if out.get("extra",{}).get("directory"):
            text,imgs=split_images(text)
        text=text.replace("<MSWEA_MULTIMODAL_CONTENT>", "[escaped tag]")
        stripped.append({**out, "output": text})
        images.append(imgs)
    return stripped, images


def _caption(k: int, caption: str) -> str:
    return f"image {k}: {caption}" if caption else f"image {k}:"


class VisualResponseModel(ReferenceImagesMixin, LitellmResponseModel):
    _text_part_type = "input_text"
    turn_log = None

    def _query(self, messages, **kwargs):
        # mini-swe-agent has already flattened the selected history at this point.
        if self.turn_log is not None:
            opts = self.config.model_kwargs | kwargs
            allowed = ("parallel_tool_calls", "tool_choice", "reasoning_effort",
                       "temperature", "top_p", "max_output_tokens")
            self.turn_log.request(dict(model=self.config.model_name, input=messages,
                                       tools=[BASH_TOOL_RESPONSE_API],
                                       **{k: opts[k] for k in allowed if k in opts}))
        return super()._query(messages, **kwargs)

    def describe(self, messages):
        """One tool-free request using the same effective provider and model."""
        import litellm
        opts = dict(self.config.model_kwargs)
        for key in ('tools','tool_choice','parallel_tool_calls'):
            opts.pop(key,None)
        return litellm.responses(model=self.config.model_name,input=messages,**opts)

    def _reference_parts(self, images: list[dict]) -> list[dict]:
        parts = []
        for k, image in enumerate(images, 1):
            parts += [{"type": "input_text", "text": f"image {k}: {image['caption']}"},
                      {"type": "input_image", "image_url": image["url"]}]
        return parts

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        stripped, images = _strip_outputs(outputs)
        msgs = super().format_observation_messages(message, stripped, template_vars)
        for msg, imgs in zip(msgs, images):
            if not imgs:
                continue
            parts = []
            for k, (caption, url) in enumerate(imgs, 1):
                parts += [{"type": "input_text", "text": _caption(k, caption)}, {"type": "input_image", "image_url": url}]
            if msg.get("type") == "function_call_output":
                msg["output"] = [{"type": "input_text", "text": msg["output"]}, *parts]
            elif msg.get("type") == "message":
                msg["content"] = [*msg["content"], *parts]
        return msgs


class VisualChatModel(ReferenceImagesMixin, LitellmModel):
    _text_part_type = "text"

    def _reference_parts(self, images: list[dict]) -> list[dict]:
        parts = []
        for k, image in enumerate(images, 1):
            parts += [{"type": "text", "text": f"image {k}: {image['caption']}"},
                      {"type": "image_url", "image_url": {"url": image["url"]}}]
        return parts

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        stripped, images = _strip_outputs(outputs)
        msgs = super().format_observation_messages(message, stripped, template_vars)
        for msg, imgs in zip(msgs, images):
            if not imgs:
                continue
            text = msg["content"] if isinstance(msg["content"], str) else ""
            content = [{"type": "text", "text": text}]
            for k, (caption, url) in enumerate(imgs, 1):
                content += [{"type": "text", "text": _caption(k, caption)}, {"type": "image_url", "image_url": {"url": url}}]
            msg["content"] = content
        return msgs


class VisualChatUserModel(VisualChatModel):
    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        stripped, images = _strip_outputs(outputs)
        msgs = super().format_observation_messages(message, stripped, template_vars)
        content = []
        for i, imgs in enumerate(images, 1):
            for k, (caption, url) in enumerate(imgs, 1):
                label = _caption(k, caption)
                content += [{"type": "text", "text": f"result {i}, {label}" if len(images) > 1 else label},
                            {"type": "image_url", "image_url": {"url": url}}]
        if content:
            msgs.append({"role": "user", "content": [{"type": "text", "text": "Images from the tool output above:"}, *content]})
        return msgs
