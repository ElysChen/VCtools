"""Per-task snapshots of the command model's input and visible reply."""

import base64
import json
from pathlib import Path

from .agent import clean


class TurnLogError(RuntimeError):
    """A local write failure must never trigger another paid model request."""


def _write(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _extract_images(body, directory):
    """Copy the request, replacing only actual image parts, in message order."""
    images = {}

    def replace(url):
        prefix, comma, payload = url.partition(",")
        if not (comma and prefix.startswith("data:image/") and prefix.endswith(";base64")):
            return url
        mime = prefix[5:-7]
        suffix = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp",
                  "image/gif": "gif"}.get(mime, "bin")
        number = len(images) + 1
        name = f"{number:02d}.{suffix}"
        (directory / name).write_bytes(base64.b64decode(payload, validate=True))
        marker = f"<image_{number:02d}>"
        images[marker] = {"path": f"image/{name}", "mime": mime}
        return marker

    def visit(value):
        if isinstance(value, list):
            return [visit(v) for v in value]
        if not isinstance(value, dict):
            return value
        if value.get("type") in ("input_image", "image_url") and "image_url" in value:
            image = value["image_url"]
            if isinstance(image, dict):
                image = {**image, "url": replace(image["url"])}
            else:
                image = replace(image)
            return {**value, "image_url": image}
        return {k: visit(v) for k, v in value.items()}

    return visit(body), images


def _visible_output(response):
    if hasattr(response, "model_dump"):
        response = response.model_dump()
    items = [p for p in (response or {}).get("output", [])
             if p.get("type") in ("message", "function_call")]
    texts, commands = [], []
    for item in items:
        if item["type"] == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part["text"])
        elif item.get("name") == "bash":
            try:
                command = json.loads(item["arguments"])["command"]
            except (KeyError, TypeError, ValueError):
                continue  # Preserve malformed arguments in the ordered output below.
            if isinstance(command, str):
                commands.append(command)
    return dict(text="\n".join(texts), commands=commands, output=items)


class TurnLog:
    def __init__(self, root: Path):
        self.root = root
        self.number = 0
        self.attempts = 0
        self.response = None

    def request(self, body):
        # Retries use the same prepared context and belong to one agent turn.
        if self.attempts == 0:
            self.number += 1
            self.directory = self.root / f"{self.number:02d}"
            try:
                self.directory.mkdir(mode=0o700, parents=True)
                for name in ("input", "output", "image"):
                    (self.directory / name).mkdir()
                request, images = _extract_images(body, self.directory / "image")
                _write(self.directory / "input/images.json", images)
                _write(self.directory / "input/request.json", request)
            except Exception as exc:
                raise TurnLogError("Could not save model input") from exc
        self.attempts += 1

    def finish(self, error=None):
        if not self.attempts:  # Budget refused before the first request.
            return
        try:
            result = _visible_output(self.response)
            result.update(status="error" if error else "ok", error=error, attempts=self.attempts)
            _write(self.directory / "output/response.json", result)
        except Exception as exc:
            raise TurnLogError("Could not save model output") from exc
        finally:
            self.response = None
            self.attempts = 0
