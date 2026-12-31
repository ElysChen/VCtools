"""Render offline Qwen3.8 inputs and mask every position except the current decision."""
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def fingerprint(model_dir: Path) -> str:
    """Identify local tokenizer, processor, template and serialization dependencies."""
    root = Path(model_dir)
    files = {}
    for name in (
        "config.json", "preprocessor_config.json", "processor_config.json",
        "chat_template.jinja", "chat_template.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "merges.txt", "vocab.json",
    ):
        path = root / name
        if path.is_file():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not {"config.json", "tokenizer.json"} <= files.keys():
        raise ValueError("missing local Qwen model or tokenizer configuration")
    deps = {name: version(name) for name in (
        "transformers", "tokenizers", "torchvision", "torch", "pillow", "jinja2"
    )}
    return _digest({"files": files, "packages": deps})


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def load_processor(model_dir: Path):
    from transformers import AutoProcessor

    root = Path(model_dir).resolve(strict=True)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    processor.sft_sha256 = fingerprint(root)
    return processor


def _images(row, root):
    paths = []
    for msg in row["messages"]:
        content = msg["content"]
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError("unsupported message content")
        for part in content:
            if part["type"] == "image" and set(part) == {"type", "image"}:
                paths.append(part["image"])
            elif part["type"] != "text" or set(part) != {"type", "text"}:
                raise ValueError("expected text or a local image reference")
    if paths != row["images"]:
        raise ValueError("ordered images do not match message references")
    images, hashes = [], []
    root = Path(root).resolve(strict=True)
    for name in paths:
        rel = Path(name)
        path = root / rel
        if rel.parent != Path("images") or path.resolve(strict=True) != path:
            raise ValueError("expected a local content-addressed image")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != rel.stem:
            raise ValueError("image hash mismatch")
        hashes.append(digest)
        with Image.open(BytesIO(data)) as image:
            images.append(image.convert("RGB"))
    return images, hashes


def _process(processor, text, images):
    batch = dict(processor(text=[text], images=images or None, return_tensors="pt",
                           padding=False, truncation=False))
    grid = batch.get("image_grid_thw")
    if len(images) != (len(grid) if grid is not None else 0):
        raise ValueError("image count changed in processor")
    return batch


def _expanded_prompt(processor, prompt, batch):
    """Tokenize separately at the supervision boundary without preprocessing images twice."""
    text_ids = processor.tokenizer.encode(prompt, add_special_tokens=False)
    grid = batch.get("image_grid_thw")
    counts = [] if grid is None else (
        grid.prod(dim=-1) // processor.image_processor.merge_size**2
    ).tolist()
    if text_ids.count(processor.image_token_id) != len(counts):
        raise ValueError("image placeholders do not match the vision grid")
    if not counts:
        return text_ids
    expanded = []
    repeats = iter(counts)
    for token in text_ids:
        if token == processor.image_token_id:
            expanded.extend([token] * next(repeats))
        else:
            expanded.append(token)
    return expanded


def native_prompt(row, root, processor):
    """Return the image-expanded thinking prompt and its binding to the ordered images."""
    if (row["source"] != "general" or row["messages"][-1]["role"] != "user"
            or row.get("tools") or row["reasoning_effort"] not in ("low", "medium", "xhigh")):
        raise ValueError("invalid native VQA prompt")
    images, hashes = _images(row, root)
    prompt = processor.apply_chat_template(
        row["messages"], enable_thinking=True, reasoning_effort=row["reasoning_effort"],
        tokenize=False, add_generation_prompt=True,
    )
    if not prompt.endswith("<think>\n"):
        raise ValueError("unexpected native thinking prefix")
    batch = _process(processor, prompt, images)
    digest = _digest({"processor_sha256": processor.sft_sha256, "images": hashes,
                      "input_ids": batch["input_ids"][0].tolist()})
    return batch, digest


def _native(row, root, processor):
    import torch

    if row["processor_sha256"] != processor.sft_sha256:
        raise ValueError("native processor fingerprint mismatch")
    batch, digest = native_prompt(row, root, processor)
    if row["prompt_sha256"] != digest:
        raise ValueError("native prompt hash mismatch")
    ids = row["answer_ids"]
    vocab_size = len(processor.tokenizer)
    if not isinstance(ids, list) or not ids or any(
        type(token) is not int or not 0 <= token < vocab_size for token in ids
    ):
        raise ValueError("invalid native continuation IDs")
    text = processor.tokenizer.decode(ids, skip_special_tokens=False)
    if (not text.endswith(END) or text.count(END) != 1 or text.count("</think>") != 1
            or not text[:-len(END)].partition("</think>")[2].strip()
            or any(s in text for s in ("<think>", "<|im_start|>", "<|image_pad|>", "<|video_pad|>"))):
        raise ValueError("native continuation must close thinking, answer, then end")
    start = batch["input_ids"].size(1)
    for key, extension in (("input_ids", ids), ("attention_mask", [1] * len(ids)),
                           ("mm_token_type_ids", [0] * len(ids))):
        if key in batch:
            batch[key] = torch.cat((batch[key], batch[key].new_tensor([extension])), dim=1)
    return batch, start, len(ids)


def _check_target(row, answer):
    msg = row["messages"][-1]
    text = msg["content"].strip()
    if not answer or any(s in answer for s in ("<think>", "</think>", END, "<|im_start|>")):
        raise ValueError("invalid non-thinking answer")
    if row["source"] == "agent":
        calls = msg.get("tool_calls", [])
        if len(calls) != 1 or calls[0]["function"]["name"] != "bash":
            raise ValueError("expected one Bash decision")
        args = calls[0]["function"]["arguments"]
        if not isinstance(args, dict) or set(args) != {"command"} or not args["command"].strip():
            raise ValueError("expected a nonempty command object")
        command = args["command"]
        # The student's Jinja template wraps the literal command in these delimiters.
        target = ("<tool_call>\n<function=bash>\n<parameter=command>\n" + command
                  + "\n</parameter>\n</function>\n</tool_call>")
        if (answer != (text + "\n\n" if text else "") + target
                or answer.count("<tool_call>") != 1 or answer.count("</parameter>") != 1):
            raise ValueError("ambiguous tool call or changed command")
    elif row["source"] != "general" or row["mode"] != "answer" or answer != text:
        raise ValueError("invalid answer-only target")


def _nonthinking(row, root, processor):
    messages = row["messages"]
    if messages[-1]["role"] != "assistant" or any(m.get("reasoning_content") for m in messages):
        raise ValueError("expected a visible final assistant decision")
    if bool(row.get("tools")) != (row["source"] == "agent"):
        raise ValueError("unexpected tools for data source")
    opts = dict(tools=row.get("tools") or None, tokenize=False, enable_thinking=False)
    prompt = processor.apply_chat_template(messages[:-1], add_generation_prompt=True, **opts)
    full = processor.apply_chat_template(messages, add_generation_prompt=False, **opts)
    if not prompt.endswith(EMPTY_THINK) or not full.startswith(prompt):
        raise ValueError("student inference prefix mismatch")
    answer, stop, trailing = full[len(prompt):].rpartition(END)
    if not stop or trailing.strip():
        raise ValueError("assistant ending missing or followed by extra content")
    _check_target(row, answer)
    images, _ = _images(row, root)
    batch = _process(processor, full, images)
    prefix = _expanded_prompt(processor, prompt, batch)
    target = processor.tokenizer.encode(answer + stop, add_special_tokens=False)
    tail = processor.tokenizer.encode(trailing, add_special_tokens=False)
    if batch["input_ids"][0].tolist() != prefix + target + tail:
        raise ValueError("token merge across label boundary or incorrect image expansion")
    if processor.tokenizer.decode(target, clean_up_tokenization_spaces=False) != answer + stop:
        raise ValueError("decoded labels differ from the decision")
    return batch, len(prefix), len(target)


def encode(row, root: Path, processor):
    """Return unshifted causal-LM labels and lengths for exactly one sample."""
    import torch

    if row["source"] == "general" and row["mode"] == "native":
        batch, start, count = _native(row, root, processor)
    else:
        batch, start, count = _nonthinking(row, root, processor)
    ids = batch["input_ids"]
    labels = torch.full_like(ids, -100)
    labels[:, start:start + count] = ids[:, start:start + count]
    batch["labels"] = labels
    info = dict(prompt_tokens=start, target_tokens=count, total_tokens=ids.size(1),
                image_count=len(row["images"]))
    return batch, info
