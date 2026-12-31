"""Normalize the selected Astra inputs once. Pass just one checked entry to each worker."""
import hashlib
import io
import json
import os
from pathlib import Path
import re

# Sample names double as directory names. Avoid collisions with control files.
RESERVED = {"monitoring", "batch_config.json", "batch_status.json", "scheduler.log",
            "dataset_manifest.jsonl", "collection_index.jsonl"}


def sample_id(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value)
            or value in RESERVED):
        raise ValueError(f"Invalid or reserved sample ID {value!r}")
    return value


def direct(path, *, directory=False):
    p = Path(os.path.abspath(path))
    if (p.resolve() != p or not (p.is_dir() if directory else p.is_file())
            or (not directory and p.stat().st_nlink != 1)):
        raise ValueError(f"Expected a direct {'directory' if directory else 'file'}: {p}")
    return p


def parse_line(line, base):
    row = json.loads(line.decode("utf-8"))
    if not isinstance(row, dict) or set(row) != {"id", "prompt", "first_frame"}:
        raise ValueError("Expected exactly id, prompt and first_frame")
    n = sample_id(row["id"])
    image = row["first_frame"]
    if not isinstance(image, str) or not image.strip() or "://" in image or image.startswith("data:"):
        raise ValueError(f"{n}: expected a local first_frame path")
    if ".." in Path(image).parts:
        raise ValueError(f"{n}: parent traversal in first_frame")
    return n, row["prompt"], base / image


def candidates(root, manifest):
    if root is not None:
        for child in sorted(direct(root, directory=True).iterdir()):
            if child.is_symlink():
                raise ValueError(f"Linked input: {child}")
            if child.is_dir():
                yield sample_id(child.name), {"text_path": str(child / "prompt.txt")}
        return
    path = direct(manifest)
    with path.open("rb") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                n, _, _ = parse_line(line, path.parent)
            except ValueError as exc:
                raise ValueError(f"Invalid manifest line {number}: {exc}") from exc
            yield n, {"manifest": str(path), "byte_offset": f.tell() - len(line)}


def read_entry(n, source, *, inspect_image):
    if "manifest" in source:
        path = direct(source["manifest"])
        with path.open("rb") as f:
            f.seek(source["byte_offset"])
            found, text, image = parse_line(f.readline(), path.parent)
        if found != n:
            raise ValueError(f"{n}: manifest changed")
    else:
        path = direct(source["text_path"])
        text = path.read_text(encoding="utf-8")
        image = path.with_name("first_frame.png")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{n}: empty or invalid prompt")
    text = text.strip()
    image = direct(image)
    data = image.read_bytes()
    if inspect_image:
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format != "PNG" or im.n_frames != 1:
                    raise ValueError(f"{n}: single PNG required")
                im.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{n}: invalid PNG") from exc
    task = "openvid_" + n
    hashes = dict(id=task, text=hashlib.sha256(text.encode()).hexdigest(),
                  images=[hashlib.sha256(data).hexdigest()])
    return dict(id=n, task_id=task, source=source, prompt=text, first_frame=str(image),
                input_sha256=hashes)


def task_record(entry):
    """Re-read a single source, including its original JSONL line. Never forward control fields."""
    current = read_entry(sample_id(entry["id"]), entry["source"], inspect_image=False)
    if current != entry:
        raise ValueError(f"{entry['id']}: input changed")
    return dict(id=current["task_id"], prompt=current["prompt"], first_frame=current["first_frame"])


def load_dataset(root, manifest, offset=0, limit=0, ids=None):
    if (root is None) == (manifest is None) or offset < 0 or limit < 0:
        raise ValueError("Choose one data source and a nonnegative range")
    wanted = {sample_id(n) for n in ids} if ids else None
    if wanted and (offset or limit or len(wanted) != len(ids)):
        raise ValueError("Choose a range or distinct IDs")
    seen, entries = set(), {}
    for index, (n, source) in enumerate(candidates(root, manifest)):
        if n in seen:
            raise ValueError(f"Duplicate ID: {n}")
        seen.add(n)
        if index < offset or (limit and len(entries) >= limit) or (wanted and n not in wanted):
            continue
        entries[n] = read_entry(n, source, inspect_image=True)
    if wanted and wanted - seen:
        raise ValueError(f"Missing IDs: {sorted(wanted - seen)}")
    if not entries:
        raise ValueError("Empty selection")
    return entries
