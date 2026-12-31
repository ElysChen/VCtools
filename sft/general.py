"""Convert an explicitly supplied general QA bank; never generate an answer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty {key}")
    return value


def _copy_image(path, base, root):
    src = (base / path).resolve(strict=True)
    if not src.is_relative_to(base) or not src.is_file():
        raise ValueError("image escapes the input root")
    raw = src.read_bytes()
    with Image.open(src) as im:
        ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(im.format)
        if not ext or im.is_animated:
            raise ValueError("expected one still PNG/JPEG/WebP")
        im.verify()
    name = f"images/{hashlib.sha256(raw).hexdigest()}.{ext}"
    if not (root / name).exists():
        (root / name).write_bytes(raw)
    return name


def convert(row, base, root):
    """images in declared order, then the question. No agent tools or metadata."""
    qid, question = _text(row, "id"), _text(row, "question")
    paths = row.get("images", [])
    if not isinstance(paths, list) or any(not isinstance(p, str) for p in paths):
        raise ValueError("images must be an ordered list of paths")
    images = [_copy_image(p, base, root) for p in paths]
    content = [{"type": "image", "image": p} for p in images]
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]
    result = dict(id=qid, group_id=_text(row, "group_id") if "group_id" in row else qid,
                  source="general", mode=row.get("mode", "answer"), images=images,
                  messages=messages, meta={"origin": row.get("origin", "")})
    if result["mode"] == "answer":
        messages.append({"role": "assistant", "content": _text(row, "answer")})
    elif result["mode"] == "native":
        ids = row.get("answer_ids")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("expected nonempty native answer_ids")
        result.update(answer_ids=ids, processor_sha256=_text(row, "processor_sha256"),
                      prompt_sha256=_text(row, "prompt_sha256"),
                      reasoning_effort=_text(row, "reasoning_effort"))
    else:
        raise ValueError("unknown answer mode")
    return result


def import_general(src, data_dir):
    src, data_dir = src.resolve(strict=True), data_dir.resolve(strict=True)
    dest = data_dir / "general"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    seen, groups = set(), {}
    root = Path(tempfile.mkdtemp(dir=data_dir, prefix=".general-"))
    try:
        (root / "images").mkdir()
        with (root / "train.jsonl").open("w") as train, (root / "val.jsonl").open("w") as val, src.open() as f:
            for line_no, line in enumerate(f, 1):
                try:
                    raw = json.loads(line)
                    split = raw.get("split", "train")
                    out = {"train": train, "val": val}[split]
                    item = convert(raw, src.parent, root)
                    if item["id"] in seen:
                        raise ValueError("duplicate ID")
                    seen.add(item["id"])
                    keys = [("group", item["group_id"]), ("question", raw["question"].strip(), tuple(item["images"]))]
                    keys.extend(("image", name) for name in item["images"])
                    if any(groups.setdefault(k, split) != split for k in keys):
                        raise ValueError("general train/val overlap")
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                except Exception as exc:
                    raise ValueError(f"general input line {line_no}: {exc}") from exc
        if not (root / "train.jsonl").stat().st_size:
            raise ValueError("no general training data")
        root.rename(dest)
    finally:
        if root.exists():
            shutil.rmtree(root)
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print("Imported general rows:", import_general(args.input, args.data))
