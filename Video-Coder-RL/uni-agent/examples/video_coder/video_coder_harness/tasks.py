"""Load generation tasks from .jsonl / .json. Each task needs a prompt; everything else is kept as metadata."""

import os
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_FIELD_CANDIDATES = ("prompt", "instruction", "caption", "text", "description")
# Optional image inputs (e.g. a first-frame reference image). A record may give a path string or a list of
# paths; relative paths are resolved against the task file's directory.
IMAGE_FIELD_CANDIDATES = ("first_frame", "first_frame_image", "image", "images", "reference_images")
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class Task:
    id: str
    prompt: str
    meta: dict = field(default_factory=dict)
    images: list[str] = field(default_factory=list)


def _resolve_images(record: dict, base_dir: Path) -> list[str]:
    images: list[str] = []
    for name in IMAGE_FIELD_CANDIDATES:
        if name not in record or record[name] in (None, ""):
            continue
        value = record[name]
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict):  # {"path": ...} / {"url": ...}
                item = item.get("path") or item.get("url") or item.get("data_url")
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"image field {name!r} must be a path string or a list of path strings")
            item = item.strip()
            if item.startswith("data:"):
                images.append(item)
            else:
                p = Path(item).expanduser()
                p = p if p.is_absolute() else (base_dir / p)
                if not p.is_file():
                    raise ValueError(f"image file for field {name!r} not found: {p}")
                images.append(str(p.resolve()))
        break  # first matching image field wins
    return images


def _read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        records = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
        return records
    data = json.loads(text)
    if isinstance(data, dict):  # {"tasks": [...]} or {"data": [...]}
        data = data.get("tasks") or data.get("data")
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of task objects")
    return data


def _resolve_prompt_field(record: dict, prompt_field: str | None) -> str:
    if prompt_field:
        return prompt_field
    for name in PROMPT_FIELD_CANDIDATES:
        if isinstance(record.get(name), str):
            return name
    raise ValueError(f"no prompt field found (tried {PROMPT_FIELD_CANDIDATES}); pass --prompt-field")


def load_tasks(path: str | Path, prompt_field: str | None = None, id_field: str = "id", *, benchmark=False) -> list[Task]:
    path = Path(path)
    records = _read_records(path)
    tasks, seen = [], set()
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {i} is not an object")
        if benchmark: validate_record(record)
        name = _resolve_prompt_field(record, prompt_field)
        prompt = record.get(name)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}: record {i} has empty or non-string {name!r}")
        prompt = prompt.strip()
        raw_id = record.get(id_field)
        task_id = _SAFE_ID.sub("_", str(raw_id)) if raw_id not in (None, "") else hashlib.sha1(prompt.encode()).hexdigest()[:12]
        if not is_safe_task_id(task_id):
            raise ValueError(f"{path}: record {i} has task id {raw_id!r}, which cannot be used as a directory name")
        if task_id in seen:
            raise ValueError(f"{path}: duplicate task id {task_id!r} (record {i})")
        seen.add(task_id)
        meta = {k: v for k, v in record.items() if k not in (name, id_field)}
        tasks.append(Task(id=task_id, prompt=prompt, meta=meta, images=_resolve_images(record, path.parent)))
    return tasks


def is_safe_task_id(task_id: str) -> bool:
    """A task id is used as a directory name under <run>/tasks/: it must not be empty, `.`, `..` or contain `/`."""
    return bool(task_id) and task_id.strip(".") != "" and "/" not in task_id and "\0" not in task_id


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

REPO_ROOT = Path(__file__).resolve().parents[5]

def benchmark_root(root=None):
    selected = root if root is not None else os.environ.get('VC_OPENVID_ROOT')
    if selected is None or (root is None and not selected):
        selected = 'openvid_samples'
    path=Path(os.path.abspath(REPO_ROOT/selected))
    if not path.is_dir() or path.resolve()!=path:
        raise ValueError('Missing or linked sample directory. Set VC_OPENVID_ROOT relative to the project or use an absolute path.')
    return path

def benchmark_record(number, root=None):
    root=benchmark_root(root)
    from PIL import Image
    if not re.fullmatch('0[1-8]',number):
        raise ValueError('Invalid benchmark number')
    text=root/number/'prompt.txt'
    image=root/number/'first_frame.png'
    for p in (text,image):
        if p.resolve()!=p or not p.is_file() or p.stat().st_nlink!=1:
            raise ValueError('Expected direct benchmark file '+p.name)
    with Image.open(image) as im:
        if im.format!='PNG' or im.n_frames!=1: raise ValueError('Single PNG required')
        im.load()
    prompt=text.read_text(encoding='utf-8').strip()
    if not prompt: raise ValueError('Missing prompt')
    return dict(id='openvid_'+number,prompt=prompt,first_frame=str(image))

def validate_record(rec,root=None):
    if not isinstance(rec,dict) or not re.fullmatch(r'openvid_0[1-8]',str(rec.get('id'))):
        raise ValueError('Invalid benchmark id')
    if rec!=benchmark_record(rec['id'][-2:],root):
        raise ValueError('Unexpected input or extra field')

def input_hash(task):
    return dict(id=task.id,text=hashlib.sha256(task.prompt.encode()).hexdigest(),
                images=[file_sha256(p) for p in task.images])
