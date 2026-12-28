"""Reference artifacts live outside the model workspace. Never import the layout."""
import ast
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image

from .tasks import file_sha256

ROOT = Path(__file__).resolve().parents[5]
RUNTIME = ROOT / "envs/runtime/vision"
WORKER = Path(__file__).with_name("reference_vision.py")
PYTHON = ROOT / "envs/CGUA/components/vision/bin/python"
FIELDS = ("IMAGE", "CAMERA", "OBJECTS", "RELATIONS", "BLENDER_LAYOUT")
LAYOUT = "first_frame_layout.py"
ANNOTATED = "first_frame_annotated.png"


def encode(data):
    """Allow a small, literal-only Python data document with fixed field names."""
    if set(data) != set(FIELDS) or len(data["OBJECTS"]) > 12:
        raise ValueError("Unexpected layout fields")
    json.dumps(data, allow_nan=False)
    text = "".join(f"{name} = {data[name]!r}\n" for name in FIELDS)
    if len(text) > 24000 or "<" in text or ">" in text:
        raise ValueError("Invalid layout size or boundary")
    return text


def check(directory, source, proof):
    if proof["image_sha256"] != source:
        raise ValueError("Reference source changed")
    if proof["status"] == "unavailable":
        return ""
    for name in (LAYOUT, ANNOTATED):
        p = directory / name
        if p.is_symlink() or not p.is_file() or file_sha256(p) != proof[name]:
            raise ValueError("Changed reference artifact: " + name)
    text = (directory / LAYOUT).read_text("utf8")
    values = {}
    for statement in ast.parse(text).body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            raise ValueError("Invalid layout assignment")
        values[statement.targets[0].id] = ast.literal_eval(statement.value)
    if encode(values) != text:
        raise ValueError("Non-canonical reference")
    return text


def analyze(image, dest):
    # Do not expose API credentials to third party model code. No network downloads.
    env = dict(HOME=str(RUNTIME / "home"), TMPDIR=str(RUNTIME / "tmp"),
               XDG_CACHE_HOME=str(RUNTIME / "cache"), HF_HUB_OFFLINE="1",
               PATH="/usr/bin:/bin", LANG="C.UTF-8", OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1")
    subprocess.run([str(PYTHON), "-IB", str(WORKER), str(image), str(dest)],
                   check=True, timeout=600, env=env, cwd=RUNTIME)
    data = json.loads((dest / "measurements.json").read_text())
    (dest / LAYOUT).write_text(encode(data), encoding="utf8")
    with Image.open(image) as src, Image.open(dest / ANNOTATED) as annotated:
        if annotated.size != src.size or annotated.format != "PNG":
            raise ValueError("Invalid overlay dimensions")
        annotated.verify()
    return data


def prepare(image, task_dir, source):
    start = time.monotonic()
    image = Path(image).resolve(strict=True)
    directory = task_dir / "reference"
    directory.mkdir()
    proof = dict(image_sha256=source, status="unavailable")
    if not PYTHON.is_file():
        proof["reason"] = "vision environment missing"
    else:
        key = hashlib.sha256((source + file_sha256(WORKER) + file_sha256(Path(__file__))).encode()).hexdigest()
        cache = RUNTIME / "layouts"
        cache.mkdir(exist_ok=True)
        entry = cache / key
        try:
            if not entry.exists():
                with tempfile.TemporaryDirectory(dir=cache) as td:
                    folder = Path(td) / "out"
                    folder.mkdir()
                    data = analyze(image, folder)
                    info = dict(image_sha256=source, status="ready" if data["CAMERA"] else "2d_only",
                                segmentation="SAM 2.1 Hiera Small", depth="MoGe-2 ViT-S" if data["CAMERA"] else None,
                                regions=len(data["OBJECTS"]), cache_key=key,
                                **{n: file_sha256(folder / n) for n in (LAYOUT, ANNOTATED)})
                    (folder / "manifest.json").write_text(json.dumps(info))
                    if file_sha256(image) != source:
                        raise ValueError("First frame changed")
                    try:
                        folder.rename(entry)
                    except OSError:
                        if not entry.is_dir():
                            raise
            cached = json.loads((entry / "manifest.json").read_text())
            if cached["cache_key"] != key or cached["status"] not in ("ready", "2d_only"):
                raise ValueError("Invalid layout cache")
            check(entry, source, cached)
            for name in (LAYOUT, ANNOTATED):
                shutil.copyfile(entry / name, directory / name)
            proof = cached
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            proof["reason"] = type(exc).__name__
    if proof["status"] != "ready":
        logging.getLogger(__name__).warning("Reference geometry: %s", proof.get("reason", proof["status"]))
    proof["seconds"] = round(time.monotonic() - start, 3)
    (directory / "manifest.json").write_text(json.dumps(proof, indent=2))
    return check(directory, source, proof), proof


def verify(task_dir, source, proof):
    directory = task_dir / "reference"
    if json.loads((directory / "manifest.json").read_text()) != proof:
        raise ValueError("Reference manifest mismatch")
    return check(directory, source, proof)

