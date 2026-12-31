"""Persist the driver's JIT cache between jobs, never share its writable index."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[5]
MAX_BYTES = 1 << 30


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_key():
    # nvidia-smi may enumerate every GPU in the Pod even for a masked CUDA process.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    target = []
    if re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", visible):
        target = ["--id=" + visible]
    info = subprocess.check_output(
        ["nvidia-smi", *target, "--query-gpu=compute_cap,driver_version", "--format=csv,noheader"],
        text=True, timeout=10, env={"PATH": "/usr/bin:/bin:/usr/local/nvidia/bin"})
    match = re.fullmatch(r"\s*(\d+)\.(\d+),\s*([0-9.]+)\s*", info)
    if not match:
        raise ValueError("Expected one CUDA device")
    major, minor, driver = match.groups()
    bpy = version("bpy")
    kernels = Path(sys.prefix) / "lib" / ("python%d.%d" % sys.version_info[:2]) / "site-packages/bpy"
    inputs = sorted(kernels.glob("*/scripts/addons_core/cycles/lib/kernel_compute_*.ptx.zst"))
    key = hashlib.sha256("".join(digest(p) for p in inputs).encode()).hexdigest()[:16]
    return f"bpy-{bpy}-sm{major}{minor}-driver-{driver}-{key}"


def locations(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run ID")
    local = ROOT / "envs/runtime/cache" / ("cuda-" + run_id)
    store = Path(os.environ.get("VC_CUDA_STORE") or ROOT / "envs/runtime/cuda-cache")
    if not store.is_absolute() or store.resolve() != store or local.resolve() != local:
        raise ValueError("Expected real cache directories")
    store.mkdir(mode=0o700, exist_ok=True)
    if store.stat().st_mode & 0o077:
        raise ValueError("Use an owner-only CUDA store")
    return local, store / (cache_key() + ".zip")


def restore(local, archive):
    if local.exists():
        return "local"
    if not archive.exists():
        return "cold"
    if archive.is_symlink() or not archive.is_file():
        raise ValueError("Invalid cache archive")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=local.parent) as tmp:
        items = z.infolist()
        if len(items) > 8192 or sum(i.file_size for i in items) > MAX_BYTES + (1 << 20):
            raise ValueError("Oversize cache")
        manifest = json.loads(z.read("manifest.json"))
        if not manifest or len(items) != len(manifest) + 1:
            raise ValueError("Incomplete cache archive")
        tree = Path(tmp) / "cache"
        tree.mkdir()
        for name, expected in manifest.items():
            if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", name):
                raise ValueError("Invalid cache member")
            path = tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            if digest(path) != expected:
                raise ValueError("Cache digest mismatch")
        tree.rename(local)
    return "restored"


def save(local, archive):
    if not local.is_dir() or local.resolve() != local:
        return 0
    paths = [p for p in sorted(local.rglob("*")) if p.is_file()]
    if not paths or any(p.resolve() != p or p.stat().st_nlink != 1 for p in paths):
        return 0
    size = sum(p.stat().st_size for p in paths)
    if not 0 < size <= MAX_BYTES:
        return 0
    manifest = {p.relative_to(local).as_posix(): digest(p) for p in paths}
    with tempfile.TemporaryDirectory(dir=archive.parent) as d:
        tmp = Path(d) / "snapshot.zip"
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_STORED) as z:
            for name in manifest:
                z.write(local / name, name)
            z.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        # The parent is owner-only. The personal PFS owner must be able to
        # read a file published by a container with a different UID.
        tmp.chmod(0o644)
        tmp.replace(archive)
    return size


def prepare(h):
    if h.get("render_device") != "GPU" or not h.get("cuda_cache_id"):
        return None
    try:
        local, archive = locations(h["cuda_cache_id"])
    except Exception as exc:
        print("CUDA_CACHE unavailable", type(exc).__name__, flush=True)
        return None
    try:
        status = restore(local, archive)
    except Exception as exc:
        print("CUDA_CACHE restore skipped", type(exc).__name__, flush=True)
        status = "invalid"
    print("CUDA_CACHE", status, archive.name, flush=True)
    return local, archive, status


def publish(state, report):
    if not state or not report.get("gpu") or not report.get("ok"):
        return
    local, archive, status = state
    info = dict(source=status, snapshot=archive.name)
    report["cuda_cache"] = info
    try:
        if status == "restored":
            info["bytes"] = sum(p.stat().st_size for p in local.rglob("*") if p.is_file())
        else:
            info["bytes"] = save(local, archive)
        print("CUDA_CACHE", info, flush=True)
    except Exception as exc:
        info["warning"] = type(exc).__name__
        print("CUDA_CACHE save skipped", info["warning"], flush=True)
