"""Resolve only the project-owned library and the two trusted template inputs."""

import hashlib
from pathlib import Path

API_VERSION = "2.0"
HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "vc_tools"
CONFIGS = HERE.parent / "configs"


def library_digest():
    if LIBRARY.resolve() != LIBRARY or not LIBRARY.is_dir():
        raise ValueError("Invalid vc_tools root")
    h = hashlib.sha256()
    for path in sorted(LIBRARY.rglob("*")):
        if path.is_symlink():
            raise ValueError("Links are not permitted in vc_tools")
        if "__pycache__" in path.parts or path.is_dir():
            continue
        if path.suffix != ".py" or not path.is_file():
            raise ValueError("Unexpected vc_tools file")
        h.update(path.relative_to(LIBRARY).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document(name):
    path = CONFIGS / name
    if name not in ("vc_tools.md", "prompt_enhance.md") or path.resolve() != path or not path.is_file():
        raise ValueError("Invalid project documentation path")
    data = path.read_bytes().decode("utf-8")
    if not data.strip():
        raise ValueError("Empty project document")
    return data


def versions():
    return dict(
        vc_tools_version=API_VERSION,
        vc_tools_sha256=library_digest(),
        vc_tools_docs_sha256=text_digest(document("vc_tools.md")),
        enhance_template_sha256=text_digest(document("prompt_enhance.md")),
    )
