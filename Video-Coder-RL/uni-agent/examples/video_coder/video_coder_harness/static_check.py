"""Static checks for a generated bpy script, used both as an agent tool and as the acceptance gate.

Without a Blender backend this is the only verification, so it is deliberately conservative:
errors reject the sample, warnings are recorded but do not.
"""

import argparse
import ast
from video_coder_harness.execution_policy import policy_errors
import inspect
from video_coder_harness import vc_tools
import json
import sys
from pathlib import Path

MAX_BYTES = 200_000

FORBIDDEN_MODULES = {
    "subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib",
    "multiprocessing", "ctypes", "shutil", "webbrowser", "asyncio",
}
FORBIDDEN_CALLS = {
    "os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir", "os.removedirs",
    "os.rename", "os.replace", "os.kill", "os.fork", "os.execv", "os.execvp",
    "exec", "eval", "compile", "__import__",
}
FORBIDDEN_BPY_OPS = {
    "bpy.ops.render.opengl",
    "bpy.ops.wm.save_as_mainfile", "bpy.ops.wm.save_mainfile", "bpy.ops.wm.quit_blender",
    "bpy.ops.wm.open_mainfile", "bpy.ops.wm.read_homefile",
}
ANIMATION_MARKERS = {
    "keyframe_insert", "driver_add", "fcurves", "keyframe_points",
    "rigidbody", "rigid_body", "frame_change_pre", "frame_change_post", "constraints",
}


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def library_errors(tree):
    """Check simple call shapes without evaluating any script expressions."""
    imported = any(isinstance(n, ast.Import) and len(n.names)==1
                   and n.names[0].name=='vc_tools' and n.names[0].asname=='vc'
                   for n in tree.body)
    for n in ast.walk(tree):
        reason = None
        if isinstance(n, ast.alias) and (n.asname or n.name.split('.')[0]) == 'vc' and n.name != 'vc_tools':
            reason = 'vc is reserved for import vc_tools as vc'
        elif ((isinstance(n, ast.Name) and n.id=='vc' and isinstance(n.ctx,(ast.Store,ast.Del)))
              or (isinstance(n, (ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='vc')
              or (isinstance(n,ast.arg) and n.arg=='vc')
              or (isinstance(n,(ast.ExceptHandler,ast.MatchAs,ast.MatchStar)) and n.name=='vc')
              or (isinstance(n,ast.MatchMapping) and n.rest=='vc')):
            reason = 'Do not overwrite vc'
        elif isinstance(n,ast.Name) and n.id=='vc' and not imported:
            reason = 'Add import vc_tools as vc at module level'
        elif isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='vc':
            if n.attr not in vc_tools.__all__ or not isinstance(n.ctx,ast.Load):
                reason = f'Use a documented read-only vc function, got vc.{n.attr}'
        elif isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
            fn = n.func
            if (isinstance(fn.value,ast.Name) and fn.value.id=='vc' and fn.attr in vc_tools.__all__
                    and not any(isinstance(a,ast.Starred) for a in n.args)
                    and all(k.arg is not None for k in n.keywords)):
                try:
                    inspect.signature(getattr(vc_tools,fn.attr)).bind(*n.args, **{k.arg:k.value for k in n.keywords})
                except TypeError as exc:
                    reason = f'vc.{fn.attr} | {exc}'
        if reason:
            yield f'main.py:{n.lineno} | {reason}'


def check_source(source: str) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if len(source.encode()) > MAX_BYTES:
        errors.append(f"script is larger than {MAX_BYTES} bytes")
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {"ok": False, "errors": [f"SyntaxError: {e.msg} (line {e.lineno})"], "warnings": [], "stats": {}}

    imports: set[str] = set()
    calls: set[str] = set()
    attrs: set[str] = set()
    assigned_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            calls.add(_dotted(node.func))
        elif isinstance(node, ast.Attribute):
            attrs.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            attrs.add(node.value)  # e.g. keyframe_insert(data_path=...) or getattr(obj, "constraints")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assigned_attrs.update(t.attr for t in targets if isinstance(t, ast.Attribute))

    if "bpy" not in imports:
        errors.append("script does not import bpy")
    for mod in sorted(imports & FORBIDDEN_MODULES):
        errors.append(f"forbidden import: {mod}")
    for call in sorted(calls & (FORBIDDEN_CALLS | FORBIDDEN_BPY_OPS)):
        errors.append(f"forbidden call: {call} (only the video render may write output)")
    errors.extend(policy_errors(tree))
    errors.extend(library_errors(tree))
    has_camera = "camera" in assigned_attrs or "bpy.ops.object.camera_add" in calls
    if not has_camera:
        errors.append("no camera: create a camera and assign it to scene.camera")
    if not (attrs & ANIMATION_MARKERS) and calls.isdisjoint({"vc.morph_track", "vc.keyframe_track", "vc.loft_track", "vc.sweep_track"}):
        warnings.append("no animation detected (keyframes, drivers, constraints or physics)")
    if "open" in calls:
        warnings.append("script calls open(); external files are not available")

    stats = {"lines": len(source.encode().splitlines()), "bytes": len(source.encode()), "n_bpy_ops_calls": sum(c.startswith("bpy.ops.") for c in calls)}
    return {"ok": not errors, "errors": errors, "warnings": warnings, "stats": stats}


def check_file(path: Path) -> dict:
    if not path.is_file():
        return {"ok": False, "errors": [f"{path} not found"], "warnings": [], "stats": {}}
    return check_source(path.read_text(encoding="utf-8", errors="replace"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Static checks for a Blender bpy script.")
    parser.add_argument("script", nargs="?", default="main.py")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = check_file(Path(args.script))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("STATIC CHECK " + ("PASSED" if result["ok"] else "FAILED"))
        for e in result["errors"]:
            print(f"error: {e}")
        for w in result["warnings"]:
            print(f"warning: {w}")
        if result["stats"]:
            print(f"stats: {json.dumps(result['stats'])}")
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
