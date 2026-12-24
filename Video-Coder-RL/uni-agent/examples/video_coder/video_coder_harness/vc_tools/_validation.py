"""Pure argument checks, shared by public functions and static diagnostics."""

import inspect
import math
import re
from functools import wraps

LIMITS = dict(
    roughness=(0, 1),
    metallic=(0, 1),
    transmission=(0, 1),
    coat=(0, 1),
    sheen=(0, 1),
    bump_distance=(0, 1000),
    bump_strength=(0, 1),
    scale=(1e-6, 100000),
    detail=(0, 15),
    strength=(0, 1000000),
    ior=(1, 4),
    step=(1, 10000),
    segments=(3, 512),
    frame_start=(1, 10000),
    frame_end=(1, 10000),
    depth=(1e-6, 1000000),
)
INTEGERS = {"step", "segments", "frame_start", "frame_end"}
STYLES = {
    'create_ceramic': ('glazed', 'speckled', 'rustic'),
    'create_glass': ('clear', 'frosted', 'scratched'),
    'create_wood': ('classic', 'oak', 'walnut'),
    'create_stone': ('classic', 'granite', 'marble', 'cracked'),
    'create_fabric': ('classic', 'linen', 'plaid'),
    'create_liquid': ('clear', 'rippled', 'cloudy'),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(x, lo=-1e6, hi=1e6):
    return type(x) in (int, float) and lo <= x <= hi and math.isfinite(x)


def vector(v, n):
    if not isinstance(v, (list, tuple)):
        try:
            from mathutils import Vector
        except ImportError:
            return False

        if not isinstance(v, Vector):
            return False
    return len(v) == n and all(number(x) for x in v)


def value_hint(x):
    if type(x) in (float, int, bool):
        return str(x)[:40]
    if isinstance(x, str):
        return repr(x[:24]) if re.fullmatch(r"[\w .#+-]{0,24}", x) else "string"
    return type(x).__name__[:32]


def color(x):
    return isinstance(x, str) and re.fullmatch("#?[0-9a-fA-F]{6}", x)


def field(key, v):
    if key in LIMITS:
        lo, hi = LIMITS[key]
        kind = "integer" if key in INTEGERS else "number"
        require(
            number(v, lo, hi) and (kind != "integer" or type(v) is int),
            f"{key} needs {kind} in [{lo}, {hi}], got {value_hint(v)}",
        )
    elif key == "name":
        require(
            isinstance(v, str) and 1 <= len(v.encode()) <= 63 and re.fullmatch(r"[\w .,'()+-]+", v),
            "name needs 1..63 UTF-8 bytes without paths",
        )
    elif key == "color":
        require(color(v), "color needs six sRGB hex digits, e.g. 387BB5")
    elif key == "colors":
        require(
            isinstance(v, (list, tuple)) and 2 <= len(v) <= 16 and all(map(color, v)),
            "colors needs 2..16 six-digit hex colors",
        )
    elif key == "stops":
        require(
            isinstance(v, (list, tuple))
            and 2 <= len(v) <= 16
            and all(number(x, 0, 1) for x in v)
            and all(a < b for a, b in zip(v, v[1:])),
            "stops must strictly increase within [0, 1]",
        )
    elif key in ("smooth", "caps"):
        require(type(v) is bool, key + " must be a bool")
    elif key == "interpolation":
        require(v == "LINEAR", "interpolation must be LINEAR")
    elif key == "vertex_function":
        require(callable(v), "vertex_function must accept a frame number")
    elif key in ("material", "parent", "camera", "target"):
        import bpy

        typ = bpy.types.Material if key == "material" else bpy.types.Object
        require(isinstance(v, typ), key + " needs a Blender " + typ.__name__)
        if key == "camera":
            require(v.type == "CAMERA" and v.data.type in ("PERSP", "ORTHO"), "camera needs PERSP or ORTHO")
    elif key == "camera_params":
        require(
            isinstance(v, dict)
            and set(v) == {"location", "rotation", "fov_x", "aspect"}
            and vector(v["location"], 3)
            and vector(v["rotation"], 3)
            and number(v["fov_x"], 0.0001, math.pi - 0.0001)
            and number(v["aspect"], 0.001, 1000),
            "camera_params needs location, rotation, horizontal fov_x in (0,pi) and positive aspect",
        )
    elif key in ("location", "rotation", "stretch", "point", "plane_point", "plane_normal", "uv"):
        require(
            vector(v, 2 if key == "uv" else 3), key + " needs finite coordinates of the correct dimension"
        )
        if key == "uv":
            require(all(0 <= x <= 1 for x in v), "uv must be normalized to [0,1]")
        if key == "stretch":
            require(min(v) > 0, "stretch needs three positive values")
        if key == "plane_normal":
            require(any(v), "plane_normal cannot be zero")
    elif key in ("profile_rz", "path", "radii", "rings"):
        require(isinstance(v, (tuple, list)) and 2 <= len(v) <= 10000, key + " needs 2..10000 entries")
        if key == "profile_rz":
            require(
                all(vector(p, 2) and p[0] >= 0 for p in v)
                and all(tuple(a) != tuple(b) and (a[0] or b[0]) for a, b in zip(v, v[1:])),
                "profile_rz needs distinct adjacent (r,z), r>=0 and no adjacent poles",
            )
        elif key == "path":
            require(
                all(vector(p, 3) for p in v) and len(set(map(tuple, v))) > 1,
                "path needs distinct XYZ positions",
            )
        elif key == "radii":
            require(all(number(r, 1e-8, 1e6) for r in v), "radii must lie in [1e-8,1e6]")
        else:
            require(
                all(isinstance(row, (tuple, list)) and len(row) >= 3 for row in v)
                and sum(map(len, v)) <= 200000,
                "rings need 3+ points per section, 200000 total at most",
            )
            require(
                all(
                    len(row) == len(v[0])
                    and all(vector(p, 3) for p in row)
                    and len(set(map(tuple, row))) == len(row)
                    for row in v
                ),
                "rings need equal lengths and no repeated points",
            )
    else:
        raise ValueError("Unsupported parameter " + key)


def argument(fn, key, value, args):
    """Handle context-sensitive contracts without loosening v1 validators."""
    if key == 'style':
        require(value in STYLES[fn], 'style must be one of ' + ', '.join(STYLES[fn]))
    elif key == 'absorption':
        require(number(value, 0, 1000), 'absorption needs a density in [0,1000]')
    elif fn in ('create_ceramic', 'create_glass') and key == 'detail':
        require(number(value, 0, 1), 'detail needs a number in [0,1]')
    elif key == 'seed':
        require(type(value) is int, 'seed needs an integer')
    elif key == "uv" and args.get("allow_outside") is True:
        require(vector(value, 2), "uv needs two finite coordinates")
    elif key in ("allow_outside", "reverse"):
        require(type(value) is bool, key + " must be a bool")
    elif key in ("width", "height", "nu", "nv"):
        minimum = 2 if key in ("nu", "nv") else 1
        require(type(value) is int and minimum <= value <= 1000000, f"{key} needs an integer in [{minimum},1000000]")
    elif key in ("x", "y", "t"):
        require(number(value), key + " needs a finite number")
    elif key in ("point_function", "rings_function", "path_function"):
        require(callable(value), key + " must be callable")
    elif key == "interpolation" and fn == "keyframe_track":
        require(value in ("LINEAR", "BEZIER", "CONSTANT"), "use LINEAR, BEZIER or CONSTANT")
    elif key == "mode":
        require(value in ("LINEAR", "STEP", "SMOOTHSTEP", "CATMULL_ROM"), "unknown interpolation mode")
    elif key == "property":
        require(value in ("location", "rotation_euler", "scale"), "unsupported transform channel")
    elif key == "radii" and fn == "sweep_track" and callable(value):
        return
    elif key in ("vertices", "faces", "values", "rows", "paths", "keys") or (fn == "sweep_many" and key == "radii"):
        require(isinstance(value, (list, tuple)) and value, key + " needs a nonempty list or tuple")
    else:
        field(key, value)


def checked(fn):
    signature = inspect.signature(fn)

    @wraps(fn)
    def call(*args, **kwargs):
        try:
            values = signature.bind(*args, **kwargs)
            values.apply_defaults()
            a = values.arguments
            for name, v in a.items():
                if v is None and signature.parameters[name].default is None:
                    continue
                argument(fn.__name__, name, v, a)
            if a.get("stops") is not None:
                require(len(a["stops"]) == len(a["colors"]), "stops and colors must have equal lengths")
            if "camera" in a:
                require(
                    (a["camera"] is None) != (a["camera_params"] is None),
                    "pass exactly one of camera or camera_params",
                )
            return fn(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            kind = TypeError if isinstance(exc, TypeError) else ValueError
            reason = " ".join(str(exc).split())[:210]
            if reason.startswith("vc.") and " | " in reason:
                reason = reason.split(" | ", 1)[1]
            raise kind(f"vc.{fn.__name__} | {reason}") from None

    return call
