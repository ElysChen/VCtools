"""Piecewise linear interpolation of absolute local poses via relative keys."""

from ._validation import checked as _checked, field, require, vector
from .geometry import _mesh, _loft_sections, _sweep_rings


def _interval(scene, frame_start, frame_end):
    start = scene.frame_start if frame_start is None else frame_start
    end = scene.frame_end if frame_end is None else frame_end
    require(scene.frame_start <= start < end <= scene.frame_end, "use an increasing scene interval")
    return start, end


def _samples(start, end, step, size):
    frames = list(range(start, end, step)) + [end]
    require(size and len(frames) <= 512 and size * len(frames) <= 2000000,
            "reduce mesh size or increase step (512 frames, 2M sampled vertices max)")
    return frames


class _SectionError(ValueError):
    """Preserve frame and section diagnostics across the vertex callback."""


@_checked
def morph_track(target, vertex_function, frame_start=None, frame_end=None, step=2, interpolation="LINEAR"):
    import bpy, math

    if target.type != "MESH" or target.data.users != 1:
        raise ValueError("Use a single-user mesh object")
    scene = bpy.context.scene
    start, end = _interval(scene, frame_start, frame_end)
    size = len(target.data.vertices)
    frames = _samples(start, end, step, size)
    keys = target.data.shape_keys
    if keys and (not keys.use_relative or len(keys.key_blocks) > 1 or keys.animation_data):
        raise ValueError(target.name + " already has shape animation. Use a fresh mesh or Basis only")
    if not keys:
        target.shape_key_add(name="Basis", from_mix=False)
    for i, f in enumerate(frames):
        flat = []
        try:
            for p in vertex_function(f):
                if (
                    len(flat) >= 3 * size
                    or len(p) != 3
                    or not all(type(x) in (float, int) and abs(x) <= 1e6 and math.isfinite(x) for x in p)
                ):
                    raise ValueError("Check vertex count and finite xyz values")
                flat.extend(p)
            if len(flat) != 3 * size:
                raise ValueError("Got " + str(len(flat) // 3))
        except _SectionError:
            raise
        except Exception as exc:
            raise ValueError(
                f"vertex_function frame {f} expected {size} local vertices ({type(exc).__name__})"
            ) from None
        key = target.shape_key_add(name="VC pose " + str(f), from_mix=False)
        key.data.foreach_set("co", flat)
        for j in range(max(0, i - 1), min(len(frames), i + 2)):
            key.value = float(i == j)
            key.keyframe_insert(data_path="value", frame=frames[j])
    action = target.data.shape_keys.animation_data.action
    for curve in action.fcurves:
        for point in curve.keyframe_points:
            point.interpolation = interpolation
    scene.frame_set(scene.frame_current)
    return target


@_checked
def keyframe_track(target, property, keys, interpolation="LINEAR"):
    """Key a single, previously unused local transform channel."""
    import bpy

    scene = bpy.context.scene
    require(2 <= len(keys) <= 10000, "keys needs 2..10000 (frame, XYZ) entries")
    if property == "rotation_euler":
        require(target.rotation_mode == "XYZ", "use XYZ Euler rotation mode")
    prev = scene.frame_start - 1
    for i, item in enumerate(keys):
        require(isinstance(item, (list, tuple)) and len(item) == 2, f"key {i} needs (frame, XYZ)")
        f, v = item
        require(type(f) is int and prev < f <= scene.frame_end and vector(v, 3),
                f"key {i} needs an increasing scene frame and finite XYZ")
        prev = f
    anim = target.animation_data
    if anim:
        require(not any(c.data_path == property for c in anim.drivers), f"{property} has a driver")
        if anim.action:
            require(anim.action.users == 1 and len(anim.action.slots) <= 1, "use a single-user, single-slot action")
            require(not any(c.data_path == property for c in anim.action.fcurves), f"{property} already animated")
        require(not anim.nla_tracks, "use an object without NLA tracks")
    frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        for f, value in keys:
            setattr(target, property, value)
            require(target.keyframe_insert(data_path=property, frame=f), f"cannot insert frame {f}")
        for curve in target.animation_data.action.fcurves:
            if curve.data_path == property:
                for point in curve.keyframe_points:
                    point.interpolation = interpolation
                curve.update()
    except RuntimeError as exc:
        raise ValueError(f"cannot key {property}: {exc}") from None
    finally:
        scene.frame_set(frame, subframe=subframe)
    return target


def _section_track(sample, name, material, parent, smooth, caps, frame_start, frame_end, step):
    """Sample only once per requested frame. Only the first pose creates a mesh."""
    import bpy

    start, end = _interval(bpy.context.scene, frame_start, frame_end)
    shape = None

    def sections(frame):
        try:
            rows = sample(frame)
            if shape is not None and (len(rows), len(rows[0])) != shape:
                raise ValueError(f"expected {shape[0]} sections of {shape[1]} points")
            return rows
        except Exception as exc:
            raise _SectionError(f"frame {frame}: {str(exc)[:130] or type(exc).__name__}") from None

    initial = sections(start)
    shape = (len(initial), len(initial[0]))
    _samples(start, end, step, shape[0]*shape[1])
    target = _mesh(initial, name, material, parent, (0,0,0), (0,0,0), smooth, caps)

    def vertices(frame):
        rows = initial if frame == start else sections(frame)
        return (v for row in rows for v in row)

    try:
        return morph_track(target, vertices, start, end, step)
    except Exception:
        data = target.data
        bpy.data.objects.remove(target, do_unlink=True)
        if not data.users:
            bpy.data.meshes.remove(data)
        raise


@_checked
def loft_track(rings_function, name="LoftTrack", material=None, parent=None, smooth=True,
               caps=True, frame_start=None, frame_end=None, step=2):
    def sample(f):
        rings = rings_function(f)
        field("rings", rings)
        return _loft_sections(rings, animated=True)

    return _section_track(sample, name, material, parent, smooth, caps, frame_start, frame_end, step)


@_checked
def sweep_track(path_function, radii, segments=16, name="SweepTrack", material=None, parent=None,
                smooth=True, caps=True, frame_start=None, frame_end=None, step=2):
    previous = None

    def sample(f):
        nonlocal previous
        path = path_function(f)
        sizes = radii(f) if callable(radii) else radii
        field("path", path)
        field("radii", sizes)
        rows, previous = _sweep_rings(path, sizes, segments, animated=True, previous=previous)
        return rows

    return _section_track(sample, name, material, parent, smooth, caps, frame_start, frame_end, step)
