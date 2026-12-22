"""Image coordinates are normalized from the upper-left corner."""

from ._validation import checked as _checked
from .geometry import _vec


def _camera(camera, camera_params):
    import bpy, math
    from mathutils import Euler

    if (camera is None) == (camera_params is None):
        raise ValueError("Pass exactly one camera or camera_params")
    if camera is None:
        p = camera_params
        transform = Euler(_vec(p["rotation"]), "XYZ").to_matrix().to_4x4()
        transform.translation = _vec(p["location"])
        w = math.tan(p["fov_x"] / 2)
        if not 0 < p["fov_x"] < math.pi or p["aspect"] <= 0:
            raise ValueError("Invalid horizontal FOV or aspect")
        return transform, False, -w, w, -w / p["aspect"], w / p["aspect"]
    if camera.type != "CAMERA" or camera.data.type not in ("PERSP", "ORTHO"):
        raise ValueError("Expected a perspective or orthographic Camera object")
    bpy.context.view_layer.update()
    ortho = camera.data.type == "ORTHO"
    corners = camera.data.view_frame(scene=bpy.context.scene)
    normalized = [v if ortho else v / (-v.z) for v in corners]
    xs = [v.x for v in normalized]
    ys = [v.y for v in normalized]
    return camera.matrix_world.normalized(), ortho, min(xs), max(xs), min(ys), max(ys)


def _ray(uv, camera, camera_params):
    from mathutils import Vector

    matrix, ortho, left, right, bottom, top = _camera(camera, camera_params)
    x = left + uv[0] * (right - left)
    y = top + uv[1] * (bottom - top)
    origin = matrix @ Vector((x, y, 0)) if ortho else matrix.translation
    direction = matrix.to_3x3() @ Vector((0, 0, -1) if ortho else (x, y, -1))
    return origin, direction


@_checked
def at_depth(uv, depth, camera=None, camera_params=None, allow_outside=False):
    if depth <= 0:
        raise ValueError("depth must be positive")
    origin, direction = _ray(uv, camera, camera_params)
    return _vec(origin + direction * depth)


@_checked
def pixel_at_depth(x, y, depth, width, height, camera=None, camera_params=None, allow_outside=False):
    return at_depth((x / width, y / height), depth, camera, camera_params, allow_outside)


@_checked
def on_plane(uv, plane_point, plane_normal, camera=None, camera_params=None):
    origin, direction = _ray(uv, camera, camera_params)
    normal = _vec(plane_normal).normalized()
    den = normal.dot(direction)
    if abs(den) < 1e-7 * direction.length:
        raise ValueError("Zero normal or ray parallel to plane")
    depth = normal.dot(_vec(plane_point) - origin) / den
    if depth <= 0:
        raise ValueError("Intersection is behind camera")
    return origin + direction * depth


@_checked
def world_to_uv(point, camera=None, camera_params=None):
    from mathutils import Vector

    matrix, ortho, left, right, bottom, top = _camera(camera, camera_params)
    p = matrix.inverted() @ _vec(point)
    if p.z >= 0:
        raise ValueError("Point behind camera")
    if not ortho:
        p = p / (-p.z)
    return Vector(((p.x - left) / (right - left), (top - p.y) / (top - bottom)))
