"""Mesh helpers. Ring order defines the vertex order used by morph tracks."""

from ._validation import checked as _checked, field, require, number, vector


def _vec(p):
    from mathutils import Vector
    from math import isfinite

    if len(p) != 3 or not all(isfinite(x) and abs(x) <= 1e6 for x in p):
        raise ValueError("Expected three finite coordinates")
    return Vector(p)


def _sections(rings, caps):
    if len(rings) < 2 or sum(map(len, rings)) > 200000:
        raise ValueError("Use 2+ sections, at most 200000 vertices")
    verts, faces, prev = [], [], []
    for ring in rings:
        ids = list(range(len(verts), len(verts) + len(ring)))
        verts.extend(_vec(p) for p in ring)
        if len(ids) not in (1,) and len(ids) < 3:
            raise ValueError("A section needs 3+ vertices or a pole")
        if prev:
            if len(prev) == len(ids) == 1 or (min(len(prev), len(ids)) > 1 and len(prev) != len(ids)):
                raise ValueError("Invalid adjacent sections")
            for i in range(max(len(prev), len(ids))):
                j = (i + 1) % max(len(prev), len(ids))
                if len(prev) == 1:
                    face = (prev[0], ids[j], ids[i])
                elif len(ids) == 1:
                    face = (prev[i], prev[j], ids[0])
                else:
                    face = (prev[i], prev[j], ids[j], ids[i])
                faces.append(face)
        elif caps and len(ids) > 1:
            faces.append(tuple(reversed(ids)))
        prev = ids
    if caps and len(prev) > 1:
        faces.append(tuple(prev))
    return verts, faces


def _mesh(rings, name, material, parent, location, rotation, smooth, caps):
    verts, faces = _sections(rings, caps)
    return _build(verts, faces, name, material, parent, smooth, location, rotation, True)


def _build(verts, faces, name, material, parent, smooth, location=(0,0,0), rotation=(0,0,0), recalc=False):
    import bpy, bmesh
    me = bpy.data.meshes.new(name)
    try:
        me.from_pydata(verts, [], faces)
        me.update()
        if me.validate() or any(p.area <= 1e-16 for p in me.polygons):
            raise ValueError(name + " has invalid or degenerate faces")
        if recalc:
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.to_mesh(me)
            finally:
                bm.free()
    except Exception:
        bpy.data.meshes.remove(me)
        raise
    for poly in me.polygons:
        poly.use_smooth = smooth and (not recalc or len(poly.vertices) <= 4)
    if material is not None:
        me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = parent
    ob.location = _vec(location)
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = _vec(rotation)
    return ob


@_checked
def lathe(
    profile_rz,
    segments=48,
    name="Lathe",
    material=None,
    parent=None,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    smooth=True,
    caps=True,
):
    from math import cos, sin, tau

    if not 3 <= segments <= 512 or len(profile_rz) * segments > 200000:
        raise ValueError("Check segments (3..512) and profile size")
    rings = []
    for r, z in profile_rz:
        if r < 0:
            raise ValueError("Radius cannot be negative")
        rings.append(
            [(r * cos(tau * i / segments), r * sin(tau * i / segments), z) for i in range(segments)]
            if r
            else [(0, 0, z)]
        )
    return _mesh(rings, name, material, parent, location, rotation, smooth, caps)


@_checked
def sweep(
    path,
    radii,
    segments=16,
    name="Sweep",
    material=None,
    parent=None,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    smooth=True,
    caps=True,
):
    rings, _ = _sweep_rings(path, radii, segments)
    return _mesh(rings, name, material, parent, location, rotation, smooth, caps)


def _sweep_rings(path, radii, segments, *, animated=False, previous=None):
    from math import cos, sin, tau, isfinite

    if len(path) != len(radii) or not 3 <= segments <= 512 or len(path) * segments > 200000:
        raise ValueError("Match path/radii lengths, check segments and mesh size")
    points = []
    sizes = []
    for p, r in zip(path, radii):
        p = _vec(p)
        if points and (points[-1] - p).length < 1e-8:
            if animated:
                raise ValueError(f"coincident path points at index {len(points)}")
            continue
        if not isfinite(r) or r <= 0:
            raise ValueError("Use positive finite radii")
        points.append(p)
        sizes.append(r)
    if len(points) < 2:
        raise ValueError("Need at least two distinct path points")
    dirs = [(q - p).normalized() for p, q in zip(points, points[1:])]
    rings = []
    last = None
    for i, (p, r) in enumerate(zip(points, sizes)):
        t = dirs[max(i - 1, 0)] + dirs[min(i, len(dirs) - 1)]
        if t.length < 1e-4:
            raise ValueError("Split a reversing sweep into two paths")
        t.normalize()
        if last is None:
            if previous is None:
                u = t.orthogonal().normalized()
            else:
                old_t, old_u = previous
                u = old_u - old_u.dot(t) * t
                if u.length < 1e-6:
                    u = old_t.rotation_difference(t) @ old_u
                u.normalize()
            first = (t.copy(), u.copy())
        else:
            u = last.rotation_difference(t) @ u
            u = (u - u.dot(t) * t).normalized()
        last = t
        v = t.cross(u)
        rings.append(
            [p + r * (u * cos(tau * j / segments) + v * sin(tau * j / segments)) for j in range(segments)]
        )
    return rings, first


@_checked
def loft(
    rings,
    name="Loft",
    material=None,
    parent=None,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    smooth=True,
    caps=True,
):
    sections = _loft_sections(rings)
    return _mesh(sections, name, material, parent, location, rotation, smooth, caps)


def _loft_sections(rings, *, animated=False):
    from mathutils.geometry import normal

    if len(rings) < 2 or sum(map(len, rings)) > 200000:
        raise ValueError("Check loft size")
    sections = []
    prev = None
    for index, ring in enumerate(rings):
        row = [_vec(p) for p in ring]
        if len(row) < 3 or len(row) != len(rings[0]) or len(set(map(tuple, row))) != len(row):
            raise ValueError("Match ring lengths, omit repeated vertices")
        n = normal(row)
        if n.length < 0.5 or (prev is not None and prev.dot(n) < -1e-5):
            raise ValueError(f"ring {index} degenerates or reverses winding")
        if animated and sections and any(p == q for p, q in zip(sections[-1], row)):
            raise ValueError(f"ring {index} repeats a corresponding point in the preceding ring")
        sections.append(row)
        prev = n
    return sections


@_checked
def mesh(vertices, faces, name="Mesh", material=None, parent=None, smooth=True):
    require(3 <= len(vertices) <= 200000 and len(faces) <= 400000, "mesh size exceeds limits or too few vertices")
    for i, v in enumerate(vertices):
        require(vector(v, 3), f"vertex {i} needs finite XYZ")
    for i, face in enumerate(faces):
        require(isinstance(face, (list, tuple)) and 3 <= len(face) <= len(vertices)
                and all(type(j) is int and 0 <= j < len(vertices) for j in face)
                and len(set(face)) == len(face), f"face {i} needs distinct, valid vertex indices")
    return _build(vertices, faces, name, material, parent, smooth)


@_checked
def grid_surface(rows, name="Grid", material=None, parent=None, smooth=True, reverse=False):
    require(isinstance(rows[0], (list, tuple)), "row 0 needs a sequence")
    h, w = len(rows), len(rows[0])
    require(min(w, h) >= 2 and w*h <= 200000, "use at least 2x2 and at most 200000 vertices")
    verts, faces = [], []
    for i, row in enumerate(rows):
        require(isinstance(row, (list, tuple)) and len(row) == w, f"row {i} expected {w} points")
        for j, point in enumerate(row):
            require(vector(point, 3), f"row {i} column {j} needs finite XYZ")
            verts.append(point)
            if i and j:
                k = i*w+j
                face = (k-w-1, k-w, k, k-1)
                faces.append(face[::-1] if reverse else face)
    return _build(verts, faces, name, material, parent, smooth)


@_checked
def parametric_surface(point_function, nu, nv, name="Surface", material=None, parent=None, smooth=True, reverse=False):
    require(nu*nv <= 200000, "use at most 200000 samples")
    rows = []
    for i in range(nv):
        row = []
        for j in range(nu):
            try:
                point = point_function(j/(nu-1), i/(nv-1))
                require(vector(point, 3), "expected finite XYZ")
                row.append(tuple(point))
            except Exception as exc:
                raise ValueError(f"row {i} column {j} needs XYZ ({type(exc).__name__})") from None
        rows.append(row)
    return grid_surface(rows, name, material, parent, smooth, reverse)


@_checked
def set_attribute(target, name, values):
    require(target.type == "MESH" and target.data.users == 1, "use a single-user mesh")
    data = target.data
    require(len(values) == len(data.vertices) and all(map(number, values)), "need one finite number per vertex")
    require(not name.startswith(".") and name not in ("position","material_index","id","sharp_face","sharp_edge",
            "crease_vert","crease_edge","bevel_weight_vert","bevel_weight_edge","normal","radius"),
            "reserved attribute name")
    attr = data.attributes.get(name)
    if attr is None:
        attr = data.attributes.new(name, "FLOAT", "POINT")
    else:
        require(not attr.is_required and not attr.is_internal and attr.domain == "POINT" and attr.data_type == "FLOAT",
                "expected an editable POINT/FLOAT attribute")
    attr.data.foreach_set("value", values)
    data.update()
    return target


@_checked
def sweep_many(paths, radii, segments=8, name="Sweeps", material=None, parent=None, smooth=True, caps=True):
    require(len(paths) == len(radii) <= 10000, "match paths/radii counts, at most 10000 paths")
    size = 0
    for i, path in enumerate(paths):
        require(isinstance(path, (tuple, list)), f"path {i} must be a sequence")
        size += len(path)*segments
        require(size <= 200000, f"path {i} exceeds 200000 total vertices")
    verts, faces = [], []
    for i, (path, sizes) in enumerate(zip(paths, radii)):
        try:
            field("path", path)
            field("radii", sizes)
            rings, _ = _sweep_rings(path, sizes, segments)
            v, f = _sections(rings, caps)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"path {i}: {exc}") from None
        offset = len(verts)
        faces.extend(tuple(j + offset for j in face) for face in f)
        verts.extend(v)
    return _build(verts, faces, name, material, parent, smooth, recalc=True)
