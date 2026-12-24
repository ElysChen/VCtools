Import `import vc_tools as vc` inside main.py. Call these Python functions directly.
Prefer a matching library operation before implementing a similar helper. No installation,
source copying, shell command or JSON reference is needed. Bind the return value to a variable.

### Selection guide

| Use case | Function | Result |
|---|---|---|
| Plain, metallic or clear-coated surface | vc.create_principled | Material |
| Ceramic cups, bowls and plates: glazed, speckled or rustic | vc.create_ceramic | Material |
| Noise color ramp and bump | vc.create_noise_bump | Material |
| Wood grain: classic, oak, walnut | vc.create_wood | Material |
| Stone: classic, granite, marble, cracked | vc.create_stone | Material |
| Cloth: classic, linen, plaid | vc.create_fabric | Material |
| Glass: clear, frosted, scratched | vc.create_glass | Material |
| Liquid: clear, rippled, cloudy (no simulation) | vc.create_liquid | Material |
| Luminous surface | vc.create_emission | Material |
| Revolve a radial profile around local Z | vc.lathe | mesh Object |
| Sweep a tube with per-point radii | vc.sweep | mesh Object |
| Connect corresponding cross-sections | vc.loft | mesh Object |
| Animate fixed topology with relative shape keys | vc.morph_track | same target Object |
| Mesh with explicit vertices and indexed faces | vc.mesh | mesh Object |
| Open sheet from equal rows of points | vc.grid_surface | mesh Object |
| Open surface from a function of u,v | vc.parametric_surface | mesh Object |
| Scalar field per mesh vertex | vc.set_attribute | same target Object |
| Many static paths sharing a material and transform | vc.sweep_many | one mesh Object |
| Evaluate a curve at a time or spatial coordinate | vc.interpolate | float or tuple |
| Animate an object's local transform | vc.keyframe_track | same target Object |
| Animate corresponding cross-sections | vc.loft_track | animated mesh Object |
| Animate a centerline with radii | vc.sweep_track | animated mesh Object |
| Anchor in reference pixels at forward depth | vc.pixel_at_depth | world XYZ Vector |
| Image anchor at a forward depth (optional offscreen UV) | vc.at_depth | world XYZ Vector |
| Image anchor on a plane | vc.on_plane | world XYZ Vector |
| Project a world point into the frame | vc.world_to_uv | UV Vector |

### Signatures and constraints

Use the vc. prefix. All numbers must be finite. Integer arguments reject bool.
Vectors accept lists, tuples and mathutils.Vector of the stated dimension.
Coordinates have absolute value at most 1e6 in scene units. Names use 1–63 UTF-8
bytes of letters, numbers, underscore, space or .,'()+- and no paths.
Invalid arguments raise TypeError or ValueError. Fix the indicated line and preview again.

```text
vc.create_principled(color='CCCCCC', roughness=.45, metallic=0., coat=0., name='Surface')
vc.create_ceramic(color='F2EFE8', roughness=.24, metallic=0., coat=.42, name='Ceramic', style='glazed', detail=.5, seed=0)
vc.create_noise_bump(colors, stops=None, scale=5., detail=3., stretch=(1,1,1), roughness=.45, bump_strength=.2, bump_distance=.002, name='Noise')
vc.create_wood(colors=('482517','A2683C'), stops=None, scale=5., detail=4., stretch=(1,1,.15), roughness=.38, bump_strength=.25, bump_distance=.001, name='Wood', style='classic', seed=0)
vc.create_stone(colors=('646668','BEBBB4'), stops=None, scale=12., detail=6., stretch=(1,1,1), roughness=.72, bump_strength=.4, bump_distance=.004, name='Stone', style='classic', seed=0)
vc.create_fabric(colors=('596177','949FB8'), stops=None, scale=70., detail=3., stretch=(2,1,1), roughness=.8, bump_strength=.23, bump_distance=.0008, sheen=.4, name='Fabric', style='classic', seed=0)
vc.create_glass(color='FFFFFF', ior=1.45, transmission=1., roughness=.04, name='Glass', style='clear', detail=.5, seed=0, absorption=0.)
vc.create_liquid(color='E6F7FF', ior=1.333, transmission=.94, roughness=.065, scale=12., bump_strength=.06, bump_distance=.0006, name='Liquid', style='clear', seed=0, absorption=0.)
vc.create_emission(color='FFFFFF', strength=1., name='Emission')

vc.lathe(profile_rz, segments=48, name='Lathe', material=None, parent=None, location=(0,0,0), rotation=(0,0,0), smooth=True, caps=True)
vc.sweep(path, radii, segments=16, name='Sweep', material=None, parent=None, location=(0,0,0), rotation=(0,0,0), smooth=True, caps=True)
vc.loft(rings, name='Loft', material=None, parent=None, location=(0,0,0), rotation=(0,0,0), smooth=True, caps=True)
vc.morph_track(target, vertex_function, frame_start=None, frame_end=None, step=2, interpolation='LINEAR')
vc.mesh(vertices, faces, name='Mesh', material=None, parent=None, smooth=True)
vc.grid_surface(rows, name='Grid', material=None, parent=None, smooth=True, reverse=False)
vc.parametric_surface(point_function, nu, nv, name='Surface', material=None, parent=None, smooth=True, reverse=False)
vc.set_attribute(target, name, values)
vc.sweep_many(paths, radii, segments=8, name='Sweeps', material=None, parent=None, smooth=True, caps=True)

vc.interpolate(keys, t, mode='LINEAR')
vc.keyframe_track(target, property, keys, interpolation='LINEAR')
vc.loft_track(rings_function, name='LoftTrack', material=None, parent=None, smooth=True, caps=True, frame_start=None, frame_end=None, step=2)
vc.sweep_track(path_function, radii, segments=16, name='SweepTrack', material=None, parent=None, smooth=True, caps=True, frame_start=None, frame_end=None, step=2)

vc.at_depth(uv, depth, camera=None, camera_params=None, allow_outside=False)
vc.pixel_at_depth(x, y, depth, width, height, camera=None, camera_params=None, allow_outside=False)
vc.on_plane(uv, plane_point, plane_normal, camera=None, camera_params=None)
vc.world_to_uv(point, camera=None, camera_params=None)
```

Materials create a new Blender Material, not a mesh. Pass it to a shape or append to
obj.data.materials. color is six sRGB hex digits, optional #. colors is a list or tuple
of 2–16 such strings. stops defaults to even spacing or must match colors in length and
strictly increase within [0,1]. stretch multiplies object texture coordinates by three
positive values. roughness, metallic, coat, transmission, sheen and bump_strength are
in [0,1]. ior is in [1,4], scale in [1e-6,100000], noise detail in [0,15], bump_distance
in [0,1000] scene units, emission strength in [0,1000000].

Choose style from the selection guide. Integer seed fixes placement. Ceramic and glass detail
is strength in [0,1] (0 = plain), not noise detail. Ceramic: speckled = flecks, rustic = coarse clay.
Wood styles control grain, not color. Set colors explicitly. Glass/liquid absorption is density
per scene unit [0,1000], default off; use tinted color and closed volumes. Cloudy adds scattering.
Examples: `vc.create_wood(style='oak', seed=2)`, `vc.create_glass(style='frosted', detail=.6)`.
Example for a speckled cup (no handle):
```python
glaze = vc.create_ceramic(color='F2EFE8', style='speckled', detail=.7, seed=42)
cup = vc.lathe([(0,0),(.035,0),(.04,.12),(.037,.12),(.032,.005),(0,.005)], material=glaze, caps=False)
```

Geometry functions create and link one mesh to the scene. material is a Material or None.
parent is an Object or None. location is parent-local XYZ, rotation is XYZ Euler radians.
smooth and caps are bool. segments is an integer in [3,512]. At most 200000 vertices
per operation, including profile or path length times segments. Avoid degenerate faces.
Use list or tuple sequences of 2–10000 entries for profile_rz, path, radii and rings.
- lathe takes ordered (radius,z) pairs with radius >= 0. No repeated neighbors or adjacent poles.
- sweep takes XYZ positions and matching radii in [1e-8,1e6]. Use at least two distinct
  positions. Near-duplicate neighbors are skipped. Split reversing paths.
- loft takes equally sized, consistently wound rings of 3+ unique XYZ points; omit closure duplicates.

mesh uses local XYZ vertices and zero-based faces with 3+ distinct valid indices.
Use lists/tuples. Limit 200000 vertices, 400000 faces. Open grids use 2x2 or more
points, equal row lengths, row-major order. reverse flips winding. parametric_surface
calls point_function(u,v) -> XYZ, u varying fastest, nu,nv integer sample counts
>=2, including both endpoints of [0,1]. set_attribute writes one finite float per
vertex on a single-user mesh (editable POINT/FLOAT, avoid reserved names).
sweep_many takes 1..10000 paths with matching nested radii[i][j], same constraints
as sweep per path and 200000 vertices total. Group by material.

interpolate takes 2..10000 strictly increasing (time, value) pairs. Values are
all scalars or equal-length vectors. Out-of-range t returns the nearest endpoint.
LINEAR, STEP (hold), SMOOTHSTEP (ease) or CATMULL_ROM (smooth, can overshoot).

<!-- animation-only -->
keyframe_track accepts 2..10000 increasing (integer frame, XYZ) pairs in scene
range. property is location, rotation_euler (XYZ radians) or scale. Use a fresh
channel without drivers, NLA, multi-slot or shared actions. LINEAR, BEZIER or CONSTANT.

morph_track requires a single-user mesh with no shape animation, at most Basis.
Supply a callable vertex_function(frame) returning one absolute local XYZ per original
vertex in original order, derived from rest coordinates. Integer frame_start and frame_end
default to scene bounds; stay inside them, start < end, in [1,10000]. Positive integer
step in [1,10000], LINEAR only. Includes the last frame. At most 512 sampled frames
and 2000000 sampled vertices total. Modifies and returns target.

loft_track takes rings_function(frame) -> loft rings. sweep_track takes
path_function(frame) -> path plus radii as a list/tuple or a function of frame.
Keep counts, order, winding and correspondence fixed. Avoid coincident neighbors
and reversals. Return coordinates only, create no objects inside callbacks.
Both use morph_track frame limits and linear shape keys.
<!-- /animation-only -->

Use exactly one of camera (PERSP/ORTHO Object) or camera_params (perspective dict
with location XYZ, rotation XYZ Euler radians, fov_x in [0.0001, pi-0.0001] radians,
aspect in [0.001,1000]). Input uv is normalized [0,1] from top left, x right y down.
depth in [1e-6,1e6] is forward camera depth, not ray distance. Plane point and nonzero
normal are world XYZ. Avoid parallel rays and points behind the camera. world_to_uv
can return values outside [0,1]. Convert world positions to parent space if necessary.

For at_depth and pixel_at_depth, allow_outside=True extrapolates outside the frame.
Width, height and coordinate magnitudes are limited to 1e6.
pixel_at_depth uses x/width, y/height with positive integer reference dimensions,
not preview dimensions. Add 0.5 to integer pixel indices for pixel centers.

### Examples

After initialization, assuming cam is the active camera looking at the ground plane:

```python
import vc_tools as vc
wood = vc.create_wood(roughness=0.38)
profile = [(0,0),(.4,.02),(.6,.35),(.55,.36),(.35,.08),(0,.06)]
for i in range(3):
    bowl = vc.lathe(profile, name=f"Bowl_{i}", material=wood, location=(1.5*i,0,0))
base = vc.on_plane((.5,.6), (0,0,0), (0,0,1), camera=cam)
```

<!-- animation-only -->
For an 80-frame shot, vary a path without writing vertex animation:

```python
keys = [(1, 0.0), (24, 0.3), (56, -0.2), (80, 0.0)]
def path(frame):
    bend = vc.interpolate(keys, frame, mode='SMOOTHSTEP')
    return [(0, 0, 0), (0.3*bend, 0, 1), (bend, 0, 2)]

stem = vc.sweep_track(path, [0.08, 0.055, 0.02], step=2)
```
<!-- /animation-only -->
