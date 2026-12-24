"""Stage-specific API directories and read-only, per-function help."""
import re

from .artifact_versions import document


COMMON = ('create_principled', 'create_ceramic', 'create_wood', 'create_glass',
          'create_liquid', 'lathe', 'sweep', 'loft')

USAGE = {
    'create_principled': """# Silver tone; metallic and roughness range from 0 to 1.
metal = vc.create_principled(color='C0C0C0', metallic=.9, roughness=.32)""",
    'create_ceramic': """# Dark flecks on a cream glaze. Keep seed fixed; detail is 0..1.
glaze = vc.create_ceramic(color='F2EFE8', style='speckled', detail=.7, seed=42)""",
    'create_noise_bump': """# Two-tone relief. Match 2..16 colors to increasing stops in [0,1].
surface = vc.create_noise_bump(('885522','EEDDCC'), stops=(.2,.8), scale=8)""",
    'create_wood': """# Oak controls grain, not tint. Supply dark and light wood colors.
wood = vc.create_wood(colors=('80502C','D9AB72'), style='oak', scale=8, seed=42)""",
    'create_stone': """# Dark veins on pale marble. Larger scale gives smaller features.
marble = vc.create_stone(colors=('514D49','E9E5DF'), style='marble', scale=6)""",
    'create_fabric': """# Woven linen; sheen in [0,1] controls grazing highlights.
cloth = vc.create_fabric(style='linen', sheen=.3, scale=65)""",
    'create_glass': """# Frosted glass; detail is 0..1. Use absorption only on closed meshes.
glass = vc.create_glass(style='frosted', detail=.6, ior=1.45)""",
    'create_liquid': """# Apply to a closed liquid mesh, not the cup. Cloudy adds volume scattering.
drink = vc.create_liquid(style='cloudy', color='7CA849', transmission=.3, absorption=2)""",
    'create_emission': """# Warm glowing surface. Strength is nonnegative; no lamp is created.
glow = vc.create_emission(color='FFD9A3', strength=3)""",
    'lathe': """# Hollow cup: trace (radius, z) from bottom center up outside and down inside.
profile = [(0,0),(.035,0),(.04,.12),(.037,.12),(.032,.005),(0,.005)]
cup = vc.lathe(profile, caps=False, material=vc.create_ceramic())""",
    'sweep': """# Bent tube: one positive radius per distinct XYZ point.
path = [(0,0,0),(.1,0,.2),(.25,0,.25)]
tube = vc.sweep(path, [.025,.02,.015])""",
    'loft': """# Tapered square: equal vertex counts and winding, no repeated closing point.
rings = [[(-size,-size,height),(size,-size,height),(size,size,height),(-size,size,height)]
         for size, height in [(.4,0),(.2,1)]]
body = vc.loft(rings, smooth=False)""",
    'mesh': """# A quad with zero-based vertex indices, wound toward +Z.
panel = vc.mesh([(0,0,0),(1,0,0),(1,1,0),(0,1,0)], [(0,1,2,3)])""",
    'grid_surface': """# Sloping sheet: at least two rows of equal length, two or more points each.
rows = [[(col,row,.1*row) for col in range(3)] for row in range(3)]
sheet = vc.grid_surface(rows)""",
    'parametric_surface': """# Sample a curved patch on [0,1] squared; both sample counts must be >=2.
patch = vc.parametric_surface(lambda horizontal, vertical: (horizontal,vertical,.2*horizontal**2), 16, 12)""",
    'set_attribute': """# Store one scalar per vertex on a single-user mesh.
panel = vc.mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)])
vc.set_attribute(panel, 'weight', [0.,.5,1.])""",
    'sweep_many': """# Two stems in one mesh. Match each radii list to its path.
paths = [[(0,0,0),(0,0,1)], [(.1,0,0),(.2,0,.8)]]
stems = vc.sweep_many(paths, [[.02,.01],[.015,.005]])""",
    'interpolate': """# Increasing keys, matching value dimensions. Halfway gives radius .03.
radius = vc.interpolate([(0,.02),(1,.04)], .5, mode='LINEAR')""",
    'at_depth': """# Center of the frame at forward depth 2, not distance along the ray.
point = vc.at_depth((.5,.5), 2, camera_params=params)""",
    'pixel_at_depth': """# Use reference width and height, not preview dimensions. Origin is top left.
point = vc.pixel_at_depth(320, 240, 2, 640, 480, camera_params=params)""",
    'on_plane': """# Intersect the center ray with the floor. Avoid rays parallel to the plane.
contact = vc.on_plane((.5,.5), (0,0,0), (0,0,1), camera_params=params)""",
    'world_to_uv': """# Project a world point to top-left UV; offscreen values can exceed [0,1].
uv = vc.world_to_uv((0,0,0), camera_params=params)""",
}

CAMERA_SETUP = """# Example camera looks down -Z. Replace camera_params=params with camera=cam for a scene camera.
params = dict(location=(0,0,2), rotation=(0,0,0), fov_x=1.0, aspect=4/3)
"""


TRACKS = {
    'keyframe_track': """# Move a panel along local X. Use increasing integer frames and XYZ values.
panel = vc.mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)])
vc.keyframe_track(panel, 'location', [(start,(0,0,0)), (end,(1,0,0))])""",
    'morph_track': """# Lift one corner. Return absolute local coordinates in original vertex order.
panel = vc.mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)])
def vertices(frame):
    progress = (frame-start)/(end-start)
    return [(0,0,0),(1,0,0),(0,1,.4*progress)]
vc.morph_track(panel, vertices, step=2)""",
    'loft_track': """# Widen the top ring. Keep ring counts, vertex order and winding fixed.
def rings(frame):
    size = .2 + .2*(frame-start)/(end-start)
    return [[(-r,-r,z),(r,-r,z),(r,r,z),(-r,r,z)] for r,z in [(.4,0),(size,1)]]
body = vc.loft_track(rings, step=2)""",
    'sweep_track': """# Bend a stem. Keep path length fixed and match one radius to each point.
def path(frame):
    progress = (frame-start)/(end-start)
    return [(0,0,0),(.1*progress,0,.5),(.4*progress,0,1)]
stem = vc.sweep_track(path, [.04,.03,.015], step=2)""",
}

TRACK_SETUP = """import bpy
scene = bpy.context.scene
start, end = scene.frame_start, scene.frame_end
"""


def guide(names=None, *, reconstruction=True):
    examples = USAGE if reconstruction else {**TRACKS, **USAGE}
    text = document('vc_tools.md')
    signatures = dict(re.findall(r'^vc\.(\w+)(\(.*\))$', text, re.M))
    descriptions = {name: description for description, name in
                    re.findall(r'^\| ([^|]+) \| vc\.(\w+) \|', text, re.M)}
    if names is None:
        lines = ['import vc_tools as vc. Materials return Material, not mesh. Use six-digit hex colors.',
                 'Each vc.NAME below is a Python function, not a Bash command.',
                 'For names without signatures, query vc_help NAME in Bash, then call vc.NAME(...) in main.py.']
        for name in examples:
            signature = signatures[name] if name in COMMON or name in TRACKS else ''
            lines.append(f'vc.{name}{signature}: {descriptions[name]}')
        return '\n'.join(lines)
    if not 1 <= len(names) <= 6 or any(name not in examples for name in names):
        raise ValueError('vc_help expects 1-6 listed function names, e.g. vc_help lathe create_wood')
    sections = []
    for name in dict.fromkeys(names):
        setup = CAMERA_SETUP if 'camera_params=' in signatures[name] else ''
        if name in TRACKS:
            setup = TRACK_SETUP
        sections.append(f'vc.{name}{signatures[name]}\n{descriptions[name]}\n'
                        f'```python\nimport vc_tools as vc\n{setup}{examples[name]}\n```')
    return '\n\n'.join(sections)
