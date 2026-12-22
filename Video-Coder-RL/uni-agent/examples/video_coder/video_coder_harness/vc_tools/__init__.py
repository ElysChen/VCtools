"""Public v2 Blender API. Import as vc_tools in a scene script."""

from .materials import (
    create_principled,
    create_ceramic,
    create_noise_bump,
    create_wood,
    create_stone,
    create_fabric,
    create_glass,
    create_liquid,
    create_emission,
)
from .geometry import lathe, sweep, loft, mesh, grid_surface, parametric_surface, set_attribute, sweep_many
from .animation import morph_track, keyframe_track, loft_track, sweep_track
from .interpolation import interpolate
from .camera_layout import at_depth, pixel_at_depth, on_plane, world_to_uv

__all__ = (
    "create_principled",
    "create_ceramic",
    "create_noise_bump",
    "create_wood",
    "create_stone",
    "create_fabric",
    "create_glass",
    "create_liquid",
    "create_emission",
    "mesh",
    "grid_surface",
    "parametric_surface",
    "set_attribute",
    "sweep_many",
    "interpolate",
    "keyframe_track",
    "loft_track",
    "sweep_track",
    "pixel_at_depth",
    "lathe",
    "sweep",
    "loft",
    "morph_track",
    "at_depth",
    "on_plane",
    "world_to_uv",
)
