"""Shared procedural materials for Blender."""

from ._validation import checked as _checked


def _rgba(color):
    text = color.removeprefix("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ValueError("Use six hex sRGB digits")
    rgb = [int(text[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb) + (1.0,)


def _shader(name, color, roughness, metallic=0.0, coat=0.0, ior=1.5, transmission=0.0):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bs is None:
        raise ValueError("Missing Principled BSDF for " + name)
    for key, value in [
        ("Base Color", _rgba(color)),
        ("Roughness", roughness),
        ("Metallic", metallic),
        ("Coat Weight", coat),
        ("IOR", ior),
        ("Transmission Weight", transmission),
    ]:
        if key not in bs.inputs:
            raise ValueError("Principled BSDF missing " + key)
        bs.inputs[key].default_value = value
    return mat, bs


@_checked
def create_principled(color="CCCCCC", roughness=0.45, metallic=0.0, coat=0.0, name="Surface"):
    return _shader(name, color, roughness, metallic, coat)[0]


@_checked
def create_ceramic(color="F2EFE8", roughness=0.24, metallic=0.0, coat=0.42, name="Ceramic"):
    return _shader(name, color, roughness, metallic, coat)[0]


def _texture(
    kind,
    name,
    colors,
    stops,
    scale,
    detail,
    stretch,
    roughness,
    bump_strength,
    bump_distance,
    sheen=0.0,
    ior=1.5,
    transmission=0.0,
):
    if stops is None:
        stops = [i / (len(colors) - 1) for i in range(len(colors))]
    if (
        len(colors) != len(stops)
        or len(colors) < 2
        or not 0 <= stops[0] < stops[-1] <= 1
        or any(a >= b for a, b in zip(stops, stops[1:]))
    ):
        raise ValueError("stops must increase in [0,1] and match colors")
    if len(stretch) != 3 or min(stretch) <= 0:
        raise ValueError("stretch needs three positive numbers")
    mat, bs = _shader(name, colors[0], roughness, ior=ior, transmission=transmission)
    tree = mat.node_tree
    node, link = tree.nodes.new, tree.links.new
    xyz = node("ShaderNodeTexCoord")
    vec = node("ShaderNodeVectorMath")
    vec.operation = "MULTIPLY"
    link(xyz.outputs["Object"], vec.inputs[0])
    vec.inputs[1].default_value = stretch
    noise = node("ShaderNodeTexNoise")
    link(vec.outputs[0], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    noise.inputs["Roughness"].default_value = 0.72 if kind == "stone" else 0.5
    fac = noise.outputs["Fac"]
    if kind in ("wood", "fabric"):
        wave = node("ShaderNodeTexWave")
        wave.wave_type = "RINGS" if kind == "wood" else "BANDS"
        wave.rings_direction = "Z"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = scale
        wave.inputs["Distortion"].default_value = 6.0 if kind == "wood" else 0.65
        link(vec.outputs[0], wave.inputs["Vector"])
        mix = node("ShaderNodeMath")
        mix.operation = "MULTIPLY"
        link(wave.outputs["Fac"], mix.inputs[0])
        link(fac, mix.inputs[1])
        fac = mix.outputs[0]
    if kind == "fabric":
        bs.inputs["Sheen Weight"].default_value = sheen
    if kind != "liquid":
        ramp = node("ShaderNodeValToRGB")
        elements = ramp.color_ramp.elements
        elements.remove(elements[1])
        for i, (stop, color) in enumerate(zip(stops, colors)):
            e = elements.new(stop) if i else elements[0]
            e.position, e.color = stop, _rgba(color)
        link(fac, ramp.inputs[0])
        link(ramp.outputs["Color"], bs.inputs["Base Color"])
    if bump_strength and bump_distance:
        bump = node("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = bump_distance
        link(fac, bump.inputs["Height"])
        link(bump.outputs["Normal"], bs.inputs["Normal"])
    return mat


@_checked
def create_noise_bump(
    colors,
    stops=None,
    scale=5.0,
    detail=3.0,
    stretch=(1, 1, 1),
    roughness=0.45,
    bump_strength=0.2,
    bump_distance=0.002,
    name="Noise",
):
    return _texture(
        "noise", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance
    )


@_checked
def create_wood(
    colors=("482517", "A2683C"),
    stops=None,
    scale=5.0,
    detail=4.0,
    stretch=(1, 1, 0.15),
    roughness=0.38,
    bump_strength=0.25,
    bump_distance=0.001,
    name="Wood",
):
    return _texture(
        "wood", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance
    )


@_checked
def create_stone(
    colors=("646668", "BEBBB4"),
    stops=None,
    scale=12.0,
    detail=6.0,
    stretch=(1, 1, 1),
    roughness=0.72,
    bump_strength=0.4,
    bump_distance=0.004,
    name="Stone",
):
    return _texture(
        "stone", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance
    )


@_checked
def create_fabric(
    colors=("596177", "949FB8"),
    stops=None,
    scale=70.0,
    detail=3.0,
    stretch=(2, 1, 1),
    roughness=0.8,
    bump_strength=0.23,
    bump_distance=0.0008,
    sheen=0.4,
    name="Fabric",
):
    return _texture(
        "fabric", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance, sheen
    )


@_checked
def create_glass(color="FFFFFF", ior=1.45, transmission=1.0, roughness=0.04, name="Glass"):
    return _shader(name, color, roughness, ior=ior, transmission=transmission)[0]


@_checked
def create_liquid(
    color="E6F7FF",
    ior=1.333,
    transmission=0.94,
    roughness=0.065,
    scale=12.0,
    bump_strength=0.06,
    bump_distance=0.0006,
    name="Liquid",
):
    return _texture(
        "liquid",
        name,
        (color, color),
        None,
        scale,
        2.0,
        (1, 1, 1),
        roughness,
        bump_strength,
        bump_distance,
        ior=ior,
        transmission=transmission,
    )


@_checked
def create_emission(color="FFFFFF", strength=1.0, name="Emission"):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    light = tree.nodes.new("ShaderNodeEmission")
    light.inputs["Color"].default_value = _rgba(color)
    light.inputs["Strength"].default_value = strength
    tree.links.new(light.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat
