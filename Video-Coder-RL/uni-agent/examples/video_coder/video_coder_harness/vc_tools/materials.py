"""Shared procedural materials for Blender."""

from random import Random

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
def create_ceramic(color="F2EFE8", roughness=0.24, metallic=0.0, coat=0.42, name="Ceramic",
                   style="glazed", detail=0.5, seed=0):
    mat, shader = _shader(name, color, roughness, metallic, coat)
    if detail == 0:
        return mat
    node, link = mat.node_tree.nodes.new, mat.node_tree.links.new
    coords = node('ShaderNodeTexCoord')
    position = _offset(mat.node_tree, coords.outputs['Generated'], seed)

    rustic = style == 'rustic'
    noise = node('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 28 if rustic else 85
    noise.inputs['Detail'].default_value = 3
    link(position, noise.inputs['Vector'])
    glaze = _noise(mat.node_tree, position, 32, 3)
    _vary(mat.node_tree, glaze.outputs['Fac'], shader.inputs['Coat Roughness'], 0.1, detail * 0.09)
    bump = node('ShaderNodeBump')
    bump.inputs['Strength'].default_value = detail * (0.65 if rustic else 0.12)
    bump.inputs['Distance'].default_value = 0.0004 if rustic else 0.00008
    link(noise.outputs['Fac'], bump.inputs['Height'])
    link(bump.outputs['Normal'], shader.inputs['Normal'])

    variation = node('ShaderNodeMapRange')
    variation.inputs['To Min'].default_value = max(0, roughness - 0.08 * detail)
    variation.inputs['To Max'].default_value = min(1, roughness + (0.6 if rustic else 0.08) * detail)
    link(noise.outputs['Fac'], variation.inputs['Value'])
    link(variation.outputs['Result'], shader.inputs['Roughness'])

    tint = node('ShaderNodeValToRGB')
    dark, light = tint.color_ramp.elements
    contrast = 0.42 if rustic else 0.08
    if style == 'speckled':
        spots = node('ShaderNodeTexVoronoi')
        spots.inputs['Scale'].default_value = 24
        link(position, spots.inputs['Vector'])
        dark.position, light.position = 0.12, 0.19
        contrast = 0.95
        link(spots.outputs['Distance'], tint.inputs['Fac'])
    else:
        link(noise.outputs['Fac'], tint.inputs['Fac'])
    light.color = _rgba(color)
    dark.color = tuple(channel * (1 - contrast * detail) for channel in light.color[:3]) + (1.0,)
    link(tint.outputs['Color'], shader.inputs['Base Color'])
    return mat


def _offset(tree, vector, seed):
    shift = tree.nodes.new('ShaderNodeVectorMath')
    shift.operation = 'ADD'
    rng = Random(seed)
    shift.inputs[1].default_value = tuple(rng.uniform(-10, 10) for _ in range(3))
    tree.links.new(vector, shift.inputs[0])
    return shift.outputs[0]


def _noise(tree, vector, scale, detail):
    noise = tree.nodes.new('ShaderNodeTexNoise')
    tree.links.new(vector, noise.inputs['Vector'])
    noise.inputs['Scale'].default_value = scale
    noise.inputs['Detail'].default_value = detail
    return noise


def _vary(tree, signal, socket, center, spread):
    mapping = tree.nodes.new('ShaderNodeMapRange')
    mapping.inputs['To Min'].default_value = max(0, center - spread)
    mapping.inputs['To Max'].default_value = min(1, center + spread)
    tree.links.new(signal, mapping.inputs['Value'])
    tree.links.new(mapping.outputs['Result'], socket)


def _pattern(tree, vector, noise, style, scale, detail):
    node, link = tree.nodes.new, tree.links.new

    def wave(axis, frequency, distortion):
        texture = node('ShaderNodeTexWave')
        texture.wave_type = 'RINGS' if axis == 'rings' else 'BANDS'
        if axis == 'rings':
            texture.rings_direction = 'Z'
        else:
            texture.bands_direction = axis
        texture.inputs['Scale'].default_value = frequency
        texture.inputs['Distortion'].default_value = distortion
        link(vector, texture.inputs['Vector'])
        return texture.outputs['Fac']

    def blend(first, second, amount):
        mix = node('ShaderNodeMixRGB')
        mix.inputs[0].default_value = amount
        link(first, mix.inputs[1])
        link(second, mix.inputs[2])
        return mix.outputs[0]

    def cells(position, frequency, feature):
        texture = node('ShaderNodeTexVoronoi')
        texture.feature = feature
        texture.inputs['Scale'].default_value = frequency
        link(position, texture.inputs['Vector'])
        return texture.outputs['Distance']

    base = noise.outputs['Fac']
    fine = _noise(tree, vector, scale * 6, detail).outputs['Fac']
    if style in ('oak', 'walnut'):
        rings = wave('rings', scale, 4 if style == 'oak' else 8)
        grain = blend(rings, fine, 0.36)
        knots = cells(vector, scale * 0.55, 'F1')
        mask = node('ShaderNodeMapRange')
        mask.inputs['From Max'].default_value = 0.19
        mask.inputs['To Min'].default_value = 0.2
        link(knots, mask.inputs['Value'])
        multiply = node('ShaderNodeMath')
        multiply.operation = 'MULTIPLY'
        link(blend(grain, base, 0.3), multiply.inputs[0])
        link(mask.outputs['Result'], multiply.inputs[1])
        return multiply.outputs[0]
    if style in ('linen', 'plaid'):
        weave = blend(wave('X', scale, 1.2), wave('Y', scale, 1.8), 0.5)
        fibers = blend(weave, fine, 0.25)
        if style == 'plaid':
            checks = blend(wave('X', scale / 14, 0), wave('Y', scale / 14, 0), 0.5)
            return blend(fibers, checks, 0.68)
        return fibers
    if style == 'rippled':
        return blend(wave('rings', scale, 2), fine, 0.32)
    if style == 'granite':
        return blend(cells(vector, scale * 4, 'F1'), fine, 0.35)
    warp = node('ShaderNodeVectorMath')
    warp.operation = 'ADD'
    link(vector, warp.inputs[0])
    link(noise.outputs['Color'], warp.inputs[1])
    veins = cells(warp.outputs[0], scale * 0.35, 'DISTANCE_TO_EDGE')
    width = node('ShaderNodeMapRange')
    width.inputs['From Max'].default_value = 0.10 if style == 'marble' else 0.025
    link(veins, width.inputs['Value'])
    return blend(width.outputs['Result'], fine, 0.17)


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
    style='classic',
    seed=0,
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
    vector = vec.outputs[0]
    if seed or style != 'classic':
        vector = _offset(tree, vector, seed)
    noise = _noise(tree, vector, scale, detail)
    noise.inputs["Roughness"].default_value = 0.72 if kind == "stone" else 0.5
    fac = noise.outputs["Fac"]
    if style != 'classic':
        fac = _pattern(tree, vector, noise, style, scale, detail)
        _vary(tree, noise.outputs['Fac'], bs.inputs['Roughness'], roughness, 0.12)
    elif kind in ("wood", "fabric"):
        wave = node("ShaderNodeTexWave")
        wave.wave_type = "RINGS" if kind == "wood" else "BANDS"
        wave.rings_direction = "Z"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = scale
        wave.inputs["Distortion"].default_value = 6.0 if kind == "wood" else 0.65
        link(vector, wave.inputs["Vector"])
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
    style='classic',
    seed=0,
):
    return _texture(
        "wood", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance,
        style=style, seed=seed,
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
    style='classic',
    seed=0,
):
    return _texture(
        "stone", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance,
        style=style, seed=seed,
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
    style='classic',
    seed=0,
):
    return _texture(
        "fabric", name, colors, stops, scale, detail, stretch, roughness, bump_strength, bump_distance, sheen,
        style=style, seed=seed,
    )


def _volume(mat, color, absorption, cloudy=False):
    if not absorption and not cloudy:
        return
    tree = mat.node_tree
    volume = None
    if absorption:
        absorb = tree.nodes.new('ShaderNodeVolumeAbsorption')
        absorb.inputs['Color'].default_value = _rgba(color)
        absorb.inputs['Density'].default_value = absorption
        volume = absorb.outputs[0]
    if cloudy:
        scatter = tree.nodes.new('ShaderNodeVolumeScatter')
        scatter.inputs['Color'].default_value = _rgba(color)
        scatter.inputs['Density'].default_value = 12
        scatter.inputs['Anisotropy'].default_value = 0.15
        if volume is not None:
            combine = tree.nodes.new('ShaderNodeAddShader')
            tree.links.new(volume, combine.inputs[0])
            tree.links.new(scatter.outputs[0], combine.inputs[1])
            volume = combine.outputs[0]
        else:
            volume = scatter.outputs[0]
    output = next(node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL')
    tree.links.new(volume, output.inputs['Volume'])


@_checked
def create_glass(color="FFFFFF", ior=1.45, transmission=1.0, roughness=0.04, name="Glass",
                 style='clear', detail=0.5, seed=0, absorption=0.0):
    mat, shader = _shader(name, color, roughness, ior=ior, transmission=transmission)
    if style != 'clear' and detail:
        tree = mat.node_tree
        position = _offset(tree, tree.nodes.new('ShaderNodeTexCoord').outputs['Generated'], seed)
        if style == 'scratched':
            stretch = tree.nodes.new('ShaderNodeVectorMath')
            stretch.operation = 'MULTIPLY'
            stretch.inputs[1].default_value = (1, 1, 0.04)
            tree.links.new(position, stretch.inputs[0])
            signal = _noise(tree, stretch.outputs[0], 90, 2).outputs['Fac']
            scratch = tree.nodes.new('ShaderNodeMapRange')
            scratch.inputs['From Min'].default_value = 0.64
            scratch.inputs['From Max'].default_value = 0.74
            scratch.inputs['To Min'].default_value = roughness
            scratch.inputs['To Max'].default_value = min(1, roughness + detail)
            tree.links.new(signal, scratch.inputs['Value'])
            tree.links.new(scratch.outputs['Result'], shader.inputs['Roughness'])
        else:
            signal = _noise(tree, position, 110, 3).outputs['Fac']
            _vary(tree, signal, shader.inputs['Roughness'], min(1, roughness + 0.55 * detail), 0.18 * detail)
    _volume(mat, color, absorption)
    return mat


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
    style='clear',
    seed=0,
    absorption=0.0,
):
    mat = _texture(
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
        style='rippled' if style == 'rippled' else 'classic',
        seed=seed,
    )
    _volume(mat, color, absorption, cloudy=style == 'cloudy')
    return mat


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
