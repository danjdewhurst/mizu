"""Build and render the water lily sprites with Blender Cycles.

Run: blender -b --factory-startup -P blender/lilies.py -- [options]

With no options the script renders every cell by day and by night, then writes
the WebP files in public/art. A draft with --cells, --modes, --view or --scale only
leaves PNG files in blender/build/lilies. Add --pack to write the WebP files too.

Units are centimetres. The camera looks straight down and image up is +Y.
Blender runs the models. lilies_pack.py packs them.
"""

import argparse
import os
import subprocess
import sys

import bpy
import mathutils
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lilies_bits as lb  # noqa: E402
import lilies_models as lm  # noqa: E402
import lilies_textures as lt  # noqa: E402
from lilies_textures import ss  # noqa: E402

SUN = np.array([-0.50, 0.55, 0.95])
SUN = SUN / np.linalg.norm(SUN)
BIG, SMALL = 54.0, 30.0  # Centimetres across a 1024 cell and a 512 cell.

# Pads per cell. The turn is in degrees. Later pads lie on earlier pads.
GROUP_A = dict(cm=BIG, px=1024, pads=[
    dict(seed=102, r=10.0, at=(-12.2, -14.0), turn=-35, gap=0.24, age=0.05, bronze=0.42, wave=0.12, holes=0, spots=6,
         drops=3, dark='#4c5125', light='#6f7131', round=0.10),
    dict(seed=104, r=14.0, at=(9.7, -11.5), turn=20, gap=0.06, bend=0.16, age=0.12, bronze=0.05, wave=0.15, holes=1,
         nibbles=0, spots=10, drops=22, dark='#3f4d1f', light='#5a672b', fold=(0.5, 0.5), curls=[(-28, 0.42, 1.6, 2.85)]),
    dict(seed=101, r=14.0, at=(-11.9, 8.4), turn=205, gap=0.13, bend=0.12, age=0.22, bronze=0.12, wave=0.17, holes=2,
         nibbles=1, spots=16, drops=16, dark='#434f22', light='#626a2d', curls=[(-60, 0.36, 1.5, 2.85)]),
    dict(seed=103, r=13.0, at=(12.9, 13.0), turn=118, gap=0.17, bend=-0.10, age=0.52, bronze=0.10, wave=0.2, holes=4,
         nibbles=3, spots=34, drops=6, dark='#4d5322', light='#6d6f2e', curls=[(6, 0.32, 1.3, 2.85)]),
], flowers=[dict(seed=11, at=(-1.4, -0.6), size=13.6, tones='pink', opening=1.0, z=0.7, lean=5, lean_dir=250)])

GROUP_B = dict(cm=BIG, px=1024, pads=[
    dict(seed=203, r=14.0, at=(10.0, -11.7), turn=62, gap=0.12, bend=-0.08, age=0.26, bronze=0.0, wave=0.18, holes=3,
         nibbles=1, spots=20, drops=18, dark='#424e20', light='#636b2b', curls=[(-80, 0.40, 1.6, 2.85)]),
    dict(seed=204, r=10.4, at=(-12.7, -9.6), turn=-70, gap=0.18, age=0.02, bronze=0.18, wave=0.12, holes=0, spots=5,
         drops=7, dark='#4c5b27', light='#6e7733', round=0.12),
    dict(seed=202, r=12.0, at=(-12.8, 11.7), turn=250, gap=0.20, bend=-0.14, age=0.34, bronze=0.30, wave=0.19, holes=3,
         nibbles=2, spots=26, drops=4, dark='#475123', light='#686d2e'),
    dict(seed=201, r=13.4, at=(11.8, 11.8), turn=165, gap=0.10, bend=0.10, age=0.10, bronze=0.08, wave=0.17, holes=1,
         spots=10, drops=14, dark='#414f22', light='#5e6a2e', curls=[(-100, 0.34, 1.4, 2.85)]),
], flowers=[dict(seed=21, at=(3.2, 1.8), size=13.2, tones='white', opening=0.97, z=0.7, lean=6, lean_dir=60)],
    buds=[dict(seed=31, at=(-6.2, -3.4), length=6.0, width=2.9, turn=214, rise=24, z=1.7)])

SINGLES = [
    dict(pads=[dict(seed=301, r=13.5, turn=150, gap=0.12, bend=0.14, age=0.16, bronze=0.05, wave=0.18, holes=2, nibbles=1,
                    spots=14, drops=26, dark='#414d21', light='#5d692c', curls=[(200, 0.36, 1.5, 2.85)])]),
    dict(pads=[dict(seed=302, r=12.0, turn=-62, gap=0.20, bend=-0.10, age=0.85, bronze=0.12, wave=0.24, holes=7, nibbles=5,
                    spots=60, drops=0, dark='#595b27', light='#7a7531', curls=[(52, 0.40, 1.5, 2.85), (172, 0.27, 1.0, 2.85)])]),
    dict(pads=[dict(seed=303, r=10.8, turn=35, gap=0.035, bend=0.20, age=0.08, bronze=0.0, wave=0.13, holes=0, nibbles=0,
                    spots=6, drops=12, dark='#425224', light='#636f31', fold=(-0.45, 0.45))]),
    dict(pads=[dict(seed=304, r=9.6, turn=228, gap=0.30, age=0.30, bronze=0.62, wave=0.17, holes=2, nibbles=2, spots=18,
                    drops=3, dark='#4c501f', light='#68672b', round=0.09, point=0.07)]),
    dict(pads=[dict(seed=305, r=8.4, turn=95, gap=0.14, bend=-0.2, age=0.45, bronze=0.22, wave=0.20, holes=4, nibbles=1,
                    spots=30, drops=9, dark='#4a511f', light='#6e6f2d', curls=[(20, 0.45, 1.2, 2.85)])]),
    dict(pads=[dict(seed=306, r=7.0, turn=-15, gap=0.24, age=0.0, bronze=0.10, wave=0.10, holes=0, nibbles=0, spots=3,
                    drops=6, dark='#53622c', light='#79813a', round=0.10)]),
    dict(pads=[dict(seed=307, r=6.0, at=(-3.4, 2.4), turn=170, gap=0.20, age=0.04, bronze=0.55, wave=0.09, spots=3, drops=2,
                    dark='#4f5827', light='#707735', round=0.10),
               dict(seed=308, r=5.0, at=(4.0, -3.2), turn=40, gap=0.26, age=0.0, bronze=0.22, wave=0.08, spots=2, drops=4,
                    dark='#55642d', light='#7b833d', round=0.09)]),
    dict(pads=[], flowers=[dict(seed=41, at=(0, 0), size=12.6, tones='pink', opening=0.50, z=0.3, lean=9, lean_dir=290)]),
]
CELLS = {'a': GROUP_A, 'b': GROUP_B}
CELLS.update({str(i + 1): dict(cm=SMALL, px=512, **c) for i, c in enumerate(SINGLES)})


# ---------------------------------------------------------------- scene tools

def reset(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    c = s.cycles
    c.device = 'CPU'
    c.samples = args.samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.006
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_prefilter = 'ACCURATE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.max_bounces = 14
    c.diffuse_bounces = 7
    c.glossy_bounces = 5
    c.transmission_bounces = 10
    c.transparent_max_bounces = 16
    c.sample_clamp_indirect = 6
    c.caustics_reflective = False
    c.caustics_refractive = True
    c.blur_glossy = 0.6
    c.pixel_filter_type = 'BLACKMAN_HARRIS'
    c.filter_width = 1.25
    s.render.threads_mode = 'FIXED'
    s.render.threads = args.threads
    s.render.film_transparent = True
    s.render.use_persistent_data = True
    s.view_settings.view_transform = 'AgX'
    f = s.render.image_settings
    f.file_format, f.color_mode, f.color_depth = 'PNG', 'RGBA', '8'
    s.render.dither_intensity = 0
    s.world = bpy.data.worlds.new('sky')
    return s


def link(t, a, b):
    t.links.new(a, b)


def node(t, kind, **kw):
    n = t.nodes.new(kind)
    for k, v in kw.items():
        if k == 'inp':
            for name, val in v.items():
                if isinstance(val, bpy.types.NodeSocket):
                    t.links.new(val, n.inputs[name])
                else:
                    n.inputs[name].default_value = val
        else:
            setattr(n, k, v)
    return n


def calc(t, op, a, b=0.0, c=0.0, clamp=False):
    return node(t, 'ShaderNodeMath', operation=op, use_clamp=clamp, inp={0: a, 1: b, 2: c}).outputs[0]


def light(scene, mode):
    """Sun and sky, or moon and night sky."""
    for o in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    day = mode == 'day'
    l = bpy.data.lights.new('sun', 'SUN')
    l.angle = np.radians(1.5 if day else 5.0)
    l.energy = 4.3 if day else 1.0
    l.color = (1.0, 0.925, 0.81) if day else (0.62, 0.80, 1.0)
    l.cycles.is_caustics_light = True
    o = bpy.data.objects.new('sun', l)
    scene.collection.objects.link(o)
    o.rotation_euler = mathutils.Vector(SUN).to_track_quat('Z', 'Y').to_euler()
    t = scene.world.node_tree
    t.nodes.clear()
    geo = node(t, 'ShaderNodeTexCoord')
    sep = node(t, 'ShaderNodeSeparateXYZ', inp={0: geo.outputs['Generated']})
    z = sep.outputs[2]
    soft = node(t, 'ShaderNodeTexNoise', inp={'Vector': geo.outputs['Generated'], 'Scale': 2.3, 'Detail': 5, 'Roughness': 0.55})
    puff = node(t, 'ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', inp={0: soft.outputs[0], 1: 0.42, 2: 0.66, 3: 0.0, 4: 1.0})
    ramp = node(t, 'ShaderNodeValToRGB', inp={0: z})
    e = ramp.color_ramp.elements
    if day:
        stops = [(0.0, (0.020, 0.030, 0.024)), (0.02, (0.05, 0.065, 0.05)), (0.22, (0.10, 0.13, 0.10)),
                 (0.34, (0.42, 0.49, 0.56)), (0.62, (0.29, 0.41, 0.60)), (1.0, (0.20, 0.31, 0.52))]
        cloud = (0.72, 0.76, 0.80, 1)
    else:
        stops = [(0.0, (0.004, 0.006, 0.008)), (0.02, (0.012, 0.016, 0.022)), (0.22, (0.02, 0.028, 0.04)),
                 (0.34, (0.075, 0.105, 0.15)), (0.62, (0.06, 0.09, 0.135)), (1.0, (0.05, 0.078, 0.12))]
        cloud = (0.12, 0.15, 0.19, 1)
    while len(e) < len(stops):
        e.new(0.5)
    for el, (p, c) in zip(e, stops):
        el.position, el.color = p, (*c, 1)
    up = calc(t, 'MULTIPLY', puff.outputs[0], node(t, 'ShaderNodeMapRange', inp={0: z, 1: 0.25, 2: 0.5, 3: 0, 4: 0.6}).outputs[0])
    m = node(t, 'ShaderNodeMix', data_type='RGBA', inp={0: up})
    link(t, ramp.outputs[0], m.inputs[6])
    m.inputs[7].default_value = cloud
    bg = node(t, 'ShaderNodeBackground', inp={0: m.outputs[2], 1: 1.0})
    link(t, bg.outputs[0], node(t, 'ShaderNodeOutputWorld').inputs[0])
    scene.view_settings.look = 'AgX - High Contrast' if day else 'AgX - Base Contrast'
    scene.view_settings.exposure = 0.45 if day else 0.85


def camera(scene, cm, w, h, x=0.0, y=0.0):
    c = bpy.data.cameras.new('cam')
    c.type, c.ortho_scale = 'ORTHO', cm
    c.clip_end = 200
    o = bpy.data.objects.new('cam', c)
    o.location = (x, y, 80)
    scene.collection.objects.link(o)
    scene.camera = o
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100


def mesh(name, co, quads, mat, **attrs):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set('co', np.asarray(co, np.float32).ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set('vertex_index', quads.astype(np.int32).ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set('loop_start', np.arange(0, quads.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.shade_smooth()
    for k, v in attrs.items():
        v = np.asarray(v, np.float32)
        if v.ndim == 2:
            me.attributes.new(k, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', v.ravel())
        else:
            me.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', v.ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def image(name, arr, data=False):
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=False, float_buffer=data, is_data=data)
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = arr
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()
    return im


def material(name):
    m = bpy.data.materials.new(name)
    m.node_tree.nodes.clear()
    return m, m.node_tree


# ------------------------------------------------------------------ materials

def pad_material(name, maps, thin=0.12):
    m, t = material(name)
    g = maps['grid']
    at = node(t, 'ShaderNodeAttribute', attribute_name='flat')
    uv = node(t, 'ShaderNodeVectorMath', operation='MULTIPLY_ADD',
              inp={0: at.outputs['Vector'], 1: (0.5 / g.half, 0.5 / g.half, 0), 2: (0.5, 0.5, 0)}).outputs[0]

    def tex(key, arr, data=False):
        n = node(t, 'ShaderNodeTexImage', image=image(name + key, arr, data), interpolation='Linear', extension='EXTEND', inp={0: uv})
        return n.outputs[0]

    top, below = tex('top', maps['color']), tex('under', maps['under'])
    data = tex('data', np.stack([maps['bump'], maps['rough'], maps['sdf']], -1), True)
    sep = node(t, 'ShaderNodeSeparateXYZ', inp={0: data})
    bump = node(t, 'ShaderNodeBump', inp={'Strength': 1.0, 'Distance': 1.0, 'Height': sep.outputs[0]}).outputs[0]
    front = node(t, 'ShaderNodeBsdfPrincipled', inp={'Base Color': top, 'Roughness': sep.outputs[1], 'IOR': 1.45, 'Normal': bump,
                                                     'Specular IOR Level': 0.5})
    glow = node(t, 'ShaderNodeHueSaturation', inp={'Hue': 0.485, 'Saturation': 1.25, 'Value': 1.5, 'Color': top}).outputs[0]
    through = node(t, 'ShaderNodeBsdfTranslucent', inp={0: glow, 'Normal': bump})
    front = node(t, 'ShaderNodeMixShader', inp={0: thin, 1: front.outputs[0], 2: through.outputs[0]})
    back = node(t, 'ShaderNodeBsdfPrincipled', inp={'Base Color': below, 'Roughness': 0.42, 'Normal': bump})
    back = node(t, 'ShaderNodeMixShader', inp={0: thin, 1: back.outputs[0], 2: through.outputs[0]})
    geo = node(t, 'ShaderNodeNewGeometry')
    leaf = node(t, 'ShaderNodeMixShader', inp={0: geo.outputs['Backfacing'], 1: front.outputs[0], 2: back.outputs[0]})
    alpha = calc(t, 'MULTIPLY_ADD', sep.outputs[2], 60.0, 0.5, True)
    out = node(t, 'ShaderNodeMixShader', inp={0: alpha, 1: node(t, 'ShaderNodeBsdfTransparent').outputs[0], 2: leaf.outputs[0]})
    link(t, out.outputs[0], node(t, 'ShaderNodeOutputMaterial').inputs[0])
    return m


def tissue_material(name, through=0.42, rough=0.5, spec=0.35, warm=(1.0, 0.94, 0.90), fade=None):
    """Thin plant tissue. Light passes through and takes more colour."""
    m, t = material(name)
    col = node(t, 'ShaderNodeAttribute', attribute_name='col').outputs['Color']
    thin = node(t, 'ShaderNodeAttribute', attribute_name='thin').outputs['Fac']
    front = node(t, 'ShaderNodeBsdfPrincipled', inp={'Base Color': col, 'Roughness': rough, 'Specular IOR Level': spec, 'IOR': 1.4,
                                                     'Diffuse Roughness': 0.4})
    dyed = node(t, 'ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', inp={0: 1.0})
    link(t, col, dyed.inputs[6])
    dyed.inputs[7].default_value = (*warm, 1)
    glow = node(t, 'ShaderNodeBsdfTranslucent', inp={0: dyed.outputs[2]})
    s = node(t, 'ShaderNodeMixShader', inp={0: calc(t, 'MULTIPLY', thin, through), 1: front.outputs[0], 2: glow.outputs[0]})
    if fade:
        # The stalk sinks out of sight in the water.
        z = node(t, 'ShaderNodeSeparateXYZ', inp={0: node(t, 'ShaderNodeNewGeometry').outputs['Position']}).outputs[2]
        a = node(t, 'ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', inp={0: z, 1: fade[0], 2: fade[1], 3: 0.0, 4: 1.0})
        murk = node(t, 'ShaderNodeBsdfDiffuse', inp={0: (0.012, 0.020, 0.013, 1)})
        s = node(t, 'ShaderNodeMixShader', inp={0: a.outputs[0], 1: murk.outputs[0], 2: s.outputs[0]})
        s = node(t, 'ShaderNodeMixShader', inp={0: a.outputs[0], 1: node(t, 'ShaderNodeBsdfTransparent').outputs[0], 2: s.outputs[0]})
    link(t, s.outputs[0], node(t, 'ShaderNodeOutputMaterial').inputs[0])
    return m


def water_material():
    m, t = material('water')
    # The glint is a little soft and strong, as a lens shows it.
    glint = node(t, 'ShaderNodeBsdfGlossy', inp={'Roughness': 0.16, 'Color': (3.0, 3.0, 3.0, 1)})
    clear = node(t, 'ShaderNodeBsdfRefraction', inp={'Roughness': 0.0, 'IOR': 1.333, 'Color': (1, 1, 1, 1)})
    w = node(t, 'ShaderNodeMixShader', inp={0: node(t, 'ShaderNodeFresnel', inp={'IOR': 1.333}).outputs[0],
                                            1: clear.outputs[0], 2: glint.outputs[0]})
    link(t, w.outputs[0], node(t, 'ShaderNodeOutputMaterial').inputs[0])
    return m


# --------------------------------------------------------------------- models

class Stack:
    """Height of the leaves so far. New leaves rest on it."""

    def __init__(self, half=32.0):
        self.g = lt.Grid(half, 0.1)
        self.h = np.zeros((self.g.n, self.g.n))
        self.used = np.zeros((self.g.n, self.g.n))

    def rest(self):
        # The upper leaf spans small dips. It bends over the rim below.
        top = np.where(self.used > 0, self.h + 0.12, 0)
        wide = top.copy()
        for i in range(-7, 8):
            for j in range(-7, 8):
                if 0 < i * i + j * j <= 50:
                    wide = np.maximum(wide, np.roll(top, (i, j), (0, 1)))
        return self.g.blur(wide, 0.30)


def curl(spec, m, x, y, z):
    """Roll parts of the rim up and over to show the underside."""
    dx, dy, dz = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    rho = np.hypot(x, y)
    theta = np.arctan2(y, x)
    rim = m['grid'].sample(m['rim'], x, y)
    for i, (deg, width, depth, angle) in enumerate(spec.get('curls', [])):
        r = np.random.default_rng(spec['seed'] + 70 + i)
        off = np.angle(np.exp(1j * (theta - np.radians(deg)))) / width
        w = np.exp(-np.abs(off + 0.10 * np.sin(3 * off + r.uniform(0, 6))) ** 2.6)
        w = w * (1 + 0.10 * np.sin(5.3 * off + r.uniform(0, 6)))
        tau = np.linspace(0, 1.3, 260)
        ang = angle * ss(0.0, 0.62, tau)
        f = np.concatenate([[0], np.cumsum(np.cos(ang))[:-1] * (tau[1] - tau[0])])
        h = np.concatenate([[0], np.cumsum(np.sin(ang))[:-1] * (tau[1] - tau[0])])
        start = rim - depth * w
        s = np.clip((rho - start) / depth, 0, 1.3)
        k = np.interp(s, tau, f) * depth - s * depth
        dx += k * x / np.maximum(rho, 1e-6)
        dy += k * y / np.maximum(rho, 1e-6)
        dz += np.interp(s, tau, h) * depth
    return x + dx, y + dy, z + dz


def add_pad(spec, stack):
    m = lt.pad_maps(spec)
    g = m['grid']
    k = 3
    x, y = g.x[::k, ::k], g.y[::k, ::k]
    sdf = m['sdf'][::k, ::k]
    a = np.radians(spec['turn'])
    ca, sa = np.cos(a), np.sin(a)
    ox, oy = spec.get('at', (0, 0))
    X, Y = ca * x - sa * y + ox, sa * x + ca * y + oy
    rest = stack.rest()
    own = np.logaddexp(0, (m['z'] + 0.06) * 14) / 14
    z = own[::k, ::k] + stack.g.sample(rest, X, Y)
    cx, cy, cz = curl(spec, m, x, y, z)
    P = np.stack([ca * cx - sa * cy + ox, sa * cx + ca * cy + oy, cz], -1)
    quads = lm.grid_quads(*x.shape)
    keep = (sdf.ravel()[quads] > -0.06).any(1)
    quads = quads[keep]
    used = np.unique(quads)
    back = np.zeros(x.size, int)
    back[used] = np.arange(len(used))
    o = mesh('pad%d' % spec['seed'], P.reshape(-1, 3)[used], back[quads], pad_material('pad%d' % spec['seed'], m),
             flat=np.stack([x, y, 0 * x], -1).reshape(-1, 3)[used])
    o.cycles.is_caustics_receiver = True

    # Record the new height for the next leaf.
    wx, wy = stack.g.x - ox, stack.g.y - oy
    lx, ly = ca * wx + sa * wy, -sa * wx + ca * wy
    inside = (np.maximum(np.abs(lx), np.abs(ly)) < g.half - 0.1) & (g.sample(m['sdf'], lx, ly) > 0)
    stack.h = np.where(inside, g.sample(own, lx, ly) + rest, stack.h)
    stack.used = np.maximum(stack.used, inside)
    box = P.reshape(-1, 3)[(sdf.ravel() > 0)]

    place = dict(P=P, sdf=sdf, step=g.px * k, half=g.half, spec=spec, lift=cz - z)
    return box, place, inside


def add_drops(place, later, blocks, water):
    """A few drops of many sizes. Some sit in loose groups."""
    spec, P, sdf = place['spec'], place['P'], place['sdf']
    count = spec.get('drops', 0)
    if not count:
        return
    r = np.random.default_rng(spec['seed'] + 90)
    n = P.shape[0]
    spots, tries = [], 0
    while len(spots) < count and tries < 4000:
        tries += 1
        if spots and r.random() < 0.42:
            b = spots[r.integers(len(spots))]
            i, j = (np.array(b[:2]) + r.normal(0, 1.0, 2) / place['step']).astype(int)
            rad = np.exp(r.normal(np.log(0.10), 0.4))
        else:
            i, j = r.integers(4, n - 4, 2)
            rad = np.exp(r.normal(np.log(0.20), 0.5))
        rad = float(np.clip(rad, 0.045, 0.46))
        if not (4 <= i < n - 4 and 4 <= j < n - 4) or sdf[i, j] < rad + 0.35 or place['lift'][i, j] > 0.02:
            continue
        p = P[i, j]
        if any(np.hypot(p[0] - q[3][0], p[1] - q[3][1]) < 1.15 * (rad + q[2]) for q in spots):
            continue
        if any(np.hypot(p[0] - bx, p[1] - by) < br for bx, by, br in blocks):
            continue
        g, covers = later
        gi, gj = int((p[1] + g.half) / g.px), int((p[0] + g.half) / g.px)
        m = int(rad / g.px) + 3
        if any(c[gi - m:gi + m, gj - m:gj + m].any() for c in covers):
            continue
        spots.append((i, j, rad, p))
    parts = []
    for i, j, rad, p in spots:
        nrm = np.cross(P[i, j + 3] - P[i, j - 3], P[i + 3, j] - P[i - 3, j])
        nrm = nrm / np.linalg.norm(nrm)
        parts.append(lm.drop(r, rad, p - 0.012 * nrm, nrm))
    if parts:
        d = lm.join(parts)
        o = mesh('drops%d' % spec['seed'], d['co'], d['quads'], water)
        o.cycles.is_caustics_caster = True


def build(cell):
    """Build one cell. Returns the points that set its bounds."""
    stack, water = Stack(), water_material()
    petals = tissue_material('petal')
    gold = tissue_material('gold', 0.35, 0.55, 0.3, (1.0, 0.86, 0.6))
    green = tissue_material('green', 0.10, 0.45, 0.4)
    stalk = tissue_material('stalk', 0.0, 0.4, 0.5, fade=(-1.6, 0.0))
    box, places, covers, blocks = [], [], [], []
    for f in cell.get('flowers', []):
        blocks.append((*f['at'], f['size'] * 0.40))
    for spec in cell.get('pads', []):
        b, place, inside = add_pad(spec, stack)
        box.append(b)
        places.append(place)
        covers.append(inside)
    for f in cell.get('flowers', []):
        base = stack.g.sample(stack.h, *f['at']) if cell.get('pads') else 0
        p, s = lm.flower(f['seed'], f['size'], dict(pink=lm.PINK, white=lm.WHITE)[f['tones']], f['opening'])
        for part, mat, name in ((p, petals, 'petals'), (s, gold, 'gold')):
            part = lm.turn(part, 0, np.radians(f['lean']), np.radians(f['lean_dir']), (*f['at'], f['z'] + base))
            mesh(name, part['co'], part['quads'], mat, col=part['col'], thin=part['thin'])
            box.append(part['co'])
    for f in cell.get('buds', []):
        p = lm.bud(f['seed'], f['length'], f['width'], lm.PINK)
        a, e = np.radians(f['turn']), np.radians(f['rise'])
        rot = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
               @ np.array([[np.cos(e), 0, -np.sin(e)], [0, 1, 0], [np.sin(e), 0, np.cos(e)]]))
        at = np.array([*f['at'], f['z']])
        p['co'] = p['co'] @ rot.T + at
        mesh('bud', p['co'], p['quads'], petals, col=p['col'], thin=p['thin'])
        d = rot[:, 0]
        # The stalk drops away from the bud and goes under water.
        q = np.linspace(0, 1, 40)[:, None]
        path = at + d * 0.25 - d * 4.6 * q + np.array([0, 0, -5.5]) * q ** 2.0
        s = lm.tube(path[::-1], 0.33 + 0.05 * np.linspace(0, 1, 40) ** 6, '#7a6a45')
        mesh('stalk', s['co'], s['quads'], stalk, col=s['col'], thin=s['thin'])
        box.append(p['co'])
        blocks.append((at[0] + d[0] * 2.5, at[1] + d[1] * 2.5, 3.2))
    for i, place in enumerate(places):
        add_drops(place, (stack.g, covers[i + 1:]), blocks, water)
    return np.concatenate(box)


def render_cell(key, args):
    cell = CELLS[key]
    scene = reset(args)
    box = build(cell)
    lo, hi = box[:, :2].min(0), box[:, :2].max(0)
    room = cell['cm'] * (1 - 22 / cell['px'])
    size = hi - lo
    print('CELL', key, 'size %.1f x %.1f cm, room %.1f' % (*size, room), flush=True)
    if max(size) > room:
        raise SystemExit('Cell %s does not fit.' % key)
    px = int(cell['px'] * args.scale)
    mid, cm = (lo + hi) / 2, cell['cm']
    if args.view:
        x, y, cm = map(float, args.view.split(','))
        mid = mid + (x, y)
    camera(scene, cm, px, px, *mid)
    shoot(scene, key, args)


def render_bits(args):
    """Eight small items. Each one fills its own 128 pixel cell."""
    scene = reset(args)
    petal = tissue_material('petal', 0.45, 0.5, 0.3)
    leaf = tissue_material('leaf', 0.25, 0.55, 0.3, (1.0, 0.85, 0.6))
    crust = tissue_material('crust', 0.0, 0.8, 0.25)

    def put(i, size, parts):
        # Scale to the size in pixels. One unit is 100 pixels.
        pts = np.concatenate([p['co'] if 'keep' not in p else p['co'][p['keep']] for p in parts])
        lo, hi = pts.min(0), pts.max(0)
        k = size / 100 / max(hi[:2] - lo[:2])
        at = np.array([1.28 * (i % 4) - 1.92, 0.64 - 1.28 * (i // 4), 0])
        mid = (lo + hi) / 2
        for p in parts:
            p['co'] = (p['co'] - mid) * k + at
        return k

    petals = [(501, 24, 0.55, 0.0, 0.7, 0.13, False, 0.2), (502, -58, 0.95, 0.5, 0.5, 0.10, False, 0.5),
              (503, 118, 0.60, -0.9, 0.9, 0.15, False, 0.0), (504, 200, 0.80, 0.0, 1.1, 0.12, True, 0.4),
              (505, -112, 1.5, 0.2, 0.2, 0.09, False, 0.7)]
    for i, spec in enumerate(petals):
        p = lb.blossom(*spec)
        put(i, (102, 100, 98, 102, 100)[i], [p])
        mesh('petal%d' % i, p['co'], p['quads'], petal, col=p['col'], thin=p['thin'])

    m, stalk = lb.maple(511)
    g, k = m['grid'], 3
    x, y = g.x[::k, ::k], g.y[::k, ::k]
    a = np.radians(-24)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    sheet = dict(co=np.stack([x, y, m['z'][::k, ::k]], -1).reshape(-1, 3) @ turn.T, keep=m['sdf'][::k, ::k].ravel() > 0)
    stalk['co'] = stalk['co'] @ turn.T
    m['bump'] = m['bump'] * put(5, 106, [sheet, stalk])
    quads = lm.grid_quads(*x.shape)
    quads = quads[(m['sdf'][::k, ::k].ravel()[quads] > -0.04).any(1)]
    mesh('maple', sheet['co'], quads, pad_material('maple', m, 0.25), flat=np.stack([x, y, 0 * x], -1).reshape(-1, 3))
    mesh('maple stalk', stalk['co'], stalk['quads'], leaf, col=stalk['col'], thin=stalk['thin'])

    for i, size, p, mat in ((6, 106, lb.bamboo(521), leaf), (7, 90, lb.pellet(531), crust)):
        put(i, size, [p])
        mesh('bit%d' % i, p['co'], p['quads'], mat, col=p['col'], thin=p['thin'])
    camera(scene, 5.12, int(512 * args.scale), int(256 * args.scale))
    shoot(scene, 'bits', args, ['day'])


def shoot(scene, key, args, modes=None):
    for mode in modes or args.modes:
        light(scene, mode)
        scene.render.filepath = os.path.join(args.work, '%s-%s.png' % (key, mode))
        bpy.ops.render.render(write_still=True)


ALL_CELLS, ALL_MODES = 'a,b,1,2,3,4,5,6,7,8,bits', 'day,night'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=os.path.join(HERE, 'build', 'lilies'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'public', 'art'))
    ap.add_argument('--cells', default=ALL_CELLS)
    ap.add_argument('--modes', default=ALL_MODES)
    ap.add_argument('--samples', type=int, default=400)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    ap.add_argument('--view', help='Draft close-up: x,y,width in cm from the cell centre')
    ap.add_argument('--pack', action='store_true', help='Write the WebP files after a draft as well')
    ap.add_argument('--python', default='python3', help='Python with Pillow and numpy, for the WebP files')
    args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    complete = (args.cells, args.modes, args.scale, args.view) == (ALL_CELLS, ALL_MODES, 1.0, None)
    if complete or args.pack:
        # Stop before the long work when a library is missing.
        subprocess.run([args.python, '-c', 'import numpy, PIL'], check=True)
    args.modes = args.modes.split(',')
    args.work = os.path.abspath(args.work)
    os.makedirs(args.work, exist_ok=True)
    for key in args.cells.split(','):
        if key == 'bits':
            render_bits(args)
        else:
            render_cell(key, args)
    if complete or args.pack:
        subprocess.run([args.python, os.path.join(HERE, 'lilies_pack.py'), args.work, args.out], check=True)


main()
