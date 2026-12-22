# Build the pond bed and render it with Cycles.
#
#   blender -b --factory-startup -P blender/bed.py -- [--size 2048] [--samples 160]
#
# Stones fall into a basin with rigid body physics, then silt and leaves settle on them.
# One Blender unit is 10 cm. The camera looks straight down. Image up is +Y.
#
# public/art/bed.webp        colour under an even sky, square root encoded
# public/art/bed-light.webp  red and green: sunlight divided by skylight. blue: depth of the bed
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ART, TMP, Nodes, args, cycles, render_exr, reset, save, sun_light, ortho_camera, maple_leaf

opt = args(size=2048, samples=160, threads=0, stones=3600, seed=7)
random.seed(opt.seed)
noise.seed_set(opt.seed)
reset()
scene = bpy.context.scene

WIDTH, HEIGHT = 21.0, 21.0 / 1.6
SHALLOW, DEEP = 2.5, 4.7
# Skylight and sunlight share this scale in the sun map. See `bed` in public/render.js.
SUN_RANGE = 2.4


def smooth(a, b, x):
    x = min(1, max(0, (x - a) / (b - a)))
    return x * x * (3 - 2 * x)


def basin(x, y):
    """Height of the hard floor. The middle is deep and the banks rise."""
    r = math.hypot(x / (WIDTH * 0.5), y / (HEIGHT * 0.5) * 0.94)
    r += 0.22 * noise.noise(Vector((x * 0.16, y * 0.16, 3)))
    z = -DEEP + (DEEP - SHALLOW) * smooth(0.42, 1.22, r)
    return z + 0.16 * noise.noise(Vector((x * 0.5, y * 0.5, 9)))


def height_mesh(name, fn, nx, ny, margin=1.5):
    w, h = WIDTH + margin * 2, HEIGHT + margin * 2
    verts = [
        (x, y, fn(x, y))
        for y in np.linspace(-h / 2, h / 2, ny)
        for x in np.linspace(-w / 2, w / 2, nx)
    ]
    faces = [
        (j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
        for j in range(ny - 1)
        for i in range(nx - 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.shade_smooth()
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    return ob


def stone_mesh(i, subdivisions):
    """A river stone: a flattened ball with broad worn facets."""
    rng = random.Random(100 + i)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=1)
    ob = bpy.context.object
    mesh = ob.data
    seed = Vector((i * 7.3, i * 3.1, 0))
    shape = Vector((1, rng.uniform(0.66, 0.92), rng.uniform(0.4, 0.68)))
    planes = [
        (Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized(), rng.uniform(0.74, 0.93))
        for _ in range(7)
    ]
    for v in mesh.vertices:
        d = v.co.normalized()
        r = 1 + 0.2 * noise.noise(d * 1.1 + seed) + 0.075 * noise.noise(d * 2.7 + seed)
        for n, limit in planes:
            # Press each facet in softly.
            over = d.dot(n) * r - limit
            if over > 0:
                r -= over * 0.72
        if subdivisions > 3:
            r += 0.011 * noise.noise(d * 9 + seed) + 0.005 * noise.noise(d * 23 + seed)
        v.co = Vector((d.x * shape.x, d.y * shape.y, d.z * shape.z)) * r
    mesh.shade_smooth()
    bpy.data.objects.remove(ob)
    return mesh


# --- Physics -----------------------------------------------------------------
bpy.ops.rigidbody.world_add()
world = scene.rigidbody_world
world.collection = bpy.data.collections.new('bodies')
world.substeps_per_frame = 6
world.solver_iterations = 12
KINDS = 9
proxies = [stone_mesh(i, 2) for i in range(KINDS)]
floor = height_mesh('basin', basin, 90, 60)
world.collection.objects.link(floor)
floor.rigid_body.type = 'PASSIVE'
floor.rigid_body.collision_shape = 'MESH'
floor.rigid_body.friction = 0.95

stones = []
for i in range(opt.stones):
    x = random.uniform(-0.55, 0.55) * WIDTH
    y = random.uniform(-0.56, 0.56) * HEIGHT
    bank = smooth(0.35, 1.05, math.hypot(x / (WIDTH * 0.5), y / (HEIGHT * 0.5)))
    # Many pebbles, some cobbles and a few boulders near the banks.
    pick = random.random()
    if pick < 0.006 + 0.026 * bank:
        radius = random.uniform(0.7, 1.4) * (0.7 + 0.4 * bank)
    elif pick < 0.17:
        radius = random.uniform(0.34, 0.68)
    else:
        radius = 0.11 + 0.24 * random.random() ** 1.7
    if radius < 0.34 and random.random() > 0.45 + 0.6 * bank:
        continue
    ob = bpy.data.objects.new(f'stone{i}', proxies[i % KINDS])
    ob.scale = (radius,) * 3
    ob.location = (x, y, basin(x, y) + 0.6 + radius + 9 * random.random() ** 1.3)
    ob.rotation_euler = Euler([random.uniform(0, math.tau) for _ in range(3)])
    scene.collection.objects.link(ob)
    world.collection.objects.link(ob)
    body = ob.rigid_body
    body.collision_shape = 'CONVEX_HULL'
    body.mass = radius**3 * 10
    body.friction = 0.82
    body.restitution = 0.02
    body.linear_damping = 0.12
    body.angular_damping = 0.3
    stones.append(ob)
scene.frame_end = 170
world.point_cache.frame_end = 170
for frame in range(1, 171):
    scene.frame_set(frame)
deps = bpy.context.evaluated_depsgraph_get()
settled = [(ob, ob.evaluated_get(deps).matrix_world.copy()) for ob in stones]
bpy.ops.rigidbody.world_remove()
print('stones', len(settled))

# --- Materials ---------------------------------------------------------------


def film(n, colour, rough=0.55):
    """Cover the upper faces with algae, then drop silt into the hollows."""
    position = n.new('ShaderNodeNewGeometry')
    up = n.new('ShaderNodeSeparateXYZ', {0: position.outputs['Normal']}).outputs['Z']
    patch = n.noise(position.outputs['Position'], 0.9, 7, 0.62)
    fine = n.noise(position.outputs['Position'], 9, 5, 0.65)
    cover = n.math('MULTIPLY', n.ramp(up, [(0.1, 0), (0.95, 1)]), n.ramp(patch, [(0.3, 0.3), (0.58, 1)]))
    cover = n.math('MULTIPLY', cover, n.ramp(fine, [(0.25, 0.45), (0.7, 1)]))
    algae = n.ramp(
        n.noise(position.outputs['Position'], 2.3, 6, 0.6),
        [(0.3, (0.032, 0.043, 0.014, 1)), (0.52, (0.078, 0.082, 0.03, 1)), (0.72, (0.13, 0.105, 0.045, 1))],
    )
    c = n.mix(n.math('MULTIPLY', cover, 0.86), colour, algae)
    ao = n.new('ShaderNodeAmbientOcclusion', {'Distance': 0.45}, samples=8).outputs['AO']
    silt = n.math('MULTIPLY', n.ramp(ao, [(0.25, 1), (0.72, 0)]), n.ramp(up, [(0.25, 0), (0.8, 0.85)]))
    c = n.mix(silt, c, (0.105, 0.083, 0.048, 1))
    return c, n.math('ADD', n.math('MULTIPLY', fine, 0.5), n.math('MULTIPLY', cover, 0.35)), rough


def stone_material():
    n = Nodes('stone')
    info = n.new('ShaderNodeObjectInfo')
    coord = n.new('ShaderNodeTexCoord').outputs['Object']
    offset = n.new('ShaderNodeVectorMath', {0: coord, 1: info.outputs['Location']}, operation='ADD').outputs[0]
    base = n.ramp(
        info.outputs['Random'],
        [
            (0.0, (0.065, 0.068, 0.07, 1)),
            (0.14, (0.17, 0.165, 0.155, 1)),
            (0.28, (0.3, 0.27, 0.225, 1)),
            (0.42, (0.105, 0.1, 0.1, 1)),
            (0.56, (0.26, 0.195, 0.135, 1)),
            (0.68, (0.34, 0.31, 0.26, 1)),
            (0.8, (0.125, 0.135, 0.14, 1)),
            (0.9, (0.24, 0.13, 0.09, 1)),
            (1.0, (0.38, 0.355, 0.31, 1)),
        ],
    )
    cloud = n.noise(offset, 1.6, 6, 0.6)
    speck = n.noise(offset, 26, 3, 0.7)
    bands = n.new('ShaderNodeTexWave', {'Vector': offset, 'Scale': 0.8, 'Distortion': 5, 'Detail': 4}).outputs[1]
    c = n.mix(n.ramp(cloud, [(0.35, 0.0), (0.7, 0.6)]), base, n.scale(base, 0.45))
    # Only one stone in six carries quartz bands.
    pick = n.math('FRACT', n.math('MULTIPLY', info.outputs['Random'], 17.3))
    veined = n.math('MULTIPLY', n.math('GREATER_THAN', pick, 0.83), n.ramp(cloud, [(0.35, 0.1), (0.6, 0.5)]))
    c = n.mix(n.math('MULTIPLY', n.ramp(bands, [(0.8, 0), (0.94, 1)]), veined), c, (0.42, 0.39, 0.34, 1))
    c = n.mix(n.ramp(speck, [(0.58, 0), (0.7, 0.55)]), c, n.scale(base, 0.3))
    c = n.mix(n.ramp(speck, [(0.3, 0.45), (0.4, 0)]), c, n.scale(base, 1.6))
    c, bump, rough = film(n, c)
    n.principled(c, rough, n.bump(bump, 0.4, 0.035))
    return n.material


def silt_material():
    n = Nodes('silt')
    p = n.new('ShaderNodeNewGeometry').outputs['Position']
    broad = n.noise(p, 0.5, 6, 0.6)
    grain = n.noise(p, 34, 4, 0.75)
    clump = n.noise(p, 4.5, 8, 0.68)
    c = n.ramp(broad, [(0.3, (0.05, 0.043, 0.024, 1)), (0.55, (0.098, 0.079, 0.045, 1)), (0.75, (0.15, 0.122, 0.074, 1))])
    c = n.mix(n.ramp(clump, [(0.42, 0), (0.62, 0.7)]), c, (0.036, 0.042, 0.017, 1))
    c = n.mix(n.ramp(grain, [(0.56, 0), (0.74, 0.6)]), c, (0.24, 0.2, 0.14, 1))
    c = n.mix(n.ramp(grain, [(0.26, 0.6), (0.42, 0)]), c, (0.024, 0.02, 0.012, 1))
    n.principled(c, 0.95, n.bump(n.math('ADD', grain, n.math('MULTIPLY', clump, 1.7)), 0.6, 0.06))
    return n.material


def leaf_material():
    n = Nodes('leaf')
    info = n.new('ShaderNodeObjectInfo').outputs['Random']
    p = n.new('ShaderNodeNewGeometry').outputs['Position']
    c = n.ramp(
        info,
        [
            (0, (0.04, 0.022, 0.01, 1)),
            (0.35, (0.12, 0.055, 0.02, 1)),
            (0.62, (0.2, 0.115, 0.036, 1)),
            (0.85, (0.24, 0.062, 0.022, 1)),
            (1, (0.27, 0.19, 0.06, 1)),
        ],
    )
    decay = n.noise(p, 6, 7, 0.7)
    c = n.mix(n.ramp(decay, [(0.42, 0), (0.66, 0.85)]), c, (0.028, 0.02, 0.01, 1))
    n.principled(c, 0.7, n.bump(decay, 0.35, 0.03))
    return n.material


def weed_material():
    n = Nodes('weed')
    info = n.new('ShaderNodeObjectInfo').outputs['Random']
    along = n.new('ShaderNodeSeparateXYZ', {0: n.new('ShaderNodeTexCoord').outputs['UV']}).outputs['Y']
    c = n.mix(info, (0.03, 0.05, 0.012, 1), (0.075, 0.088, 0.022, 1))
    c = n.mix(n.ramp(along, [(0, 0.6), (0.5, 0), (1, 0.35)]), c, (0.075, 0.055, 0.02, 1))
    n.principled(c, 0.5, None, transmission=0.3)
    return n.material


# --- Dress the scene ---------------------------------------------------------
finals = [stone_mesh(i, 5) for i in range(KINDS)]
rock = stone_material()
for mesh in finals:
    mesh.materials.append(rock)
for ob, matrix in settled:
    if matrix.translation.z < -9:
        bpy.data.objects.remove(ob)
        continue
    ob.data = finals[proxies.index(ob.data)]
    ob.matrix_world = matrix


def silt(x, y):
    """Mud fills the deep middle and leaves only the stone tops there."""
    r = math.hypot(x / (WIDTH * 0.5), y / (HEIGHT * 0.5))
    n1 = noise.noise(Vector((x * 0.33, y * 0.33, 21)))
    n2 = noise.fractal(Vector((x * 1.1, y * 1.1, 2)), 1, 2, 5)
    return basin(x, y) + 0.16 + 0.95 * (1 - smooth(0.12, 1.05, r + n1 * 0.7)) + 0.05 * n2


mud = height_mesh('silt', silt, 520, 330)
mud.data.materials.append(silt_material())
floor.hide_render = True
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()


def drop(x, y):
    hit, at, normal, *_ = scene.ray_cast(deps, Vector((x, y, 2)), Vector((0, 0, -1)))
    return (at, normal) if hit else (Vector((x, y, -DEEP)), Vector((0, 0, 1)))


leaf_look = leaf_material()
shapes = [maple_leaf(f'maple{k}', curl=0.16 + 0.09 * k, seed=k) for k in range(4)]
for k in range(3):
    # Slender willow leaves.
    n = 12
    verts, faces = [], []
    for a in range(n + 1):
        v = a / n
        wide = 0.17 * math.sin(math.pi * v**0.8) ** 0.8
        lift = 0.1 * math.sin(v * 3 + k)
        verts += [(v - 0.5, -wide, lift + wide * 0.35), (v - 0.5, 0, lift), (v - 0.5, wide, lift + wide * 0.3)]
        if a:
            o = a * 3
            faces += [(o - 3, o - 2, o + 1, o), (o - 2, o - 1, o + 2, o + 1)]
    mesh = bpy.data.meshes.new('willow')
    mesh.from_pydata(verts, [], faces)
    mesh.shade_smooth()
    shapes.append(mesh)
for mesh in shapes:
    mesh.materials.clear()
    mesh.materials.append(leaf_look)
for i in range(120):
    x, y = random.gauss(0, 0.27) * WIDTH, random.gauss(0, 0.29) * HEIGHT
    at, normal = drop(x, y)
    ob = bpy.data.objects.new('leaf', random.choice(shapes))
    size = random.uniform(0.32, 0.62)
    normal = (normal + Vector((0, 0, 0.9))).normalized()
    ob.matrix_world = (
        Matrix.Translation(at + normal * 0.035)
        @ Vector((0, 0, 1)).rotation_difference(normal).to_matrix().to_4x4()
        @ Matrix.Rotation(random.uniform(0, math.tau), 4, 'Z')
        @ Matrix.Scale(size, 4)
    )
    scene.collection.objects.link(ob)

# Tufts of eelgrass lean with a slow current near the banks.
weed = weed_material()
for i in range(26):
    side = random.random() * math.tau
    x = math.cos(side) * WIDTH * random.uniform(0.36, 0.5)
    y = math.sin(side) * HEIGHT * random.uniform(0.36, 0.5)
    at, _ = drop(x, y)
    verts, faces, uvs = [], [], []
    for blade in range(random.randint(24, 52)):
        a = random.uniform(0, math.tau)
        lean = Vector((0.75, -0.3, 0)) * random.uniform(0.5, 1.2) + Vector((math.cos(a), math.sin(a), 0)) * 0.6
        length = random.uniform(0.35, 1.05)
        side_axis = Vector((-lean.y, lean.x, 0)).normalized()
        start = Vector((math.cos(a), math.sin(a), 0)) * random.uniform(0, 0.12)
        for s in range(9):
            v = s / 8
            c = start + lean * length * v**1.5 + Vector((0, 0, length * (v - 0.45 * v * v)))
            c += side_axis * 0.09 * math.sin(v * 5 + a * 3)
            wide = 0.021 * (1 - v**3) + 0.003
            twist = Vector((0, 0, 0.5 * math.sin(a + v * 3)))
            base = len(verts)
            verts += [c - (side_axis + twist) * wide, c + (side_axis + twist) * wide]
            uvs += [(0, v), (1, v)]
            if s:
                faces.append((base - 2, base - 1, base + 1, base))
    mesh = bpy.data.meshes.new('weed')
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new()
    for loop in mesh.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.shade_smooth()
    mesh.materials.append(weed)
    ob = bpy.data.objects.new('weed', mesh)
    ob.location = at
    scene.collection.objects.link(ob)

# --- Render ------------------------------------------------------------------
ortho_camera(WIDTH, opt.size, round(opt.size / 1.6))
cycles(opt.samples, opt.threads)
background = scene.world.node_tree.nodes['Background']
background.inputs['Color'].default_value = (1, 1, 1, 1)
background.inputs['Strength'].default_value = 1
sky = render_exr('bed-sky')
background.inputs['Strength'].default_value = 0
# The sun bends towards the vertical as it enters the water.
sun_light(strength=math.pi, refracted=True)
sun = render_exr('bed-sun')

n = Nodes('depth')
z = n.new('ShaderNodeSeparateXYZ', {0: n.new('ShaderNodeNewGeometry').outputs['Position']}).outputs['Z']
n.output(n.new('ShaderNodeEmission', {'Color': n.math('MULTIPLY', z, -0.2)}).outputs[0])
bpy.context.view_layer.material_override = n.material
cycles(16, opt.threads, denoise=False)
depth = render_exr('bed-depth')[..., 0]

luma = np.array([0.2126, 0.7152, 0.0722])
ratio = (sun[..., :3] @ luma) / np.maximum(sky[..., :3] @ luma, 1e-3)
print('albedo', np.percentile(sky[..., :3] @ luma, [2, 25, 50, 75, 98]))
print('ratio', np.percentile(ratio, [2, 25, 50, 75, 98]), 'depth', np.percentile(depth, [0, 5, 50, 95, 100]))
np.savez_compressed(os.path.join(TMP, 'bed.npz'), sky=sky[..., :3], sun=sun[..., :3], depth=depth)
light = np.clip(ratio / SUN_RANGE, 0, 1) ** 0.5
save(np.sqrt(np.clip(sky[..., :3] * 1.9, 0, 1)), os.path.join(ART, 'bed.webp'), 80)
save(np.stack([light, light, np.clip(depth, 0, 1)], -1), os.path.join(ART, 'bed-light.webp'), 70)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(TMP, 'bed.blend'))
