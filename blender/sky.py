# Render what the water reflects: the sky, soft clouds and a Japanese maple above the pond.
#
#   blender -b --factory-startup -P blender/sky.py -- [--size 1024] [--samples 128]
#
# A fisheye camera at the water looks straight up. Directions map to the image like this:
#   x = 0.5 + east * angle / FOV, y = 0.5 + south * angle / FOV
# This matches screen axes, so the shader can look up a reflected ray directly.
#
# public/art/sky.webp  light from above, square root encoded. White is 2.5 times the sky.
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ART, TMP, Nodes, args, cycles, maple_leaf, render_exr, reset, save, sun_light

opt = args(size=1024, samples=128, threads=0, seed=5)
random.seed(opt.seed)
noise.seed_set(opt.seed)
reset()
scene = bpy.context.scene
FOV = 110
WHITE = 2.5

# --- Sky and clouds ----------------------------------------------------------
tree = scene.world.node_tree
sky_nodes = Nodes('unused')
sky_nodes.tree = tree
tree.nodes.clear()
n = sky_nodes
view = n.new('ShaderNodeTexCoord').outputs['Generated']
axes = n.new('ShaderNodeSeparateXYZ', {0: view})
up = n.math('MAXIMUM', axes.outputs['Z'], 0.05)
# Project the clouds on a flat layer so they shrink towards the horizon.
flat = n.new(
    'ShaderNodeCombineXYZ',
    {'X': n.math('DIVIDE', axes.outputs['X'], up), 'Y': n.math('DIVIDE', axes.outputs['Y'], up)},
).outputs[0]
blue = n.ramp(axes.outputs['Z'], [(0.35, (0.55, 0.7, 0.86, 1)), (0.75, (0.24, 0.41, 0.68, 1)), (1, (0.16, 0.31, 0.6, 1))])
shape = n.noise(flat, 1.5, 9, 0.56, 0.35)
cover = n.ramp(shape, [(0.44, 0), (0.62, 0.8), (0.75, 1)])
thick = n.noise(flat, 3.4, 7, 0.6)
cloud = n.mix(n.ramp(thick, [(0.35, 0), (0.7, 1)]), (1.7, 1.66, 1.6, 1), (0.92, 0.96, 1.04, 1))
colour = n.mix(cover, blue, cloud)
background = n.new('ShaderNodeBackground', {'Color': colour, 'Strength': 1}).outputs[0]
n.new('ShaderNodeOutputWorld', {'Surface': background})

# --- Maple -------------------------------------------------------------------


def bark():
    n = Nodes('bark')
    p = n.new('ShaderNodeNewGeometry').outputs['Position']
    c = n.mix(n.noise(p, 3, 6, 0.6), (0.035, 0.028, 0.022, 1), (0.11, 0.095, 0.075, 1))
    n.principled(c, 0.9)
    return n.material


def foliage():
    n = Nodes('foliage')
    r = n.new('ShaderNodeObjectInfo').outputs['Random']
    c = n.ramp(r, [(0, (0.045, 0.12, 0.012, 1)), (0.6, (0.1, 0.2, 0.02, 1)), (0.9, (0.2, 0.22, 0.03, 1)), (1, (0.33, 0.13, 0.03, 1))])
    n.principled(c, 0.45, None, transmission=0.55)
    return n.material


leaves = [maple_leaf(f'maple{k}', curl=0.2 + 0.1 * k, seed=20 + k) for k in range(5)]
look = foliage()
for mesh in leaves:
    mesh.materials.append(look)
curves = bpy.data.curves.new('branches', 'CURVE')
curves.dimensions = '3D'
curves.bevel_depth = 1
curves.bevel_resolution = 3
curves.materials.append(bark())
tips = []


def grow(at, heading, length, radius, level):
    steps = max(5, int(length / 0.16))
    spline = curves.splines.new('POLY')
    spline.points.add(steps)
    bend = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 0.4))) * 0.1
    p, d = at.copy(), heading.normalized()
    for s in range(steps + 1):
        v = s / steps
        spline.points[s].co = (*p, 1)
        spline.points[s].radius = radius * (1 - 0.72 * v)
        if s and level < 4:
            chance = [0.34, 0.4, 0.46, 0.4][level]
            if v > 0.16 and random.random() < chance:
                side = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0.1, 0.3))).normalized()
                child = (d * 0.62 + side * 0.75).normalized()
                child.z *= 0.45
                grow(p, child, length * random.uniform(0.3, 0.58), radius * (1 - 0.72 * v) * 0.55, level + 1)
        if level >= 2 and v > 0.25:
            tips.append((p.copy(), d.copy()))
        wander = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 0.5))) * 0.13
        d = (d + bend * 0.5 + wander + Vector((0, 0, 0.12 - d.z * 0.25))).normalized()
        p = p + d * (length / steps)


# Limbs reach over the water from the banks. The middle stays open to the sky.
for x, y, z, dx, dy, length, radius in [
    (-11.5, 6.0, 5.0, 1.0, -0.36, 8.8, 0.2),
    (-9.5, 9.5, 5.6, 0.75, -0.8, 8.6, 0.17),
    (-12.0, 1.2, 4.8, 1.0, 0.02, 6.6, 0.13),
    (-3.6, 11.5, 5.4, 0.25, -1.0, 7.4, 0.14),
    (4.2, 12.0, 5.8, 0.02, -1.0, 6.2, 0.1),
    (11.8, -7.6, 5.0, -1.0, 0.5, 8.6, 0.19),
    (12.4, -1.6, 5.2, -1.0, 0.1, 7.0, 0.14),
    (6.4, -11.6, 5.2, -0.35, 1.0, 7.0, 0.13),
    (-11.0, -11.5, 5.4, 0.7, 0.8, 7.6, 0.13),
]:
    grow(Vector((x, y, z)), Vector((dx, dy, 0.08)), length, radius, 0)
limbs = bpy.data.objects.new('branches', curves)
scene.collection.objects.link(limbs)
for p, d in tips:
    for _ in range(random.randint(1, 3)):
        spread = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(-0.1, 0.5))) * 0.16
        ob = bpy.data.objects.new('leaf', random.choice(leaves))
        ob.matrix_world = (
            Matrix.Translation(p + spread)
            @ Euler((random.gauss(0, 0.45), random.gauss(0, 0.45), random.uniform(0, math.tau))).to_matrix().to_4x4()
            @ Matrix.Scale(random.uniform(0.13, 0.25), 4)
        )
        scene.collection.objects.link(ob)
print('leaves', len(scene.collection.objects))

# --- Render ------------------------------------------------------------------
sun_light(strength=5)
data = bpy.data.cameras.new('camera')
data.type = 'PANO'
data.panorama_type = 'FISHEYE_EQUIDISTANT'
data.fisheye_fov = math.radians(FOV)
data.dof.use_dof = True
data.dof.focus_distance = 5
data.dof.aperture_fstop = 1.2
camera = bpy.data.objects.new('camera', data)
# This camera looks up with east to the right and south at the top. Flip the rows after the render.
camera.rotation_euler = (math.pi, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
# A fisheye image fills a circle. Overscan so that the square corners carry sky too.
data.fisheye_fov = math.radians(FOV) * math.sqrt(2)
scene.render.resolution_x = scene.render.resolution_y = round(opt.size * math.sqrt(2))
cycles(opt.samples, opt.threads)
image = render_exr('sky')[..., :3]
edge = (image.shape[0] - opt.size) // 2
image = image[edge : edge + opt.size, edge : edge + opt.size][::-1]
np.savez_compressed(os.path.join(TMP, 'sky.npz'), sky=image)
print('light', np.percentile(image, [2, 25, 50, 75, 98]))
save(np.sqrt(np.clip(image / WHITE, 0, 1)), os.path.join(ART, 'sky.webp'), 72)
