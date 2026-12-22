# Shared helpers for the pond bed and sky scenes. All scenes use one sun direction.
import argparse
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, 'public', 'art')
TMP = os.environ.get('MIZU_BUILD', os.path.join(ROOT, 'blender', 'build'))
os.makedirs(TMP, exist_ok=True)
SUN = Vector((-0.50, 0.55, 0.95)).normalized()


def args(**defaults):
    parser = argparse.ArgumentParser()
    for key, value in defaults.items():
        parser.add_argument('--' + key, type=type(value), default=value)
    return parser.parse_args(sys.argv[sys.argv.index('--') + 1 :] if '--' in sys.argv else [])


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new('world')
    bpy.context.scene.world = world
    if not world.node_tree:
        world.use_nodes = True


def cycles(samples, threads=0, denoise=True):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = denoise
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = denoise
    if threads:
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = threads


def ortho_camera(width, x, y):
    scene = bpy.context.scene
    data = bpy.data.cameras.new('camera')
    data.type = 'ORTHO'
    data.ortho_scale = width
    camera = bpy.data.objects.new('camera', data)
    camera.location = (0, 0, 20)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.resolution_x = x
    scene.render.resolution_y = y
    scene.render.resolution_percentage = 100
    return camera


def sun_light(strength=1.0, refracted=False, angle=1.5):
    direction = SUN.copy()
    if refracted:
        direction.x /= 1.333
        direction.y /= 1.333
        direction.z = math.sqrt(1 - direction.x**2 - direction.y**2)
    data = bpy.data.lights.new('sun', 'SUN')
    data.energy = strength
    data.angle = math.radians(angle)
    ob = bpy.data.objects.new('sun', data)
    ob.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
    bpy.context.scene.collection.objects.link(ob)
    return ob


def render_exr(name):
    """Render in linear light. Return rows from top to bottom."""
    scene = bpy.context.scene
    path = os.path.join(TMP, name + '.exr')
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = 'Non-Color'
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(image.size[1], image.size[0], 4)[::-1].copy()
    bpy.data.images.remove(image)
    return pixels


def save(pixels, path, quality):
    """Save values from 0 to 1 as they are, without a colour transform."""
    h, w = pixels.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = pixels
    image = bpy.data.images.new('out', w, h)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(rgba[::-1].ravel())
    image.file_format = path.rsplit('.', 1)[1].upper()
    image.save(filepath=path, quality=quality)
    print('saved', path, os.path.getsize(path))


class Nodes:
    """A short way to write shader graphs."""

    def __init__(self, name):
        self.material = bpy.data.materials.new(name)
        if not self.material.node_tree:
            self.material.use_nodes = True
        self.tree = self.material.node_tree
        self.tree.nodes.clear()

    def new(self, kind, inputs=None, **settings):
        node = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set(node.inputs[key], value)
        return node

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def noise(self, vector, scale, detail, roughness, distortion=0):
        return self.new(
            'ShaderNodeTexNoise',
            {'Vector': vector, 'Scale': scale, 'Detail': detail, 'Roughness': roughness, 'Distortion': distortion},
        ).outputs[0]

    def math(self, operation, a, b=0.0):
        return self.new('ShaderNodeMath', {0: a, 1: b}, operation=operation).outputs[0]

    def ramp(self, fac, stops):
        node = self.new('ShaderNodeValToRGB', {0: fac})
        items = node.color_ramp.elements
        while len(items) < len(stops):
            items.new(0.5)
        for item, (position, colour) in zip(items, stops):
            item.position = position
            item.color = colour if isinstance(colour, tuple) else (colour, colour, colour, 1)
        return node.outputs[0]

    def mix(self, fac, a, b):
        node = self.new('ShaderNodeMix', data_type='RGBA')
        self.set(node.inputs[0], fac)
        self.set(node.inputs[6], a)
        self.set(node.inputs[7], b)
        return node.outputs[2]

    def scale(self, colour, amount):
        return self.new('ShaderNodeVectorMath', {0: colour, 'Scale': amount}, operation='SCALE').outputs[0]

    def bump(self, height, strength, distance):
        return self.new('ShaderNodeBump', {'Height': height, 'Strength': strength, 'Distance': distance}).outputs[0]

    def output(self, surface):
        self.new('ShaderNodeOutputMaterial', {'Surface': surface})

    def principled(self, colour, roughness, normal=None, transmission=0.0):
        inputs = {'Base Color': colour, 'Roughness': roughness, 'Specular IOR Level': 0.08}
        if normal:
            inputs['Normal'] = normal
        shader = self.new('ShaderNodeBsdfPrincipled', inputs).outputs[0]
        if transmission:
            through = self.new('ShaderNodeBsdfTranslucent', {'Color': colour}).outputs[0]
            shader = self.new('ShaderNodeMixShader', {0: transmission, 1: shader, 2: through}).outputs[0]
        self.output(shader)


def maple_leaf(name, curl=0.15, seed=0, detail=9):
    """A Japanese maple leaf: seven pointed lobes about one unit wide."""
    rng = random.Random(seed)
    lobes = [(-128, 0.34), (-86, 0.62), (-43, 0.86), (0, 1.0), (43, 0.88), (86, 0.6), (128, 0.32)]
    verts, faces = [(0, 0, 0)], []
    outline = []
    for i, (deg, size) in enumerate(lobes):
        angle = math.radians(deg + rng.uniform(-5, 5))
        size *= rng.uniform(0.9, 1.08) * 0.62
        along = Vector((math.sin(angle), math.cos(angle)))
        across = Vector((along.y, -along.x))
        width = size * 0.17
        for s in range(-detail, detail + 1):
            v = 1 - abs(s) / detail
            # Each lobe widens in the middle and ends in a fine point with small teeth.
            half = width * math.sin(math.pi * min(1, 0.16 + 0.84 * (1 - v)) ** 0.9) + 0.004
            half *= 1 + (0.18 if s % 2 else -0.05)
            outline.append(along * size * (0.2 + 0.8 * v) + across * (half if s > 0 else -half) * (0 if v == 1 else 1))
    for p in outline:
        r = p.length
        z = -curl * r * r * 1.6 + 0.06 * math.sin(p.x * 9 + seed) * r
        verts.append((p.x, p.y, z))
    count = len(outline)
    for i in range(count - 1):
        faces.append((0, i + 2, i + 1))
    base = len(verts)
    for s in range(5):
        v = s / 4
        z = 0.05 * math.sin(v * 2)
        verts += [(-0.008 + 0.05 * v * v, -0.42 * v, z), (0.008 + 0.05 * v * v, -0.42 * v, z)]
        if s:
            faces.append((base + 2 * s - 2, base + 2 * s - 1, base + 2 * s + 1, base + 2 * s))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh
