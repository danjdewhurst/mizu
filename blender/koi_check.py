"""Import the shipped koi.bin and textures, check them and render the fish.

blender -b --factory-startup -P blender/koi_check.py -- OUT_DIR
    [--fish kohaku,ogon,sanke,tancho] [--view top,side,head,tail] [--size 900]
    [--samples 48] [--clay] [--ao] [--straight] [--flap DEGREES] [--ortho-scale 1.1]
"""

import argparse
import math
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "public", "art")
RELIEF_RANGE = 0.0022


def load(path):
    data = open(path, "rb").read()
    magic, vertices, indices, parts = struct.unpack_from("<4I", data)
    assert magic == 0x31494F4B and parts == 8
    hinge = np.frombuffer(data, "<f4", 48, 16).reshape(8, 6)
    kind = np.dtype([("pos", "<i2", 3), ("part", "u1"), ("flex", "u1"), ("nor", "i1", 3), ("ao", "u1"), ("uv", "<u2", 2)])
    vertex = np.frombuffer(data, kind, vertices, 16 + 192)
    start = 16 + 192 + vertices * 16
    index = np.frombuffer(data, "<u2", indices, start).reshape(-1, 3)
    assert len(data) == start + indices * 2, "file size"
    return hinge, vertex, index


def check(hinge, vertex, index):
    pos = vertex["pos"] / 32767.0
    part = vertex["part"]
    assert np.isfinite(hinge).all() and index.max() < len(vertex) <= 9000
    assert len(np.unique(index)) == len(vertex), "unused vertices"
    order = [int(p) for p in part[index[:, 0]]]
    runs = [p for i, p in enumerate(order) if i == 0 or p != order[i - 1]]
    assert runs == [0, 6, 3, 4, 7, 1, 2, 5], runs
    print("extent", pos.min(0).round(4), pos.max(0).round(4))
    p = pos[index]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal = vertex["nor"][index].astype(float).mean(1)
    agree = (face * normal).sum(1) > 0
    print("faces that agree with their normals", agree.mean().round(5))
    body = (part[index[:, 0]] == 0) & (index < 4000).all(1)
    q, n = p[body].mean(1), face[body]
    axis = np.interp(q[:, 0], [0, 0.05, 1], [-0.013, -0.004, 0])
    out = n[:, 1] * q[:, 1] + n[:, 2] * (q[:, 2] - axis)
    print("body faces that point outward", ((out > 0) | (q[:, 0] < 0.02) | (q[:, 0] > 0.8)).mean().round(5))
    for k in range(1, 8):
        a = hinge[k]
        fin = pos[part == k]
        tip = fin[vertex["flex"][part == k] == 255].mean(0)
        move = np.cross(a[3:], tip - a[:3])
        print("part", k, "vertices", len(fin), "hinge", a[:3].round(3), "axis", a[3:].round(3), "tip moves", (move / np.linalg.norm(move)).round(2))
        assert abs(np.linalg.norm(a[3:]) - 1) < 1e-5
        if k in (1, 2, 3, 4):
            assert move[2] > 0 and move[0] < 0, "hinge sign"


def rotate(points, hinge, degrees):
    turn = Matrix.Rotation(math.radians(degrees), 3, Vector(hinge[3:].tolist()))
    return (points - hinge[:3]) @ np.array(turn).T + hinge[:3]


def bend(pos):
    """Wrap the straight fish around a gentle S, as the shader does."""
    s = np.linspace(-0.1, 1.1, 1201)
    heading = 0.30 * np.sin(2 * np.pi * (s * 0.92 - 0.22)) * (0.25 + 0.95 * np.clip(s, 0, 1.1))
    cx = np.concatenate([[0], np.cumsum(np.cos(heading[1:]) * np.diff(s))])
    cy = np.concatenate([[0], np.cumsum(np.sin(heading[1:]) * np.diff(s))])
    at = lambda t: np.interp(pos[:, 0], s, t)
    h = at(heading)
    out = np.stack([at(cx) - np.sin(h) * pos[:, 1], at(cy) + np.cos(h) * pos[:, 1], pos[:, 2]], 1)
    middle = (out.min(0) + out.max(0)) / 2
    return out - [middle[0], middle[1], 0]


def image(name, color):
    made = bpy.data.images.load(os.path.join(ART, name))
    made.alpha_mode = "CHANNEL_PACKED"
    if not color:
        made.colorspace_settings.name = "Non-Color"
    return made


def material(fish, clay, fin):
    m = bpy.data.materials.new(fish + (" fin" if fin else ""))
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    out = nodes["Material Output"]
    shader.inputs["Roughness"].default_value = 0.42
    if clay == "ao":
        # Show the baked occlusion alone.
        shade = nodes.new("ShaderNodeVertexColor")
        shade.layer_name = "ao"
        glow = nodes.new("ShaderNodeEmission")
        links.new(shade.outputs["Color"], glow.inputs["Color"])
        links.new(glow.outputs[0], out.inputs["Surface"])
        return m
    if clay:
        shader.inputs["Base Color"].default_value = (0.55, 0.53, 0.5, 1)
        return m
    color = nodes.new("ShaderNodeTexImage")
    color.image = bpy.data.images.get(f"koi-{fish}.webp") or image(f"koi-{fish}.webp", True)
    relief = nodes.new("ShaderNodeTexImage")
    relief.image = bpy.data.images.get("koi-detail.webp") or image("koi-detail.webp", False)
    raised = nodes.new("ShaderNodeBump")
    raised.inputs["Distance"].default_value = RELIEF_RANGE
    raised.inputs["Strength"].default_value = 1
    links.new(relief.outputs["Color"], raised.inputs["Height"])
    links.new(raised.outputs["Normal"], shader.inputs["Normal"])
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Metallic"].default_value = 0.35 if fish == "ogon" and not fin else 0
    if not fin:
        shader.inputs["Subsurface Weight"].default_value = 0.25
        shader.inputs["Subsurface Radius"].default_value = (1.0, 0.45, 0.3)
        shader.inputs["Subsurface Scale"].default_value = 0.006
        return m
    through = nodes.new("ShaderNodeBsdfTranslucent")
    links.new(color.outputs["Color"], through.inputs["Color"])
    sheet = nodes.new("ShaderNodeMixShader")
    sheet.inputs[0].default_value = 0.4
    links.new(shader.outputs[0], sheet.inputs[1])
    links.new(through.outputs[0], sheet.inputs[2])
    clear = nodes.new("ShaderNodeBsdfTransparent")
    cover = nodes.new("ShaderNodeMixShader")
    links.new(color.outputs["Alpha"], cover.inputs[0])
    links.new(clear.outputs[0], cover.inputs[1])
    links.new(sheet.outputs[0], cover.inputs[2])
    links.new(cover.outputs[0], out.inputs["Surface"])
    return m


def build(pos, vertex, index, materials):
    mesh = bpy.data.meshes.new("koi")
    mesh.from_pydata(pos.tolist(), [], index.tolist())
    uv = vertex["uv"] / 65535.0
    layer = mesh.uv_layers.new()
    loops = np.zeros(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    flat = np.stack([uv[loops, 0], 1 - uv[loops, 1]], 1).astype(np.float32)
    layer.data.foreach_set("uv", flat.ravel())
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", (vertex["part"][index[:, 0]] > 0).astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(index), bool))
    shade = mesh.color_attributes.new("ao", "FLOAT_COLOR", "CORNER")
    grey = np.repeat((vertex["ao"][loops] / 255.0)[:, None], 4, 1).astype(np.float32)
    shade.data.foreach_set("color", grey.ravel())
    mesh.update()
    # Weld the seams for shading only. The UV layer lives on the loops.
    import bmesh

    b = bmesh.new()
    b.from_mesh(mesh)
    bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-6)
    b.to_mesh(mesh)
    b.free()
    made = bpy.data.objects.new("koi", mesh)
    bpy.context.collection.objects.link(made)
    return made


def stage(size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.transparent_max_bounces = 16
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.50, 0.66, 0.86, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.4
    sun.data.angle = 0.03
    sun.data.color = (1, 0.95, 0.86)
    sun.rotation_euler = (math.radians(32), math.radians(-24), 0)
    bpy.context.collection.objects.link(sun)
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -0.42))
    floor = bpy.data.materials.new("floor")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.026, 0.042, 0.034, 1)
    floor.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    bpy.context.object.data.materials.append(floor)
    return scene


def aim(scene, view, size, scale):
    data = bpy.data.cameras.new(view)
    camera = bpy.data.objects.new(view, data)
    bpy.context.collection.objects.link(camera)
    data.type = "ORTHO"
    # The head points up in the views from above.
    spots = {
        "top": ((0, 0, 0), (0, 0, 3), 1.08, (0.52, 1)),
        "head": ((-0.36, 0.0, 0), (0, 0, 3), 0.36, (1, 1)),
        "mid": ((-0.02, 0.0, 0), (0, 0, 3), 0.40, (1, 1)),
        "tail": ((0.36, 0.0, 0), (0, 0, 3), 0.36, (1, 1)),
        "side": ((0, 0, 0), (-0.45, 2.0, 2.0), 1.12, (1, 0.55)),
        "face": ((-0.38, 0.03, 0), (-1.3, 1.5, 1.2), 0.34, (1, 0.8)),
        "nose": ((-0.44, 0, 0), (-1.6, 0.5, 0.9), 0.20, (1, 1)),
        "profile": ((0, 0, 0), (0, 3, 0.0), 1.06, (1, 0.4)),
    }
    target, offset, width, shape = spots[view]
    camera.location = Vector(target) + Vector(offset)
    if offset[:2] == (0, 0):
        camera.rotation_euler = (0, 0, math.radians(90))
    else:
        camera.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
    data.ortho_scale = scale or width
    scene.render.resolution_x = int(size * shape[0])
    scene.render.resolution_y = int(size * shape[1])
    scene.camera = camera


def main():
    args = argparse.ArgumentParser()
    args.add_argument("out")
    args.add_argument("--fish", default="kohaku,ogon,sanke,tancho")
    args.add_argument("--view", default="top,side")
    args.add_argument("--size", type=int, default=900)
    args.add_argument("--samples", type=int, default=48)
    args.add_argument("--ortho-scale", type=float, default=0)
    args.add_argument("--flap", type=float, default=0)
    args.add_argument("--clay", action="store_true")
    args.add_argument("--ao", action="store_true")
    args.add_argument("--straight", action="store_true")
    args = args.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    os.makedirs(args.out, exist_ok=True)
    hinge, vertex, index = load(os.path.join(ART, "koi.bin"))
    check(hinge, vertex, index)
    pos = vertex["pos"] / 32767.0
    for k in range(1, 5):
        mask = vertex["part"] == k
        pos[mask] = rotate(pos[mask], hinge[k], args.flap)
    pos = pos - [0.5, 0, 0] if args.straight else bend(pos)
    look = "ao" if args.ao else args.clay
    for fish in args.fish.split(","):
        scene = stage(args.size, args.samples)
        build(pos, vertex, index, [material(fish, look, fin) for fin in (False, True)])
        for view in args.view.split(","):
            aim(scene, view, args.size, args.ortho_scale)
            scene.render.filepath = os.path.join(args.out, f"{'ao' if args.ao else 'clay' if args.clay else fish}-{view}.png")
            bpy.ops.render.render(write_still=True)


main()
