"""Build the koi mesh, bake its ambient occlusion and write koi.bin."""

import struct

import numpy as np

import koi_shape as shape
from koi_shape import PI

PARTS = ["body", "pectoral right", "pectoral left", "pelvic right", "pelvic left", "dorsal", "anal", "caudal"]
SEGMENTS = 48


class Soup:
    """Collect vertices and triangles from every part."""

    def __init__(self):
        self.pos, self.uv, self.nor, self.part, self.flex, self.tri = [], [], [], [], [], []
        self.count = 0

    def add(self, pos, uv, nor, part, flex, tri):
        n = len(pos)
        self.pos.append(pos)
        self.uv.append(uv)
        self.nor.append(nor)
        self.part.append(np.full(n, part))
        self.flex.append(np.broadcast_to(flex, n))
        self.tri.append(tri + self.count)
        self.count += n

    def arrays(self):
        join = np.concatenate
        return dict(
            pos=join(self.pos), uv=join(self.uv), nor=join(self.nor), part=join(self.part),
            flex=join(self.flex), tri=join(self.tri),
        )


def grid_triangles(rows, cols):
    i = np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None]
    i = i.ravel()
    quads = np.stack([i, i + 1, i + cols + 1, i, i + cols + 1, i + cols], -1)
    return quads.reshape(-1, 3)


def vertex_normals(pos, tri):
    """Weight by area. Weld equal positions so that seams stay smooth."""
    _, first = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
    first = first.ravel()
    p = pos[tri]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    total = np.zeros((first.max() + 1, 3))
    for k in range(3):
        np.add.at(total, first[tri[:, k]], face)
    n = total[first]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def drop_flat(pos, tri):
    p = pos[tri]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return tri[area > 2e-9]


def rings():
    """Place rings close together on the head and at the gill edge."""
    snout = np.linspace(0, 1, 13) ** 2 * 0.030
    face = np.linspace(0.030, 0.152, 23)[1:]
    g = shape.GILL
    gill = np.array([-0.0075, -0.0035, -0.0012, 0.0006, 0.0024, 0.0060, 0.0115]) + g
    trunk = np.linspace(0.186, 0.800, 48)
    end = np.array([0.8080, 0.8150, 0.8210, 0.8260, 0.8295, shape.BODY_END])
    return np.concatenate([snout, face, gill, trunk, end])


def add_body(soup):
    x0 = rings()
    phi = np.linspace(-PI, PI, SEGMENTS + 1)
    grid_x, grid_phi = np.meshgrid(x0, phi, indexing="ij")
    pos = shape.body(grid_x, grid_phi).reshape(-1, 3)
    uv = shape.to_uv("body", *shape.body_uv(grid_x, grid_phi)).reshape(-1, 2)
    # Rows run to the tail and columns run left, back, right.
    tri = drop_flat(pos, grid_triangles(len(x0), SEGMENTS + 1)[:, ::-1])
    nor = vertex_normals(pos, tri)
    nor[: SEGMENTS + 1] = [-1, 0, 0]
    soup.add(pos, uv, nor, 0, 0, tri)
    return pos, tri


def add_eyes(soup):
    """Each eye is a shallow ball. The clear cornea bulges over the pupil."""
    out = shape.surface_normal(shape.EYE_X, shape.EYE_PHI)
    skin = shape.skin(shape.EYE_X, shape.EYE_PHI)
    # The gaze points outward, a little forward and a little up.
    look = out + np.array([-0.10, 0, 0.05])
    look /= np.linalg.norm(look)
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    radius = shape.EYE_R
    center = skin - look * (radius - 0.0031)
    polar = np.radians([0, 11, 22, 33, 44, 55, 67, 80])
    turn = np.linspace(0, 2 * PI, 17)
    p, t = np.meshgrid(polar, turn, indexing="ij")
    bulge = radius * (1 + 0.07 * np.exp(-((p / 0.55) ** 2)))
    side = np.sin(p)
    local = np.stack([side * np.cos(t), side * np.sin(t), np.cos(p)], -1)
    direction = local[..., :1] * right + local[..., 1:2] * up + local[..., 2:] * look
    pos = (center + bulge[..., None] * direction).reshape(-1, 3)
    nor = direction.reshape(-1, 3)
    reach = p / polar[-1] * 0.49
    uv = shape.to_uv("eye", 0.5 + reach * np.cos(t), 0.5 - reach * np.sin(t)).reshape(-1, 2)
    tri = drop_flat(pos, grid_triangles(len(polar), len(turn)))
    if np.sum(np.cross(pos[tri[5, 1]] - pos[tri[5, 0]], pos[tri[5, 2]] - pos[tri[5, 0]]) * nor[tri[5, 0]]) < 0:
        tri = tri[:, ::-1]
    flip = np.array([1, -1, 1])
    soup.add(pos, uv, nor, 0, 0, tri)
    soup.add(pos * flip, uv, nor * flip, 0, 0, tri[:, ::-1])


def add_barbels(soup):
    """Two pairs: long ones at the mouth corners and short ones on the lip."""
    specs = [
        # x, angle, first direction, last direction, length, radius
        (0.0170, np.radians(103), (0.10, 0.96, -0.40), (0.88, 0.42, -0.52), 0.031, 0.00160),
        (0.0095, np.radians(76), (-0.20, 0.94, -0.28), (0.55, 0.72, -0.60), 0.016, 0.00115),
    ]
    sides, steps = 6, 7
    for x, phi, start, end, length, radius in specs:
        s = np.linspace(0, 1, steps)
        d = shape.mix(np.array(start), np.array(end), shape.smooth(0, 1, s)[:, None])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        root = shape.skin(x, phi) - shape.surface_normal(x, phi) * 0.0025
        line = root + np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2, 0)]) * length / (steps - 1)
        across = np.cross(d, [0, 0, 1.0])
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        above = np.cross(across, d)
        t = np.linspace(0, 2 * PI, sides + 1)
        thick = radius * (1 - 0.72 * s**1.3) * np.where(s > 0.99, 0.35, 1)
        nor = across[:, None] * np.cos(t)[None, :, None] + above[:, None] * np.sin(t)[None, :, None]
        pos = (line[:, None] + nor * thick[:, None, None]).reshape(-1, 3)
        nor = nor.reshape(-1, 3)
        uv = shape.to_uv("barbel", *np.meshgrid(s, np.linspace(0.05, 0.95, sides + 1), indexing="ij")).reshape(-1, 2)
        tri = grid_triangles(steps, sides + 1)
        a, b, c = pos[tri[0]]
        if np.dot(np.cross(b - a, c - a), nor[tri[0, 0]]) < 0:
            tri = tri[:, ::-1]
        flip = np.array([1, -1, 1])
        soup.add(pos, uv, nor, 0, 0, tri)
        soup.add(pos * flip, uv, nor * flip, 0, 0, tri[:, ::-1])


def add_fin(soup, fin, part, mirrored=False):
    """Fins are single sheets. The front face of a level fin points up."""
    # Close columns near both side edges keep the outline round.
    t = np.linspace(0, 1, fin.nf)
    f = t - 0.55 * np.sin(2 * PI * t) / (2 * PI) if fin.name != "dorsal" else t**1.12
    g = np.linspace(0, 1, fin.ng) ** 0.92
    grid_f, grid_g = np.meshgrid(f, g, indexing="ij")
    pos = fin.points(grid_f, grid_g).reshape(-1, 3)
    uv = shape.to_uv(fin.name, grid_f, grid_g).reshape(-1, 2)
    tri = grid_triangles(fin.nf, fin.ng)
    nor = vertex_normals(pos, tri)
    # The front face is the one that the camera sees from above.
    if nor[:, 2].mean() < 0:
        tri, nor = tri[:, ::-1], -nor
    if mirrored:
        flip = np.array([1, -1, 1])
        pos, nor, tri = pos * flip, nor * flip, tri[:, ::-1]
    soup.add(pos, uv, nor, part, np.round(grid_g.ravel() * 255), tri)


def build():
    soup = Soup()
    body_pos, body_tri = add_body(soup)
    add_eyes(soup)
    add_barbels(soup)
    fins = shape.fins()
    hinges = np.zeros((8, 6), np.float32)

    def put(name, part, mirrored=False):
        fin, hinge, axis = fins[name]
        # Mirror the hinge point, and mirror the axis as a rotation.
        hinge = hinge * [1, -1 if mirrored else 1, 1]
        axis = axis * ([-1, 1, -1] if mirrored else [1, 1, 1])
        hinges[part] = [*hinge, *axis]
        add_fin(soup, fin, part, mirrored)

    put("anal", 6)
    put("pelvic", 3)
    put("pelvic", 4, True)
    put("caudal", 7)
    put("pectoral", 1)
    put("pectoral", 2, True)
    put("dorsal", 5)
    mesh = soup.arrays()
    # Drop pole vertices that no triangle uses.
    used, tri = np.unique(mesh["tri"], return_inverse=True)
    mesh["tri"] = tri.reshape(-1, 3)
    for key in ("pos", "uv", "nor", "part", "flex"):
        mesh[key] = mesh[key][used]
    mesh["hinge"] = hinges
    mesh["body"] = (body_pos, body_tri)
    return mesh


def bake_occlusion(mesh, rays=96, reach=0.16):
    """Cast rays from every vertex. A fin lets most of the light through."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    pos, tri, part = mesh["pos"], mesh["tri"], mesh["part"]
    solid = part[tri[:, 0]] == 0
    trees = [
        (BVHTree.FromPolygons(pos.tolist(), tri[solid].tolist()), 1.0),
        (BVHTree.FromPolygons(pos.tolist(), tri[~solid].tolist()), 0.35),
    ]
    i = np.arange(rays) + 0.5
    z = 1 - 2 * i / rays
    spin = i * PI * (1 + 5**0.5)
    sphere = np.stack([np.sqrt(1 - z * z) * np.cos(spin), np.sqrt(1 - z * z) * np.sin(spin), z], -1)
    result = np.ones(len(pos))
    for v in range(len(pos)):
        n = mesh["nor"][v].copy()
        origin = pos[v]
        if part[v]:
            # Light reaches both faces of a fin. Skip the root inside the body.
            cos = np.abs(sphere @ n)
        else:
            cos = sphere @ n
        lost = total = 0.0
        start = Vector(origin + n * 6e-4)
        for d, c in zip(sphere, cos):
            if c <= 0.05:
                continue
            total += c
            for tree, weight in trees:
                if part[v] and weight < 1:
                    continue
                hit = tree.ray_cast(start, Vector(d), reach)
                if hit[0] is not None:
                    lost += c * weight * (1 - hit[3] / reach) ** 0.7
                    break
        result[v] = 1 - lost / max(total, 1e-6)
    mesh["ao"] = np.clip(result, 0, 1)
    # Welded vertices share one value.
    _, first = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
    first = first.ravel()
    low = np.ones(first.max() + 1)
    np.minimum.at(low, first, mesh["ao"])
    mesh["ao"] = low[first]


def write(mesh, path):
    pos = mesh["pos"].copy()
    count = len(pos)
    assert count <= 9000, count
    assert np.isfinite(pos).all() and np.abs(pos).max() <= 1.0, np.abs(pos).max()
    record = np.zeros(count, dtype=[("pos", "<i2", 3), ("part", "u1"), ("flex", "u1"), ("nor", "i1", 3), ("ao", "u1"), ("uv", "<u2", 2)])
    assert record.itemsize == 16
    record["pos"] = np.round(pos * 32767)
    record["part"] = mesh["part"]
    record["flex"] = mesh["flex"]
    record["nor"] = np.round(mesh["nor"] * 127)
    record["ao"] = np.round(mesh["ao"] * 255)
    record["uv"] = np.round(np.clip(mesh["uv"], 0, 1) * 65535)
    index = mesh["tri"].astype("<u2").ravel()
    with open(path, "wb") as out:
        out.write(struct.pack("<4I", 0x31494F4B, count, len(index), 8))
        out.write(mesh["hinge"].astype("<f4").tobytes())
        out.write(record.tobytes())
        out.write(index.tobytes())
    return count, len(index)
