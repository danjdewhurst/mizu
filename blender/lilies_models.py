"""Geometry for the water lilies. Numpy only. Units are centimetres.

Each builder returns parts. A part has points, quads and colour data per point.
"""

import numpy as np

from lilies_textures import mix, rgb, ring_noise, ss, to_linear


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def grid_quads(a, b, wrap=False):
    """Quads for an a by b point grid."""
    i = np.arange(a - 1)[:, None]
    j = np.arange(b if wrap else b - 1)[None]
    k = (j + 1) % b
    return np.stack([i * b + j, i * b + k, (i + 1) * b + k, (i + 1) * b + j], -1).reshape(-1, 4)


def spline(xs, ys, x):
    """Smooth monotone curve through a few points."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.empty_like(ys)
    m[1:-1] = np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / (d[1:] + d[:-1] + 1e-12), 0)
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(h) - 1)
    t = (x - xs[i]) / h[i]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1])


def join(parts):
    """Join parts into one."""
    out, n = {}, 0
    quads = []
    for p in parts:
        quads.append(p['quads'] + n)
        n += len(p['co'])
    out['quads'] = np.concatenate(quads)
    for k in parts[0]:
        if k != 'quads':
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def turn(p, angle, lean=0.0, lean_dir=0.0, move=(0, 0, 0)):
    """Turn a part about Z, then lean it toward a direction."""
    c, s = np.cos(angle), np.sin(angle)
    m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if lean:
        ax = np.array([-np.sin(lean_dir), np.cos(lean_dir), 0])
        k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        m = (np.eye(3) + np.sin(lean) * k + (1 - np.cos(lean)) * k @ k) @ m
    p = dict(p)
    p['co'] = p['co'] @ m.T + np.asarray(move, float)
    return p


PETAL_WIDTH = ([0, .12, .3, .48, .62, .76, .87, .94, .98, 1], [.34, .47, .79, .98, .97, .79, .52, .29, .12, .01])
NARROW_WIDTH = ([0, .12, .3, .48, .62, .76, .87, .94, .98, 1], [.44, .55, .80, .97, .98, .80, .53, .30, .13, .01])


def petal(r, length, width, elev, tones, cup=0.75, tip=0.0, root=(0.5, 0.5), azimuth=0.0, side=0.0, twist=0.0,
          wavy=0.05, age=0.1, profile=PETAL_WIDTH, nu=84, nv=57, curve=1.0):
    """One cupped petal. The hollow side faces the axis of the flower."""
    u = 1 - (1 - np.linspace(0, 1, nu)) ** 1.25
    v = np.sin(np.linspace(-1, 1, nv) * np.pi / 2 * 0.86) / np.sin(np.pi / 2 * 0.86)
    e = np.radians(elev[0] + (elev[1] - elev[0]) * u ** curve + tip * ss(0.62, 1.0, u) * 1.0)
    h = side * (u - 0.2) ** 2 * 1.4
    t = np.stack([np.cos(e) * np.cos(h), np.cos(e) * np.sin(h), np.sin(e)], -1)
    du = np.gradient(u)[:, None] * length
    mid = np.cumsum(t * du, 0)
    mid -= mid[0]
    s = unit(np.cross(np.array([0, 0, 1.0]), t))
    n = np.cross(t, s)
    tw = (twist * u ** 1.4)[:, None]
    s, n = s * np.cos(tw) + n * np.sin(tw), n * np.cos(tw) - s * np.sin(tw)

    U, V = np.meshgrid(u, v, indexing='ij')
    ph = r.uniform(0, 2 * np.pi, 12)
    skew = 0.05 * r.normal()
    half = width / 2 * spline(*profile, u)[:, None]
    half = half * (1 + 0.035 * np.sin(5 * U + ph[0] + 2 * np.sign(V)) * ss(0, .3, U) + 0.012 * np.sin(17 * U + ph[1] + np.sign(V)))
    half = half * (1 + skew * np.sign(V) * U)
    b = np.maximum(cup * (0.72 + 0.65 * (1 - U) ** 2 + 0.15 * ss(0.7, 1, U)) * (1 + 0.15 * np.sign(V) * np.sin(ph[2])), 0.02)
    x = half * np.sin(V * b) / b
    z = half * (1 - np.cos(V * b)) / b
    # Veins run along the petal and draw together at both ends.
    wander = V + 0.018 * np.sin(6 * U + ph[3] + 4 * V) + 0.012 * np.sin(13 * U + ph[4] - 7 * V)
    count = r.uniform(7.2, 9.0)
    vein = 0.5 + 0.5 * np.cos(2 * np.pi * wander * count / 2 + ph[5])
    vein = vein ** 5
    fork = (0.5 + 0.5 * np.cos(2 * np.pi * wander * count + 2 * ph[5] + np.pi)) ** 6 * ss(0.25, 0.6, U)
    lines = np.clip(vein + 0.5 * fork, 0, 1)
    z = z - 0.014 * width * np.exp(-(V / 0.10) ** 2) * (1 - 0.6 * U) - 0.010 * lines * ss(0, .1, U) * (1 - 0.6 * ss(.7, 1, U))
    z = z + wavy * np.abs(V) ** 3 * np.sin(2 * np.pi * U * r.uniform(1.1, 2.1) + ph[6] + 1.6 * np.sign(V)) * ss(0.1, 0.5, U)
    # Soft dents break the clean curve.
    dent = (np.sin(4.1 * U + 2.3 * V + ph[7]) * np.sin(3.3 * V - 5.2 * U + ph[8]) + 0.5 * np.sin(9 * U + 5 * V + ph[9]) * np.sin(7 * V + ph[10]))
    z = z + 0.028 * dent * ss(0.05, 0.4, U)
    co = mid[:, None] + s[:, None] * x[..., None] + n[:, None] * z[..., None]

    # Colour runs from the base to the tip.
    base, body, end = (to_linear(rgb(c)) for c in tones[:3])
    g = np.clip(U + 0.05 * np.sin(3 * V + ph[11]) + 0.06 * (np.abs(V) ** 2) + 0.03 * lines, 0, 1)
    col = mix(base, body, ss(0.0, 0.55, g))
    col = mix(col, end, ss(0.40, 1.0, g))
    speck = np.sin(61 * U + 9 * np.sin(7 * V + ph[4])) * np.sin(37 * V + 8 * np.sin(5 * U + ph[8]))
    col = col * (1 + 0.018 * speck - (0.26 * (1 - 0.45 * U)) * lines)[..., None] * (1 + 0.035 * dent)[..., None]
    deep = np.array([1.0, 0.86, 0.90]) if tones[3] else np.array([1.0, 0.985, 0.95])
    col = col * (1 - (1 - deep) * (0.65 * lines * (1 - 0.6 * U))[..., None])
    if age > 0:
        rim = ss(0.10, 0.0, (1 - np.abs(V)) * half + 0.35 * (1 - U) - 0.06 * age + 0.02 * np.sin(31 * V + ph[0]))
        worn = np.clip(rim * age * 1.6, 0, 0.75)
        col = mix(col, to_linear(rgb('#a47a4a')), worn)
        for _ in range(r.poisson(2.2 * age)):
            q = np.hypot((U - r.uniform(.3, .95)) * length, (V - r.uniform(-.8, .8)) * half) / (0.03 + 0.05 * r.random())
            col = mix(col, to_linear(rgb('#9a6f4c')), 0.6 * ss(1.3, 0.5, q))
    # The base is thick. It lets less light through.
    thin = np.clip(0.26 + 0.74 * ss(0.0, 0.5, U), 0, 1) * (1 - 0.25 * lines)
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    co[..., 0] += root[0]
    co = np.stack([co[..., 0] * ca - co[..., 1] * sa, co[..., 0] * sa + co[..., 1] * ca, co[..., 2] + root[1]], -1)
    return dict(co=co.reshape(-1, 3), quads=grid_quads(nu, nv), col=col.reshape(-1, 3), thin=thin.reshape(-1))


def stamen(r, root, azimuth, length, start, end, width, petal_like=0.0):
    """A flat filament with a two-part anther. It curls inward."""
    nu, nv = 26, 10
    u = np.linspace(0, 1, nu)
    e = np.radians(start + (end - start) * (0.25 * u + 0.75 * u ** 2.8))
    h = r.normal(0, 0.28) * u + r.normal(0, 0.10)
    t = np.stack([np.cos(e) * np.cos(h), np.cos(e) * np.sin(h), np.sin(e)], -1)
    mid = np.cumsum(t, 0) * length / nu
    s = unit(np.stack([-np.sin(h), np.cos(h), 0 * h], -1))
    n = np.cross(t, s)
    tw = (r.normal(0, 0.35) * u)[:, None]
    s, n = s * np.cos(tw) + n * np.sin(tw), n * np.cos(tw) - s * np.sin(tw)
    split = r.uniform(0.40, 0.52) + 0.12 * petal_like
    anther = ss(split - 0.03, split + 0.05, u)
    wide = width * (mix(1.15 + 1.5 * petal_like, 0.72 + 0.7 * petal_like, ss(0, split, u)) * (1 - anther) + anther * (0.80 + 0.3 * petal_like))
    wide = wide * spline([0, .72, .9, 1], [1, .92, .52, .08], u) * (1 + 0.05 * np.sin(40 * u + r.uniform(0, 6)) * anther)
    thick = mix(0.028, 0.055, anther) * spline([0, .85, 1], [1, .9, .2], u)
    p = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    P, W = np.meshgrid(p, wide, indexing='xy')
    T = np.repeat(thick[:, None], nv, 1)
    # Two pollen sacs leave a groove down the middle.
    groove = 1 - 0.6 * anther[:, None] * np.abs(np.sin(P)) ** 6
    co = mid[:, None] + s[:, None] * (np.cos(P) * W / 2)[..., None] + n[:, None] * (np.sin(P) * T * groove)[..., None]
    lift = to_linear(rgb('#f3d874'))
    gold = to_linear(rgb('#f2bc33')) * r.uniform(0.80, 1.12) * np.array([1, r.uniform(0.88, 1.06), 1])
    col = mix(np.broadcast_to(lift, co.shape), gold, np.repeat(anther[:, None], nv, 1))
    col = col * (1 - 0.35 * anther[:, None] * np.abs(np.sin(P)) ** 8)[..., None]
    col = mix(col, to_linear(rgb('#f3dc90')), np.repeat(0.6 * ss(0.93, 1, u)[:, None], nv, 1))
    col = col * mix(0.72, 1.0, ss(0, 0.4, u))[:, None, None]
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    co[..., 0] += root[0]
    co = np.stack([co[..., 0] * ca - co[..., 1] * sa, co[..., 0] * sa + co[..., 1] * ca, co[..., 2] + root[1]], -1)
    return dict(co=co.reshape(-1, 3), quads=grid_quads(nu, nv, True), col=col.reshape(-1, 3), thin=np.full(nu * nv, 0.5))


def disc(radius, z):
    """The seed cup in the middle of the flower."""
    nr, na = 22, 90
    q = np.linspace(0.001, 1, nr)[:, None]
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)[None]
    h = 0.30 * q ** 2 + 0.05 * np.cos(17 * a) * ss(0.15, 0.6, q) + 0.22 * np.exp(-(q / 0.16) ** 2)
    co = np.stack([radius * q * np.cos(a), radius * q * np.sin(a), z + h + 0 * a], -1)
    col = mix(to_linear(rgb('#b9a03a')), to_linear(rgb('#dcb63e')), np.broadcast_to(0.5 + 0.5 * np.cos(17 * a), co.shape[:2]))
    return dict(co=co.reshape(-1, 3), quads=grid_quads(nr, na, True), col=col.reshape(-1, 3), thin=np.full(nr * na, 0.3))


PINK = dict(outer=('#dd86a4', '#eab4c5', '#f5dfe3', True), inner=('#cf5f8a', '#e391ae', '#f0c6d2', True),
            sepal=('#789455', '#8ba264', '#93935c', False))
WHITE = dict(outer=('#dda3a8', '#f0d9cf', '#f2dcd4', False), inner=('#ebc4b8', '#f4e4d2', '#f6e9da', False),
             sepal=('#83995a', '#a3b27c', '#a3a070', False))


def flower(seed, size, tones, opening=1.0, age=0.12):
    """A water lily. Size is the width in cm when it is fully open."""
    r = np.random.default_rng(seed)
    shut = 1 - opening
    k = size / 13.0
    parts, gold = [], []
    turn0 = r.uniform(0, 6.28)

    def whorl(n, phase, length, width, elev, root, cup, palette, spread=1.0, curve=1.0, profile=PETAL_WIDTH, tip=8, old=age):
        for i in range(n):
            az = turn0 + phase + 2 * np.pi * i / n + r.normal(0, 0.085) * spread
            e0 = elev[0] + r.normal(0, 3.2) + shut * (62 - 0.45 * elev[0])
            e1 = elev[1] + r.normal(0, 5.0) + shut * (56 - 0.35 * elev[1])
            tones_i = [palette[0], palette[1], palette[2], palette[3]]
            p = petal(r, k * length * r.normal(1, 0.045), k * width * r.normal(1, 0.05), (e0, e1), tones_i,
                      cup=cup * r.normal(1, 0.13), tip=tip + r.normal(0, 9), root=(root[0] * k, root[1] * k + r.normal(0, 0.03)),
                      azimuth=az, side=r.normal(0, 0.17), twist=r.normal(0, 0.09), wavy=r.uniform(0.02, 0.075),
                      age=max(0, old * r.uniform(0.0, 2.2)), curve=curve, profile=profile)
            warm = np.array([1 + r.normal(0, .015), 1 + r.normal(0, .022), 1 + r.normal(0, .02)]) * r.normal(0.985, 0.022)
            p['col'] = np.clip(p['col'] * warm, 0, 0.93)
            parts.append(p)

    o, n = tones['outer'], tones['inner']
    m = tuple([_blend(a, b, 0.45) for a, b in zip(o[:3], n[:3])]) + (o[3],)
    whorl(4, 0.35, 5.75, 2.1, (3, 2), (0.80, 0.30), 0.60, tones['sepal'], 1.2, tip=2, old=age * 2)
    whorl(8, 0.0, 5.80, 2.40, (9, 12), (0.80, 0.46), 0.50, o, tip=8)
    whorl(8, np.pi / 8, 5.25, 2.20, (21, 27), (0.88, 0.62), 0.62, o, tip=9)
    whorl(8, 0.15, 4.45, 1.80, (32, 41), (0.98, 0.76), 0.76, m, 1.3, tip=9, profile=NARROW_WIDTH)
    whorl(6, 0.55, 3.45, 1.32, (40, 54), (1.08, 0.86), 0.95, n, 2.0, tip=8, profile=NARROW_WIDTH)

    # Outer stamens are broad and lean out. Inner stamens are slim and curl in.
    rows = [(19, 1.08, 2.00, 36, 88, 0.23, 0.50), (27, 1.02, 1.95, 46, 104, 0.165, 0.18), (34, 0.92, 1.85, 54, 122, 0.135, 0.0),
            (36, 0.80, 1.62, 62, 136, 0.120, 0.0), (32, 0.66, 1.36, 70, 148, 0.110, 0.0), (22, 0.52, 1.05, 78, 155, 0.100, 0.0)]
    for j, (count, rad, length, a, b, w, flat) in enumerate(rows):
        for i in range(count):
            az = 2 * np.pi * (i + 0.5 * (j % 2)) / count + r.normal(0, 0.10)
            gold.append(stamen(r, (rad * k * r.normal(1, 0.05), (1.02 + 0.03 * j) * k), az, k * length * r.normal(1, 0.10),
                               a + r.normal(0, 7) + 14 * shut, b + r.normal(0, 15) + 8 * shut, k * w * r.normal(1, 0.12), flat))
    gold.append(disc(0.72 * k, 1.05 * k))
    return join(parts), join(gold)


def _blend(a, b, t):
    c = mix(rgb(a), rgb(b), t)
    return '#' + ''.join('%02x' % int(round(255 * v)) for v in c)


def bud(seed, length, width, tones):
    """A closed bud along +X. Its base is at the origin."""
    r = np.random.default_rng(seed)

    def scale_leaf(az, span, reach, off, colours, green):
        nu, nv = 80, 41
        U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij')
        ax = U * reach
        body = spline([0, .06, .2, .42, .65, .85, .95, 1], [.22, .48, .80, 1, .88, .50, .23, .03], np.clip(ax, 0, 1).ravel()).reshape(ax.shape)
        w = spline([0, .15, .45, .7, .88, .97, 1], [.75, .95, 1, .84, .52, .22, .02], U.ravel()).reshape(U.shape)
        ph = r.uniform(0, 6.28, 6)
        a = az + V * span * w + 0.10 * np.sin(2.6 * U + ph[0]) * U
        vein = (0.5 + 0.5 * np.cos(V * 26 + 1.2 * np.sin(3 * U + ph[1]))) ** 3
        rad = width / 2 * body * (1 + off + 0.030 * V * (0.4 + U) - 0.012 * vein * (1 - U) + 0.02 * np.sin(4 * U + 3 * V + ph[2]))
        rad = rad + 0.02 * np.abs(V) ** 4 * np.sin(9 * U + ph[3])
        co = np.stack([ax * length, rad * np.cos(a), rad * np.sin(a)], -1)
        g = np.clip(U + 0.12 * V ** 2 + 0.05 * np.sin(5 * V + ph[4]), 0, 1)
        c0, c1, c2 = (to_linear(rgb(c)) for c in colours)
        col = mix(mix(c0, c1, ss(0, 0.6, g)), c2, ss(0.5, 1.0, g))
        if green:
            col = mix(col, to_linear(rgb('#a8606a')), 0.8 * ss(0.62, 1.0, np.abs(V) + 0.05 * np.sin(8 * U + ph[5])))
        col = col * (1 - 0.14 * vein)[..., None]
        return dict(co=co.reshape(-1, 3), quads=grid_quads(nu, nv)[:, ::-1], col=col.reshape(-1, 3), thin=np.full(nu * nv, 0.45))

    parts = []
    for i in range(6):
        parts.append(scale_leaf(i * 2.4 + 0.5, 0.95, 1.0 - 0.012 * (i % 3), -0.15 + 0.010 * i,
                                ('#cf6b90', '#de8fab', '#eab7c6'), False))
    for i in range(4):
        parts.append(scale_leaf(i * np.pi / 2 + r.normal(0, 0.08) + 0.62, 0.60, 0.90 + 0.05 * r.random(), 0.02 + 0.012 * i,
                                ('#5d6c3a', '#74793f', '#8f6b50'), True))
    return join(parts)


def tube(path, radius, color):
    """A round stalk along a path."""
    path = np.asarray(path, float)
    n, m = len(path), 18
    t = unit(np.gradient(path, axis=0))
    a = unit(np.cross(t, np.array([0.2, 0.1, 1.0])))
    b = np.cross(t, a)
    p = np.linspace(0, 2 * np.pi, m, endpoint=False)
    rad = np.broadcast_to(radius, n)[:, None, None]
    co = path[:, None] + rad * (a[:, None] * np.cos(p)[None, :, None] + b[:, None] * np.sin(p)[None, :, None])
    s = np.linspace(0, 1, n)[:, None]
    col = to_linear(rgb(color)) * (1 + 0.12 * np.sin(p * 3)[None, :] + 0.10 * np.sin(23 * s + 2 * p[None]))[..., None]
    return dict(co=co.reshape(-1, 3), quads=grid_quads(n, m, True), col=col.reshape(-1, 3), thin=np.zeros(n * m))


def drop(r, radius, at, normal, up=1.0):
    """A water drop on a waxy leaf. Large drops sag and spread."""
    nr, na = 30, 64
    q = np.sin(np.linspace(0, np.pi / 2, nr))[:, None]
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)[None]
    round_ = 1 / (1 + (radius / 0.32) ** 2)
    edge = 1 + (0.012 + 0.045 * (1 - round_)) * ring_noise(a[0], int(r.integers(1e9)), 2, 6, 0.9)[None]
    # Small drops are round caps. Large drops have a flat top.
    contact = np.radians(56 + 20 * round_ + r.normal(0, 4)) * up
    ball = 1 / np.sin(contact)
    cap = np.sqrt(ball ** 2 - q ** 2) - ball * np.cos(contact)
    height = radius * cap[0, 0]
    flat = 1.0 + 1.3 * (1 - round_)
    h = height * (1 - (1 - cap / cap[0, 0]) ** flat)
    sag = r.normal(0, 0.07, 2) * height
    x = radius * q * edge * np.cos(a) + sag[0] * (1 - q ** 2)
    y = radius * q * edge * np.sin(a) + sag[1] * (1 - q ** 2)
    normal = unit(np.asarray(normal, float))
    s = unit(np.cross(normal, np.array([0.3, 1.0, 0.1])))
    t = np.cross(normal, s)
    co = np.asarray(at) + x[..., None] * s + y[..., None] * t + (h + 0 * a)[..., None] * normal
    return dict(co=co.reshape(-1, 3), quads=grid_quads(nr, na, True)[:, ::-1])
