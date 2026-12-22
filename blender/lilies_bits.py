"""Small floating things: blossom petals, two dry leaves and a food pellet.

Numpy only. Units are centimetres. Every part lies near z = 0.
"""

import numpy as np

import lilies_textures as lt
from lilies_models import grid_quads, spline, tube
from lilies_textures import mix, rgb, ss, to_linear


def solid_noise(p, scale, seed, octaves=4):
    """Smooth value noise in space, about -1 to 1."""
    r = np.random.default_rng(seed)
    box = r.uniform(-1, 1, (32, 32, 32))
    out, amp, total = np.zeros(p.shape[:-1]), 1.0, 0.0
    for o in range(octaves):
        q = p * scale * 2 ** o + r.uniform(0, 32, 3)
        i = np.floor(q).astype(int)
        f = q - i
        f = f * f * (3 - 2 * f)
        for c in np.ndindex(2, 2, 2):
            w = np.prod([f[..., k] if c[k] else 1 - f[..., k] for k in range(3)], 0)
            j = (i + np.array(c)) % 32
            out += amp * w * box[j[..., 0], j[..., 1], j[..., 2]]
        total += amp
        amp *= 0.55
    return out / total


def blossom(seed, turn, cup, roll, bend, notch, flip=False, warm=0.0):
    """One cherry petal. It is wide near the tip and has a notch."""
    r = np.random.default_rng(seed)
    U, V = np.meshgrid(np.linspace(0, 1, 90), np.linspace(-1, 1, 81), indexing='ij')
    ph = r.uniform(0, 6.28, 8)
    wide = spline([0, .05, .2, .42, .65, .82, .93, 1], [.10, .17, .46, .83, 1, .93, .72, .50], U.ravel()).reshape(U.shape)
    wide = wide * (1 + 0.025 * np.sin(6 * U + ph[0] + 2 * np.sign(V)) * U)
    reach = 1 - notch * np.exp(-((V + 0.05 * r.normal()) / 0.20) ** 2) - 0.05 * V ** 2 + 0.007 * np.sin(8 * V + ph[1])
    y = 1.42 * U * (1 + (reach - 1) * ss(0.45, 1.0, U)) - 0.71
    x = 0.60 * V * wide
    vein = (0.5 + 0.5 * np.cos((V + 0.03 * np.sin(5 * U + ph[2])) * 19 * (1 - 0.15 * U))) ** 4
    # Bend the sheet across and along. Then add small folds.
    c = max(abs(cup), 0.02) * np.sign(cup or 1)
    k = c * (0.7 + 0.6 * U) / 0.6
    z = (1 - np.cos(k * x)) / k
    x = np.sin(k * x) / k
    z = z + bend * (y / 0.71) ** 2 * 0.22
    lift = ss(0.45, 1.0, V * np.sign(roll or 1)) * abs(roll)
    z = z + 0.42 * lift
    x = x - np.sign(roll or 1) * 0.30 * lift ** 1.3
    z = z + 0.018 * np.sin(5 * U + 3 * V + ph[3]) + 0.020 * np.abs(V) ** 3 * np.sin(9 * U + ph[4] + np.sign(V)) - 0.003 * vein
    base, body, tip = (to_linear(rgb(h)) for h in ('#e4849f', '#f8c0cc', '#fddcdd'))
    col = mix(mix(base, body, ss(0.0, 0.36, U)), tip, ss(0.3, 0.95, U + 0.08 * V ** 2))
    col = mix(col, to_linear(rgb('#e3a9b8')), 0.35 * ss(0.10, 0.0, reach - U) * U)
    col = col * (1 - 0.10 * vein * (1 - 0.5 * U))[..., None] * (1 + 0.03 * np.sin(4 * U + 5 * V + ph[5]))[..., None]
    col = mix(col, to_linear(rgb('#c9a07c')), warm * ss(0.09, 0.0, (1 - np.abs(V)) * wide * 0.6 + 0.02 * np.sin(23 * U + ph[6])))
    if flip:
        z = -z
    a = np.radians(turn)
    co = np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z], -1)
    return dict(co=co.reshape(-1, 3), quads=grid_quads(*U.shape), col=np.clip(col, 0, 1).reshape(-1, 3),
                thin=(0.45 + 0.55 * ss(0, 0.35, U)).ravel())


def bamboo(seed):
    """A dry bamboo leaf with long veins and a slow twist."""
    r = np.random.default_rng(seed)
    U, V = np.meshgrid(np.linspace(0, 1, 200), np.linspace(-1, 1, 45), indexing='ij')
    ph = r.uniform(0, 6.28, 8)
    wide = spline([0, .02, .06, .16, .34, .6, .82, .94, 1], [.10, .12, .42, .86, 1, .80, .42, .15, .01], U.ravel()).reshape(U.shape)
    x = 10.5 * (U - 0.5)
    s = 0.80 * V * wide * (1 + 0.03 * np.sin(9 * U + ph[0] + np.sign(V)))
    turn = 0.55 * np.sin(2.6 * U + 0.4) + 0.5 * ss(0.6, 1, U)
    fold = np.abs(s) * 0.30
    mid = 0.55 * np.sin(3.0 * U + 0.3)
    y = mid + s * np.cos(turn) - fold * np.sin(turn)
    z = s * np.sin(turn) + fold * np.cos(turn) + 0.5 * (2 * U - 1) ** 2
    line = (0.5 + 0.5 * np.cos(V * 30 + ph[1])) ** 3
    n = solid_noise(np.stack([x * 0.35, V * 1.5, 0 * V], -1), 1.3, seed + 1)
    z = z - 0.010 * line - 0.03 * np.exp(-(V / 0.09) ** 2)
    col = mix(to_linear(rgb('#8f713c')), to_linear(rgb('#bfa262')), np.clip(0.5 + 1.5 * n, 0, 1))
    col = mix(col, to_linear(rgb('#7f8446')), 0.55 * ss(0.05, 0.45, n + 0.25 * (0.5 - U)))
    edge = ss(0.78, 1.0, np.abs(V) + 0.25 * n) * 0.6 + ss(0.84, 1.0, U + 0.1 * n) * 0.8
    col = mix(col, to_linear(rgb('#6e4c2c')), np.clip(edge, 0, 0.85))
    col = col * (1 - 0.16 * line)[..., None]
    col = mix(col, to_linear(rgb('#d2bd84')), 0.55 * np.exp(-(V / 0.07) ** 2))
    a = np.radians(-37)
    co = np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z], -1)
    return dict(co=co.reshape(-1, 3), quads=grid_quads(*U.shape), col=np.clip(col, 0, 1).reshape(-1, 3), thin=np.full(U.size, 0.4))


def pellet(seed):
    """A round pressed pellet with a rough, grainy skin."""
    t = np.linspace(0.001, np.pi - 0.001, 260)[:, None]
    p = np.linspace(0, 2 * np.pi, 420, endpoint=False)[None]
    d = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t) + 0 * p], -1)
    big = solid_noise(d, 1.6, seed, 2)
    mid = solid_noise(d, 5.0, seed + 1, 3)
    grit = solid_noise(d, 15.0, seed + 2, 3)
    pit = ss(0.28, 0.62, solid_noise(d, 8.0, seed + 3, 2))
    rad = 0.5 * (1 + 0.035 * big + 0.045 * mid + 0.030 * grit - 0.075 * pit)
    co = d * rad[..., None] * np.array([1.03, 0.97, 0.9])
    col = mix(to_linear(rgb('#5f3f26')), to_linear(rgb('#86603a')), np.clip(0.5 + 0.8 * grit + 0.5 * mid, 0, 1))
    col = mix(col, to_linear(rgb('#3a2616')), 0.7 * pit)
    flake = ss(0.36, 0.52, solid_noise(d, 11.0, seed + 4, 1))
    col = mix(col, to_linear(rgb('#a37e4c')), 0.6 * flake)
    dark = ss(0.42, 0.56, solid_noise(d, 13.0, seed + 5, 1))
    col = mix(col, to_linear(rgb('#5b4a2a')), 0.6 * dark)
    return dict(co=co.reshape(-1, 3), quads=grid_quads(*rad.shape, True), col=col.reshape(-1, 3), thin=np.zeros(rad.size))


def maple(seed):
    """A small Japanese maple leaf. Returns maps for a flat sheet and its stalk."""
    r = np.random.default_rng(seed)
    g = lt.Grid(3.6, 0.012)
    mid, small = g.noise(seed + 1, 2.0, 0.3, 1.3), g.noise(seed + 2, 0.4, 0.06, 0.8)
    wide = g.noise(seed + 3, 5, 1.2, 1.4)
    sdf = np.full(g.x.shape, -9.0)
    vein = np.zeros_like(sdf)
    droop = np.zeros_like(sdf)
    y0 = -0.75
    for i, (deg, length, w) in enumerate([(0, 3.55, .50), (36, 3.2, .47), (-38, 3.3, .47), (76, 2.6, .41), (-79, 2.45, .41),
                                          (124, 1.35, .25), (-127, 1.45, .25)]):
        a = np.radians(90 + deg + r.normal(0, 2.5))
        bow = r.normal(0, 0.05)
        px, py = g.x, g.y - y0
        t = px * np.cos(a) + py * np.sin(a)
        s = -px * np.sin(a) + py * np.cos(a) + bow * t ** 2
        q = np.clip(t / length, 0, 1)
        half = w * spline([0, .22, .45, .68, .85, 1], [.42, .62, 1, .66, .24, .0], q.ravel()).reshape(q.shape)
        # Small forward teeth line both sides.
        saw = (t * 5.2 + 0.7 * np.abs(s) * 5 + 0.3 * np.sign(s) + r.uniform(0, 1)) % 1.0
        half = half * (1 + 0.24 * (saw - 0.5) * ss(0.22, 0.42, q))
        d = np.where(t < 0, -np.hypot(t, s) + 0.15, np.where(t > length, -np.hypot(t - length, s), (half - np.abs(s)) * 0.93))
        sdf = np.maximum(sdf, d)
        on = (t > 0) & (t < length)
        vein = np.maximum(vein, np.where(on, np.exp(-(s / (0.040 * (1.15 - q))) ** 2) * (1 - 0.5 * q), 0))
        rib = np.abs(((t - 0.75 * np.abs(s)) * 2.9 + 0.5 * (s > 0)) % 1.0 - 0.5) / 2.9
        vein = np.maximum(vein, np.where(on & (d > -0.02), 0.45 * np.exp(-(rib / 0.022) ** 2) * ss(0.12, 0.3, q), 0))
        droop = droop + np.where(on, r.uniform(-0.12, 0.62) * ss(0.35, 1.0, q) ** 1.5 * np.exp(-(s / 0.5) ** 2), 0)
        droop = droop + np.where(on, 0.30 * np.abs(s) * np.exp(-(s / 0.5) ** 2) * ss(0.1, 0.4, q), 0)
    # Soften the deep joins near the middle.
    c = mix(rgb('#8f4030'), rgb('#ab623a'), np.clip(0.5 + 0.30 * wide + 0.12 * mid, 0, 1))
    c = mix(c, rgb('#a58545'), 0.55 * ss(0.5, 2.0, wide + 0.4 * mid) + 0.25 * np.exp(-((g.x ** 2 + (g.y - y0) ** 2) / 0.8)))
    c = mix(c, rgb('#6f2a20'), 0.45 * ss(0.4, 1.8, 0.8 * mid - 0.5 * wide))
    c = mix(c, rgb('#5b3524'), 0.7 * ss(0.10, 0.0, sdf + 0.04 * mid + 0.02 * small))
    c = mix(c, rgb('#bf9060'), 0.55 * vein)
    c = mix(c, rgb('#4f3022'), 0.7 * ss(1.9, 2.6, small + 0.5 * mid))
    c = c * (1 + 0.05 * small)[..., None]
    z = droop + 0.05 * mid - 0.03 * g.blur(vein, 0.05)
    stalk = np.stack([0.10 * np.sin(np.linspace(0, 2, 30)), y0 + 0.05 - 1.75 * np.linspace(0, 1, 30),
                      0.02 + 0.25 * np.linspace(0, 1, 30) ** 2], -1)
    maps = dict(grid=g, sdf=sdf, z=z, bump=-0.012 * vein + 0.0025 * small, color=np.clip(c, 0, 1),
                under=np.clip(mix(c, rgb('#b58a68'), 0.4), 0, 1), rough=np.clip(0.5 + 0.05 * mid, 0.3, 0.8))
    return maps, tube(stalk, 0.045, '#8c4630')
