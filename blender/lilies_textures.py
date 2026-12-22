"""Leaf maps for the water lilies. Numpy only.

Each map uses flat leaf coordinates in centimetres. The stem is at the origin.
The cleft points to -Y before the pad is turned.
"""

import numpy as np

PX = 0.022  # Texture step in cm.


def ss(a, b, x):
    """Smoothstep from a to b."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    if np.ndim(t) and np.ndim(a) and np.shape(a)[-1] == 3 and np.ndim(t) < max(np.ndim(a), np.ndim(b), 3):
        t = t[..., None]
    return a * (1 - t) + b * t


def rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def to_linear(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Grid:
    """A square grid with Fourier noise and blur."""

    def __init__(self, half, px=PX):
        self.n = n = int(np.ceil(half / px)) * 2
        self.px = px
        self.half = n * px / 2
        a = (np.arange(n) + 0.5) * px - self.half
        self.x, self.y = np.meshgrid(a, a)
        fy = np.fft.fftfreq(n, px)[:, None]
        fx = np.fft.rfftfreq(n, px)[None]
        self.f = np.hypot(fx, fy)

    def noise(self, seed, longest, shortest, beta=1.6):
        """Band-limited noise with unit deviation. Wavelengths are in cm."""
        r = np.random.default_rng(seed)
        f = np.maximum(self.f, 1e-6)
        amp = f ** -beta * ss(0.6 / longest, 1.2 / longest, f) * (1 - ss(0.7 / shortest, 1.3 / shortest, f))
        spec = amp * np.exp(2j * np.pi * r.random(f.shape))
        out = np.fft.irfft2(spec, s=(self.n, self.n))
        return (out - out.mean()) / out.std()

    def blur(self, a, sigma):
        return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (np.pi * self.f * sigma) ** 2), s=a.shape)

    def sample(self, a, x, y):
        """Bilinear lookup at points in cm."""
        u = np.clip((np.asarray(x) + self.half) / self.px - 0.5, 0, self.n - 1.001)
        v = np.clip((np.asarray(y) + self.half) / self.px - 0.5, 0, self.n - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        if a.ndim == 3:
            fu, fv = fu[..., None], fv[..., None]
        return ((a[j, i] * (1 - fu) + a[j, i + 1] * fu) * (1 - fv)
                + (a[j + 1, i] * (1 - fu) + a[j + 1, i + 1] * fu) * fv)


def ring_noise(theta, seed, lo, hi, beta=1.0):
    """Periodic noise around a circle with unit deviation."""
    r = np.random.default_rng(seed)
    out = np.zeros_like(theta)
    for k in range(lo, hi + 1):
        out += (k / lo) ** -beta * np.cos(k * theta + r.uniform(0, 2 * np.pi)) * r.uniform(0.6, 1.4)
    return out / np.sqrt(sum((k / lo) ** (-2 * beta) for k in range(lo, hi + 1)) / 2)


def cells(g, size, seed, stretch=None):
    """Distance to the nearest and second nearest cell points, in cell units."""
    r = np.random.default_rng(seed)
    x, y = (g.x, g.y) if stretch is None else stretch
    x, y = x / size + 400, y / size + 400
    m = 256
    jx, jy = r.random((m, m)), r.random((m, m))
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    a = np.full(x.shape, 9.0)
    b = a.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            cx, cy = ix + di, iy + dj
            d = np.hypot(cx + jx[cy % m, cx % m] - x, cy + jy[cy % m, cx % m] - y)
            b = np.where(d < a, a, np.minimum(b, d))
            a = np.minimum(a, d)
    return a, b


def outline(spec, theta):
    """Rim distance from the stem. Theta is zero at +X."""
    R = spec['r']
    s = spec['seed']
    k = spec.get('offset', 0.1) * R
    a = R * spec.get('aspect', 1.0)
    # An ellipse with its centre ahead of the stem.
    dx, dy = np.cos(theta), np.sin(theta)
    qa = (dx / a) ** 2 + (dy / R) ** 2
    qb = -2 * dy * k / R ** 2
    qc = (k / R) ** 2 - 1
    r = (-qb + np.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)
    off = np.angle(np.exp(1j * (theta + np.pi / 2)))
    lobe = spec.get('point', 0.04) * np.exp(-(off / 0.42) ** 2)
    return r * (1 + lobe + spec.get('rough', 0.013) * ring_noise(theta, s + 1, 2, 7, 0.9)
                + 0.0028 * ring_noise(theta, s + 2, 9, 40, 0.5))


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def shape(spec, g):
    """Signed distance inside the leaf, and distance to damage."""
    s = spec['seed']
    r = np.random.default_rng(s + 5)
    rho = np.hypot(g.x, g.y)
    theta = np.arctan2(g.y, g.x)
    rim = outline(spec, theta)
    outer = rim - rho
    # The cleft has two curved sides.
    t = np.maximum(-g.y, 0) / spec['r']
    gap = spec.get('gap', 0.18)
    bend = spec.get('bend', 0.0) * spec['r'] * t ** 2
    power = spec.get('gap_power', 1.15)
    side = np.where(g.x > bend, spec.get('right', 1.0), spec.get('left', 1.0))
    wob = 0.05 * g.noise(s + 6, 6, 1.2)
    width = gap * spec['r'] * t ** power * side + 0.035 + wob * ss(0.05, 0.5, t)
    cleft = np.where(g.y < 0.05, (np.abs(g.x - bend) - width) * 0.97, 9.0)
    cleft = np.where(g.y >= 0.05, np.hypot(g.x, g.y - 0.05) + 0.1, cleft)
    k = spec.get('round', 0.16) * spec['r'] * 2
    d = np.where(g.y < 0, smin(outer, cleft, k * ss(0.35, 0.8, t) + 0.02), np.minimum(outer, cleft))
    hurt = np.full(d.shape, 9.0)
    warp = g.noise(s + 7, 1.6, 0.18, 1.3)

    def bite(cx, cy, rad, squash=1.0, turn=0.0):
        nonlocal hurt
        ca, sa = np.cos(turn), np.sin(turn)
        px, py = g.x - cx, g.y - cy
        qx, qy = ca * px + sa * py, (-sa * px + ca * py) * squash
        hurt = np.minimum(hurt, np.hypot(qx, qy) - rad * (1 + 0.16 * warp))

    for _ in range(spec.get('holes', 0)):
        a = r.uniform(-1.1, 4.2)
        q = r.uniform(0.35, 0.88) * outline(spec, np.array([a]))[0]
        rad = r.uniform(0.09, 0.26) * (1 + 1.2 * (r.random() < 0.2))
        bite(q * np.cos(a), q * np.sin(a), rad, r.uniform(1, 2.2), r.uniform(0, 3.1))
    for _ in range(spec.get('nibbles', 0)):
        a = r.uniform(-1.2, 4.3)
        q = outline(spec, np.array([a]))[0]
        rad = r.uniform(0.16, 0.5)
        for j in range(r.integers(1, 4)):
            aa = a + j * r.uniform(0.6, 1.1) * rad / q
            bite((q + 0.35 * rad) * np.cos(aa), (q + 0.35 * rad) * np.sin(aa), rad * r.uniform(0.6, 1.1),
                 r.uniform(0.8, 1.4), r.uniform(0, 3.1))
    return np.minimum(d, hurt), outer, hurt, rho, theta, rim


def veins(spec, g):
    """Forked veins as soft ridges. Returns fine, broad and rib maps."""
    r = np.random.default_rng(spec['seed'] + 11)
    fine = np.zeros((g.n, g.n))
    rib = np.zeros((g.n, g.n))
    R = spec['r']
    segs = []

    def grow(x, y, a, w, level, aim):
        """Walk outward and fork at each level."""
        split = [r.uniform(0.34, 0.5), r.uniform(0.6, 0.72), r.uniform(0.78, 0.87), 2.0][min(level, 3)]
        step = 0.16
        drift = r.normal(0, 0.05)
        while True:
            th = np.arctan2(y, x)
            rim = outline(spec, np.array([th]))[0]
            q = np.hypot(x, y) / rim
            if q > 0.975:
                return
            if q > split:
                sp = r.uniform(0.16, 0.27) * (1 - 0.12 * level)
                f = r.uniform(0.35, 0.65)
                grow(x, y, a + sp * f, w * 0.8, level + 1, aim)
                grow(x, y, a - sp * (1 - f), w * 0.76, level + 1, aim)
                return
            drift = 0.93 * drift + r.normal(0, 0.012)
            home = np.angle(np.exp(1j * (th - a)))
            a += 0.035 * home + 0.10 * drift
            nx, ny = x + step * np.cos(a), y + step * np.sin(a)
            fade = (1 - 0.62 * q)
            segs.append((x, y, nx, ny, w * fade, level))
            x, y = nx, ny

    n = spec.get('veins', 19)
    span = np.linspace(0.13, 2 * np.pi - 0.13, n) + r.normal(0, 0.035, n)
    for i, off in enumerate(span):
        a = -np.pi / 2 + off
        main = abs(off - np.pi) < np.pi / n
        grow(0.06 * np.cos(a), 0.06 * np.sin(a), a, 1.25 if main else r.uniform(0.75, 1.0), 0, a)
    base = 0.05 + 0.0022 * R
    for x0, y0, x1, y1, w, level in segs:
        m = 0.5
        i0 = int((min(x0, x1) - m + g.half) / g.px)
        i1 = int((max(x0, x1) + m + g.half) / g.px) + 1
        j0 = int((min(y0, y1) - m + g.half) / g.px)
        j1 = int((max(y0, y1) + m + g.half) / g.px) + 1
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, g.n), min(j1, g.n)
        if i1 <= i0 or j1 <= j0:
            continue
        px, py = g.x[j0:j1, i0:i1], g.y[j0:j1, i0:i1]
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(px - x0 - t * dx, py - y0 - t * dy)
        s = base * (0.55 + 0.6 * w)
        fine[j0:j1, i0:i1] = np.maximum(fine[j0:j1, i0:i1], (0.25 + 0.75 * w) * np.exp(-(d / s) ** 2))
        rib[j0:j1, i0:i1] = np.maximum(rib[j0:j1, i0:i1], w * np.exp(-(d / (3.2 * s)) ** 2))
    return fine, rib


def pad_maps(spec):
    """Colour, underside colour, height, roughness and shape for one pad."""
    R, s = spec['r'], spec['seed']
    g = Grid(R * (1.16 + spec.get('offset', 0.1)) + 0.2)
    sdf, outer, hurt, rho, theta, rim = shape(spec, g)
    fine, rib = veins(spec, g)
    q = np.clip(rho / rim, 0, 1.2)
    age, bronze = spec.get('age', 0.2), spec.get('bronze', 0.0)
    wide = g.noise(s + 20, 14, 2.5, 1.5)
    mid = g.noise(s + 21, 4, 0.6, 1.3)
    small = g.noise(s + 22, 0.9, 0.12, 0.8)
    grain = g.noise(s + 23, 0.2, 0.05, 0.2)
    ray = ring_noise(theta + 0.02 * mid, s + 24, 9, 60, 0.35)
    ray = ray * ss(0.08, 0.4, q)
    # Flecks stretch along the radius. The seam hides in the cleft.
    off = np.angle(np.exp(1j * (theta + np.pi / 2)))
    fleck = g.sample(g.noise(s + 27, 2.2, 0.22, 1.1), off * 3.1, 0.34 * rho + 0.15 * mid - 2) * ss(0.02, 0.2, q)

    # Fine net between the veins. It is long along the radius.
    a, b = cells(g, 0.34, s + 25, (g.x + 0.07 * mid, g.y + 0.07 * g.noise(s + 26, 4, 0.6, 1.3)))
    net = g.blur(1 - ss(0.0, 0.30, b - a), 0.03)

    # Shape of the blade.
    wave = (ring_noise(theta, s + 30, 3, 9, 0.7) + 0.35 * ring_noise(theta, s + 33, 10, 22, 0.8) * ss(0.7, 1, q)) * ss(0.4, 1.0, q) ** 1.6
    broad = g.blur(rib, 0.22)
    z = (1.5 * spec.get('wave', 0.16) * wave
         + 0.05 * g.noise(s + 31, 9, 2.2, 1.6)
         + 0.020 * g.noise(s + 32, 3.0, 0.8, 1.3)
         + 0.016 * ray * ss(0.3, 0.9, q)
         - spec.get('quilt', 0.15) * broad * (1 - 0.35 * q)
         + 0.10 * ss(0.75, 1.0, q)
         - 0.10 * np.exp(-(rho / 1.0) ** 2))
    fold = spec.get('fold')
    if fold:
        # One lobe can lift a little beside the cleft.
        z = z + fold[1] * np.exp(-((off - fold[0]) / 0.35) ** 2) * ss(0.35, 1, q) ** 1.5
    bump = (-0.013 * g.blur(fine, 0.02) * (1 + 0.2 * small) - 0.0013 * net * ss(0.1, 0.3, q)
            + 0.0012 * small + 0.00022 * grain)

    # Colour in display space.
    lo, hi = rgb(spec.get('dark', '#3f5226')), rgb(spec.get('light', '#5d7233'))
    c = mix(lo, hi, np.clip(0.5 + 0.19 * wide + 0.045 * mid + 0.10 * ray + 0.07 * fleck, 0, 1))
    c = mix(c, rgb('#7c8c46'), 0.40 * np.exp(-(rho / (0.17 * R)) ** 2) + 0.14 * broad)
    c = mix(c, rgb('#8b9853'), 0.32 * np.clip(fine, 0, 1) * (1 - 0.6 * q) * np.clip(0.9 + 0.35 * mid, 0.2, 1.4))
    c = c * (1 - 0.06 * net * ss(0.1, 0.3, q))[..., None]
    keep = 1 - 0.7 * np.clip(broad * 1.4, 0, 1)  # Tissue beside a vein stays green.

    if bronze:
        m = ss(1.3 - 1.5 * bronze, 2.9 - 1.9 * bronze, 0.55 * wide + 0.95 * fleck + 0.25 * mid + 0.7 * q)
        c = mix(c, rgb(spec.get('stain', '#54382a')), (0.35 + 0.4 * bronze) * m * (0.45 + 0.55 * keep))
    if age:
        depth = R * (0.02 + 0.34 * age) * np.clip(1 + 0.5 * ring_noise(theta, s + 40, 1, 6, 0.6), 0.1, 3)
        depth = depth + (0.10 + 0.5 * age) * (0.5 * mid + 0.7 * np.clip(ray, -1, 2))
        y = ss(1.0, -0.1, np.minimum(outer, sdf * 1.7) / np.maximum(depth, 0.10))
        y = np.clip(y + 0.7 * ss(2.3 - 1.7 * age, 4.0 - 1.7 * age, 0.9 * wide + 0.6 * fleck + 0.5 * mid), 0, 1) * keep
        c = mix(c, rgb('#8c8a3c'), np.clip(1.5 * y, 0, 1) * (0.35 + 0.5 * age))
        c = mix(c, rgb('#a68b3c'), ss(0.4, 1.0, y) * (0.15 + 0.75 * age))
        burn = np.clip(0.35 + 0.7 * ring_noise(theta, s + 41, 2, 9, 0.5), 0, 2)
        burn = ss(1.0, 0.1, (sdf + 0.10 * mid + 0.06 * small) / (0.03 + 1.0 * age * burn))
        c = mix(c, rgb('#6d4a2a'), 0.8 * burn)
    # Spots have a dark edge, a dry centre and a yellow halo.
    r = np.random.default_rng(s + 50)
    spots = spec.get('spots', 14)
    halo = np.zeros_like(rho)
    core = np.zeros_like(rho)
    dry = np.zeros_like(rho)
    for _ in range(spots):
        ang, qq = r.uniform(-1.2, 4.3), np.sqrt(r.uniform(0.05, 0.95))
        q0 = qq * outline(spec, np.array([ang]))[0]
        x0, y0 = q0 * np.cos(ang), q0 * np.sin(ang)
        rad = 0.045 * np.exp(r.normal(0, 0.65)) * (1 + 0.9 * age)
        m = int((rad * 5 + 0.3) / g.px)
        i, j = int((x0 + g.half) / g.px), int((y0 + g.half) / g.px)
        w = np.s_[max(j - m, 0):j + m, max(i - m, 0):i + m]
        d = np.hypot(g.x[w] - x0, (g.y[w] - y0) * r.uniform(0.8, 1.3)) / rad + 0.28 * small[w]
        core[w] = np.maximum(core[w], ss(1.35, 0.7, d))
        halo[w] = np.maximum(halo[w], ss(3.6, 0.8, d) * r.uniform(0.2, 0.8))
        if rad > 0.075:
            dry[w] = np.maximum(dry[w], ss(0.75, 0.3, d))
    speck = ss(2.55, 3.3, g.noise(s + 51, 0.34, 0.09, 0.1) + 0.35 * mid + 0.25 * age)
    c = mix(c, rgb('#8f8a40'), 0.40 * halo)
    c = mix(c, rgb('#38281a'), 0.8 * core)
    c = mix(c, rgb('#7c6342'), 0.75 * dry)
    c = mix(c, rgb('#4a3a22'), 0.6 * speck)
    # Dead tissue edges the holes and bites.
    c = mix(c, rgb('#8c8142'), 0.6 * ss(0.4, 0.05, hurt + 0.03 * small))
    c = mix(c, rgb('#4d3820'), 0.85 * ss(0.13, 0.02, hurt + 0.012 * small))
    # The rim carries a thin, broken red-brown line.
    line = ss(0.12, 0.01, sdf + 0.012 * small) * np.clip(0.55 + 0.35 * ring_noise(theta, s + 42, 3, 20, 0.4), 0, 1)
    c = mix(c, rgb(spec.get('rim', '#6d4530')), 0.75 * line)
    # Dust, dry water marks and pollen.
    film = ss(-0.6, 2.2, 0.8 * mid + 0.5 * wide + 0.35 * small) * spec.get('dust', 0.5)
    ringed = np.zeros_like(rho)
    for _ in range(spec.get('marks', 7)):
        ang, qq = r.uniform(-1.2, 4.3), np.sqrt(r.uniform(0.05, 0.8)) * R
        rad = r.uniform(0.25, 0.9)
        d = np.hypot(g.x - qq * np.cos(ang), g.y - qq * np.sin(ang)) + 0.05 * mid + 0.02 * small
        ringed = np.maximum(ringed, (np.exp(-((d - rad) / 0.05) ** 2) + 0.35 * ss(rad, rad * 0.7, d)) * r.uniform(0.2, 0.7))
    c = mix(c, rgb('#a9a88a'), 0.07 * film + 0.12 * ringed * np.clip(0.8 + 0.5 * small, 0, 1.4))
    dots = ss(2.7, 3.4, g.noise(s + 52, 0.16, 0.05, 0.0))
    c = mix(c, rgb('#c3bf98'), 0.45 * dots * spec.get('dust', 0.5))
    c = c * (1 + 0.045 * small + 0.028 * grain)[..., None]

    rough = np.clip(spec.get('gloss', 0.37) + 0.04 * mid + 0.02 * small + 0.10 * film + 0.12 * (core + speck)
                    + 0.05 * net - 0.03 * ray, 0.24, 0.85)

    # The underside is red-brown with paler ribs.
    u = mix(rgb('#6b3a34'), rgb('#94604e'), np.clip(0.5 + 0.22 * wide + 0.18 * mid, 0, 1))
    u = mix(u, rgb('#8a8a58'), np.clip(0.12 + 0.25 * age + 0.15 * wide, 0, 0.6))
    u = mix(u, rgb('#b58d74'), 0.55 * np.clip(fine + 0.5 * broad, 0, 1))
    u = u * (1 + 0.05 * small)[..., None]
    return dict(grid=g, sdf=sdf, rho=rho, theta=theta, rim=rim, q=q, z=z, bump=bump,
                color=np.clip(0.89 * c, 0, 1), under=np.clip(u, 0, 1), rough=rough)
