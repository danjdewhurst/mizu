"""Shape of the koi in its rest pose.

One unit is the total fish length. The snout is at x=0 and the tail tip is at
x=1. The back points to +Z and the right side points to +Y.

The body is a function of (x0, phi). x0 is the ring position and phi is the
angle from the back: 0 is the back, +90 degrees is the right side and 180
degrees is the belly. The mesh and the texture painter call the same function,
so paint and geometry always agree.
"""

import numpy as np

PI = np.pi
BODY_END = 0.832  # The flesh ends here, inside the root of the tail fin.
GILL = 0.165  # Ring that follows the gill opening and the edge of the skull.
EYE_X, EYE_PHI, EYE_R = 0.0695, np.radians(72), 0.0118


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, center, width):
    return np.exp(-(((x - center) / width) ** 2))


def mix(a, b, t):
    return a + (b - a) * t


def spline(knots, values, x):
    """Monotone cubic through the knots."""
    k, v = np.asarray(knots, float), np.asarray(values, float)
    h = np.diff(k)
    d = np.diff(v) / h
    m = np.zeros(len(k))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(k) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    x = np.clip(x, k[0], k[-1])
    i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(h) - 1)
    t = (x - k[i]) / h[i]
    t2, t3 = t * t, t * t * t
    return (
        v[i] * (2 * t3 - 3 * t2 + 1)
        + m[i] * h[i] * (t3 - 2 * t2 + t)
        + v[i + 1] * (3 * t2 - 2 * t3)
        + m[i + 1] * h[i] * (t3 - t2)
    )


# Profiles use sqrt(x), so every curve that starts at zero gives a round snout.
_P = np.linspace(0, np.sqrt(BODY_END), 4096)


def _soften(table, round_start, sigma):
    """Smooth the joins. An odd reflection keeps the end values fixed."""
    n = int(4 * sigma / _P[1])
    kernel = np.exp(-0.5 * (np.arange(-n, n + 1) * _P[1] / sigma) ** 2)
    left = 2 * table[0] - table[n:0:-1] if round_start else table[n:0:-1]
    right = 2 * table[-1] - table[-2 : -n - 2 : -1]
    return np.convolve(np.concatenate([left, table, right]), kernel / kernel.sum(), "valid")


def _profile(points, round_start):
    x, v = zip(*points)
    table = spline(np.sqrt(x), v, _P)
    # The short taper at the tail needs a finer filter than the body.
    fine = smooth(np.sqrt(0.75), np.sqrt(0.80), _P)
    return mix(_soften(table, round_start, 0.012), _soften(table, round_start, 0.0016), fine)


_HALF_WIDTH = _profile(
    [
        (0, 0), (0.002, 0.0142), (0.006, 0.0232), (0.013, 0.0314), (0.025, 0.0396), (0.045, 0.0490),
        (0.07, 0.0576), (0.10, 0.0656), (0.135, 0.0727), (0.17, 0.0783), (0.21, 0.0832), (0.255, 0.0862),
        (0.31, 0.0866), (0.37, 0.0844), (0.44, 0.0782), (0.52, 0.0660), (0.60, 0.0505), (0.67, 0.0362),
        (0.73, 0.0250), (0.77, 0.0172), (0.795, 0.0105), (0.812, 0.0056), (0.824, 0.0024), (BODY_END, 0.0),
    ],
    True,
)
_TOP = _profile(
    [
        (0, 0), (0.002, 0.0128), (0.006, 0.0212), (0.013, 0.0290), (0.025, 0.0362), (0.045, 0.0445),
        (0.07, 0.0535), (0.10, 0.0635), (0.135, 0.0740), (0.17, 0.0830), (0.22, 0.0930), (0.28, 0.0995),
        (0.35, 0.1010), (0.43, 0.0950), (0.52, 0.0805), (0.60, 0.0635), (0.67, 0.0490), (0.73, 0.0395),
        (0.775, 0.0360), (0.795, 0.0350), (0.808, 0.0315), (0.819, 0.0245), (0.827, 0.0155), (0.8305, 0.0080), (BODY_END, 0.0),
    ],
    True,
)
_BOTTOM = _profile(
    [
        (0, 0), (0.002, 0.0110), (0.006, 0.0190), (0.013, 0.0265), (0.025, 0.0340), (0.045, 0.0440),
        (0.07, 0.0545), (0.10, 0.0660), (0.135, 0.0780), (0.17, 0.0870), (0.22, 0.0955), (0.28, 0.1005),
        (0.35, 0.1010), (0.43, 0.0950), (0.52, 0.0800), (0.60, 0.0620), (0.67, 0.0475), (0.73, 0.0385),
        (0.775, 0.0352), (0.795, 0.0344), (0.808, 0.0310), (0.819, 0.0240), (0.827, 0.0150), (0.8305, 0.0078), (BODY_END, 0.0),
    ],
    True,
)


def _read(table, x):
    return np.interp(np.sqrt(np.clip(x, 0, BODY_END)), _P, table)


def half_width(x):
    return _read(_HALF_WIDTH, x)


def top(x):
    return _read(_TOP, x)


def center_z(x):
    """Height of the widest point. The mouth sits a little below the eyes."""
    return -0.013 * np.exp(-np.maximum(x, 0) / 0.045)


_GILL_PHI = np.radians([0, 18, 38, 52, 70, 90, 108, 130, 155, 180])
_GILL_X = [0.1600, 0.1580, 0.1535, 0.1580, 0.1760, 0.1880, 0.1860, 0.1700, 0.1420, 0.1300]


def gill_line(phi):
    """Rear edge of the skull on the back and of the gill cover on the side."""
    return spline(_GILL_PHI, _GILL_X, np.abs(phi))


def body_x(x0, phi):
    """Bend the rings near the gills so that one ring follows the gill edge."""
    pull = bump(x0, GILL, 0.062) * smooth(0, 0.05, x0)
    return x0 + (gill_line(phi) - GILL) * pull


def tail_turn(x, b):
    """Twist of the tail about the spine at height b, in radians.

    The upper lobe falls to the right and the lower lobe falls to the left, so
    the vertical fin shows a soft fan from above. The flesh follows the twist.
    """
    reach = np.clip((x - 0.785) / 0.215, 0, 1)
    up = b >= 0
    turn = np.where(up, 60, 52) * (1 - np.exp(-3.6 * reach**1.15))
    return np.radians(turn + np.where(up, 14, 10) * (np.abs(b) / 0.13) * reach)


def gill_side(phi):
    a = np.abs(phi)
    return smooth(np.radians(40), np.radians(72), a) * (1 - smooth(np.radians(135), np.radians(168), a))


def body(x0, phi):
    """Return the skin point for ring x0 and angle phi."""
    x = body_x(x0, phi)
    s, c = np.sin(phi), np.cos(phi)
    a = np.abs(phi)
    w, zc = half_width(x), center_z(x)
    shift = 0.4 * zc * smooth(0, 0.035, x)
    h = np.where(c >= 0, _read(_TOP, x) - shift, _read(_BOTTOM, x) + shift)
    # The skull is broad and flat. The back is oval with a soft ridge.
    head = 1 - smooth(0.10, 0.24, x)
    tail = smooth(0.55, 0.78, x)
    n = np.where(c >= 0, 2.0 + 0.42 * head * smooth(0.0, 0.05, x), 2.12 - 0.05 * tail)
    w_, h_ = np.maximum(w, 1e-6), np.maximum(h, 1e-6)
    r = (np.abs(s / w_) ** n + np.abs(c / h_) ** n) ** (-1 / n)

    d = x0 - GILL
    side = gill_side(phi)
    # The gill cover swells, ends in a thin lip, then drops to the shoulder.
    lift = 0.0016 * np.exp(np.minimum(d, 0) / 0.040)
    drop = -0.0012 * np.exp(-np.maximum(d, 0) / 0.016)
    r = r + side * mix(lift, drop, smooth(-0.0010, 0.0024, d))
    # The skull ends in a shallow step below the first scales.
    r = r - 0.0007 * (1 - side) * bump(d, 0.0, 0.010) * smooth(PI, 1.2, a)
    # Brow over the eye, a hollow in front of it and a soft cheek.
    eye = np.sqrt(((x - EYE_X) / 0.0165) ** 2 + ((a - EYE_PHI) / 0.33) ** 2)
    r = r + 0.0030 * np.exp(-(eye**2)) * smooth(0.010, 0.045, x)
    r = r - 0.0012 * np.exp(-(((x - 0.043) / 0.012) ** 2) - ((a - 1.05) / 0.30) ** 2)
    r = r - 0.0016 * np.exp(-(((x - 0.103) / 0.020) ** 2) - ((a - 1.12) / 0.26) ** 2)
    # The upper lip is a small roll. A groove separates it from the snout.
    lip = smooth(1.95, 1.45, a)
    r = r - 0.0006 * bump(x, 0.0125, 0.0040) * lip * smooth(0, 0.004, x) + 0.0005 * smooth(0, 0.004, x) * bump(x, 0.0050, 0.0036) * lip
    r = r - 0.0020 * bump(x, 0.0050, 0.0050) * bump(a, 1.98, 0.17) * smooth(0, 0.005, x)
    # The nostrils lie in two shallow pits.
    y = r * s
    r = r - 0.0010 * np.exp(-(((x - 0.036) / 0.0065) ** 2) - ((np.abs(y) - 0.0185) / 0.0055) ** 2) * (c > 0)
    r = np.maximum(r, 0)
    y, z = r * s, zc + r * c
    # The flesh closes to a vertical edge at the tail and to a point in front.
    shut = w <= 1e-6
    y = np.where(shut, 0, y)
    z = np.where(shut, zc + c * h_ * (x > 0.4), z)
    turn = tail_turn(x, z)
    y, z = y * np.cos(turn) + z * np.sin(turn), z * np.cos(turn) - y * np.sin(turn)
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def skin(x, phi):
    """Return the skin point at the true x. Invert the ring bend first."""
    x0 = np.asarray(x, float)
    for _ in range(24):
        x0 = x0 + (x - body_x(x0, phi)) * 0.7
    return body(x0, np.asarray(phi, float))


def surface_normal(x, phi):
    e = 1e-4
    a = skin(x + e, phi) - skin(x - e, phi)
    b = skin(x, phi + e * 10) - skin(x, phi - e * 10)
    n = np.cross(a, b)
    n = n / np.linalg.norm(n)
    p = skin(x, phi)
    return n if np.dot(n[1:], p[1:]) > 0 else -n


# Atlas rectangles in pixels of a 2048x1024 image: x, y, width, height.
# Row 0 is the top row of the image.
WIDTH, HEIGHT = 2048, 1024
RECT = {
    "body": (4, 4, 2040, 656),
    "caudal": (10, 676, 748, 338),
    "pectoral": (778, 676, 486, 338),
    "dorsal": (1284, 676, 754, 158),
    "pelvic": (1284, 854, 300, 160),
    "anal": (1604, 854, 214, 160),
    "eye": (1838, 854, 104, 104),
    "barbel": (1962, 854, 76, 104),
}


def to_uv(name, a, b):
    """Map a rectangle position (0 to 1) to the atlas."""
    x, y, w, h = RECT[name]
    return np.stack(np.broadcast_arrays((x + a * w) / WIDTH, (y + b * h) / HEIGHT), -1)


# u follows the arc length of the body, so the blunt snout does not stretch.
_X0 = np.linspace(0, 1, 6000) ** 2 * BODY_END
_arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(_X0), 0.8 * np.diff(half_width(_X0))) * (1 + 0.45 * (1 - smooth(0.12, 0.24, _X0[1:]))))])
_arc /= _arc[-1]
# v gives three quarters of the texels to the half that faces the camera.
_PHI = np.linspace(-PI, PI, 4001)
_density = 0.34 + 0.66 * (1 - smooth(np.radians(92), np.radians(128), np.abs(_PHI)))
_turn = np.concatenate([[0], np.cumsum((_density[1:] + _density[:-1]) / 2)])
_turn /= _turn[-1]


def body_uv(x0, phi):
    return np.interp(x0, _X0, _arc), np.interp(phi, _PHI, _turn)


def body_from_uv(a, b):
    return np.interp(a, _arc, _X0), np.interp(b, _turn, _PHI)


class Fin:
    """A fin is a fan of rays. f runs across the rays and g runs along a ray."""

    def __init__(self, name, root, angle, length, bend, place, nf, ng):
        self.name, self.root, self.angle, self.length = name, root, angle, length
        self.bend, self.place, self.nf, self.ng = bend, place, nf, ng

    def flat(self, f, g):
        """Lay the fin flat. Each ray curves a little toward the tail."""
        f, g = np.broadcast_arrays(np.asarray(f, float), np.asarray(g, float))
        steps = 14
        mid = (np.arange(steps) + 0.5) / steps
        # Bend by distance from the root, or short front rays cross long ones.
        reach = g * self.length(f) / self.length(np.linspace(0, 1, 201)).max()
        a0 = self.angle(f)[..., None] + self.bend(f)[..., None] * (reach[..., None] * mid) ** 1.5
        length = self.length(f) * g / steps
        r = self.root(f)
        return r[0] + np.cos(a0).sum(-1) * length, r[1] + np.sin(a0).sum(-1) * length

    def points(self, f, g):
        a, b = self.flat(f, g)
        return np.stack(np.broadcast_arrays(*self.place(a, b, np.asarray(f, float), np.asarray(g, float))), -1)


def _curl(b, start, end, reach):
    """Bend a sheet of height b from angle start to angle end over the reach."""
    n = 16
    t = (np.arange(n) + 0.5) / n
    k = start[..., None] + (end - start)[..., None] * np.clip(b[..., None] * t / reach, 0, 1.2)
    return np.sin(k).mean(-1) * b, np.cos(k).mean(-1) * b


def _pectoral():
    origin = skin(0.200, np.radians(112)) - surface_normal(0.200, np.radians(112)) * 0.011
    root = lambda f: ((f - 0.42) * 0.006, (f - 0.42) * 0.034)
    angle = lambda f: np.radians(26 + 50 * f**0.95)
    length = lambda f: 0.158 * spline([0, 0.05, 0.14, 0.28, 0.45, 0.65, 0.85, 1], [0.74, 0.85, 0.95, 1.0, 0.985, 0.90, 0.73, 0.55], f)
    bend = lambda f: np.radians(20 - 8 * f)

    def place(a, b, f, g):
        # a points away from the body and b points to the tail.
        z = -0.13 * a + 1.05 * a * a - 0.0075 * (2 * f - 0.8) ** 2 * g**1.3
        z = z + 0.0038 * g**2.4 * np.sin(2 * PI * (1.7 * f + 0.12)) + 0.0012 * g**5 * np.sin(2 * PI * 5.3 * f)
        return origin[0] + b, origin[1] + a, origin[2] + z

    axis = np.array([0.92, -0.10, 0.36])
    return Fin("pectoral", root, angle, length, bend, place, 25, 17), origin, axis / np.linalg.norm(axis)


def _pelvic():
    origin = skin(0.405, np.radians(146)) - surface_normal(0.405, np.radians(146)) * 0.008
    root = lambda f: ((f - 0.4) * -0.004, (f - 0.4) * 0.020)
    angle = lambda f: np.radians(38 + 40 * f)
    length = lambda f: 0.094 * spline([0, 0.08, 0.2, 0.4, 0.7, 1], [0.76, 0.90, 0.99, 1.0, 0.86, 0.60], f)
    bend = lambda f: np.radians(18 - 6 * f)

    def place(a, b, f, g):
        z = -0.10 * a + 0.9 * a * a - 0.0045 * (2 * f - 0.8) ** 2 * g + 0.0022 * g**2.5 * np.sin(2 * PI * (1.6 * f + 0.4))
        return origin[0] + b, origin[1] + a, origin[2] + z

    axis = np.array([0.95, -0.08, 0.28])
    return Fin("pelvic", root, angle, length, bend, place, 16, 11), origin, axis / np.linalg.norm(axis)


def _dorsal():
    x1, x2 = 0.352, 0.648
    base = lambda f: x1 + (x2 - x1) * f
    root = lambda f: (base(f), top(base(f)) - 0.010)
    angle = lambda f: np.radians(52 - 24 * f**0.8)
    length = lambda f: 0.010 + 0.070 * spline(
        [0, 0.025, 0.07, 0.16, 0.32, 0.55, 0.8, 0.93, 1], [0.52, 0.88, 1.0, 0.90, 0.68, 0.53, 0.48, 0.52, 0.46], f
    )
    bend = lambda f: np.radians(-16 + 4 * f)

    def place(a, b, f, g):
        # The sheet stands on the back and falls softly to the right.
        x = np.minimum(a, 0.80)
        rise = np.maximum(b - (top(x) - 0.010), 0)
        lean = np.radians(4 + 7 * np.sin(2 * PI * (0.9 * f + 0.02)))
        fall = np.radians(48 + 11 * np.sin(2 * PI * (1.35 * f + 0.3)) + 7 * np.sin(2 * PI * 3.1 * f * f + 1.0) - 14 * f)
        y, z = _curl(rise, lean * np.ones_like(rise), fall * np.ones_like(rise), 0.050)
        return a, y, b - rise + z

    hinge = np.array([x1 + 0.02, 0, float(top(x1 + 0.02)) - 0.006])
    end = np.array([x2, 0, float(top(x2)) - 0.006])
    axis = end - hinge
    return Fin("dorsal", root, angle, length, bend, place, 45, 9), hinge, axis / np.linalg.norm(axis)


def _anal():
    x1, x2 = 0.640, 0.690
    base = lambda f: x1 + (x2 - x1) * f
    low = lambda x: skin(x, np.full_like(np.asarray(x, float), PI))[..., 2]
    root = lambda f: (base(f), -low(base(f)) - 0.009)
    angle = lambda f: np.radians(50 - 20 * f)
    length = lambda f: 0.078 * spline([0, 0.1, 0.25, 0.5, 0.8, 1], [0.66, 0.94, 1.0, 0.80, 0.62, 0.50], f)
    bend = lambda f: np.radians(-12 * np.ones_like(f))

    def place(a, b, f, g):
        start = -low(np.clip(a, x1, x2)) - 0.009
        drop = np.maximum(b - start, 0)
        y, z = _curl(drop, np.zeros_like(drop), np.radians(-46) * np.ones_like(drop), 0.055)
        return a, y + 0.0018 * g**2 * np.sin(2 * PI * 1.6 * f), -(b - drop + z)

    hinge = np.array([x1, 0, -float(root(np.array(0.0))[1])])
    end = np.array([x2, 0, -float(root(np.array(1.0))[1])])
    axis = end - hinge
    return Fin("anal", root, angle, length, bend, place, 15, 11), hinge, axis / np.linalg.norm(axis)


def _caudal():
    # f=0 is the front ray of the upper lobe and f=1 that of the lower lobe.
    side = lambda f: 1 - 2 * f
    root = lambda f: (0.792 - 0.010 * side(f) ** 2, 0.0315 * side(f))
    scale = [0.24]
    angle = lambda f: np.radians(44 * np.sign(side(f)) * np.abs(side(f)) ** 0.86)

    def length(f):
        k = np.abs(side(f))
        upper = scale[0] * spline([0, 0.13, 0.32, 0.52, 0.72, 0.85, 0.92, 0.968, 1], [0.545, 0.565, 0.645, 0.765, 0.890, 0.972, 1.0, 0.93, 0.70], k)
        return upper * np.where(f > 0.5, 0.965, 1.0)

    bend = lambda f: np.radians(-15 * np.sign(side(f)) * smooth(0.0, 0.55, np.abs(side(f))))

    def place(a, b, f, g):
        lobe = np.abs(side(f))
        up = b >= 0
        turn = tail_turn(a, b)
        y, z = b * np.sin(turn), b * np.cos(turn)
        # Each lobe cups. The trailing edge ripples between groups of rays.
        cup = np.sin(PI * np.clip(lobe, 0, 1)) * g**1.6
        z = z + np.where(up, 0.011, 0.008) * cup * np.cos(turn * 0.6)
        ripple = 0.0050 * g**2.2 * np.sin(2 * PI * (3.1 * f + 0.1)) + 0.0024 * g**4 * np.sin(2 * PI * (8.3 * f + 0.35))
        ripple = ripple * smooth(0, 0.3, g)
        return a, y - ripple * np.cos(turn), z + ripple * np.sin(turn)

    fin = Fin("caudal", root, angle, length, bend, place, 57, 21)
    # The tail tip must reach x=1 exactly.
    edge = np.linspace(0, 1, 400)
    for _ in range(12):
        scale[0] *= 1 + (1 - fin.points(edge, np.ones(400))[:, 0].max()) / 0.2
    return fin, np.array([0.785, 0, 0]), np.array([0.0, 0, 1])


def fins():
    made = {}
    for build in (_pectoral, _pelvic, _dorsal, _anal, _caudal):
        fin, hinge, axis = build()
        made[fin.name] = (fin, hinge, axis)
    return made
