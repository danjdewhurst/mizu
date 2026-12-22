"""Paint the koi atlas from the shape functions.

Every texel knows its place on the fish, so scales, pigment and relief agree
with the mesh. Colours are albedo only. The shader adds all light.
"""

import numpy as np

import koi_shape as shape
from koi_shape import PI, bump, mix, smooth

RELIEF_RANGE = 0.0022  # Black to white in koi-detail.webp, in fish lengths.
PAD = 8


# Noise and small helpers -----------------------------------------------------


def _hash(i, j, seed):
    """Return a repeatable random number from 0 to 1 for whole numbers."""
    h = (np.asarray(i).astype(np.int64) * 374761393 + np.asarray(j).astype(np.int64) * 668265263 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & 0xFFFFFF).astype(np.float32) / 0xFFFFFF


def noise(x, y, seed=0):
    """Gradient noise, about -1 to 1."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    ix, iy = ix.astype(np.int64), iy.astype(np.int64)
    ux, uy = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)

    def corner(a, b):
        turn = _hash(ix + a, iy + b, seed) * np.float32(2 * PI)
        return np.cos(turn) * (fx - a) + np.sin(turn) * (fy - b)

    return 1.5 * mix(mix(corner(0, 0), corner(1, 0), ux), mix(corner(0, 1), corner(1, 1), ux), uy)


def fbm(x, y, seed=0, octaves=4):
    total, gain = 0, 1.0
    for k in range(octaves):
        total = total + gain * noise(x * 2**k + 17.3 * k, y * 2**k - 9.1 * k, seed + k)
        gain *= 0.5
    return total


def rgb(*c):
    return np.array(c, np.float32) / 255


def over(base, color, amount):
    return base + (color - base) * np.asarray(amount, np.float32)[..., None]


def blur(a, sigma):
    """Separable blur for a 2D field."""
    n = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    for axis in (0, 1):
        width = [(0, 0), (0, 0)]
        width[axis] = (n, n)
        p = np.pad(a, width, mode="edge")
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            cut = [slice(None), slice(None)]
            cut[axis] = slice(i, i + a.shape[axis])
            out += w * p[tuple(cut)]
        a = out
    return a


# Body fields -----------------------------------------------------------------


class Texels:
    """Texel centres of one atlas rectangle with a clamped border."""

    def __init__(self, name, ss):
        x, y, w, h = shape.RECT[name]
        x1, y1 = max(0, x - PAD), max(0, y - PAD)
        x2, y2 = min(shape.WIDTH, x + w + PAD), min(shape.HEIGHT, y + h + PAD)
        if name == "body":
            y2 = y + h + 6
        self.cut = (slice(y1 * ss, y2 * ss), slice(x1 * ss, x2 * ss))
        a = ((np.arange(x1 * ss, x2 * ss) + 0.5) / ss - x) / w
        b = ((np.arange(y1 * ss, y2 * ss) + 0.5) / ss - y) / h
        self.a, self.b = np.clip(a, 0, 1), np.clip(b, 0, 1)
        self.shape = (len(b), len(a))


def _pitch(x):
    """Length of one scale along the body."""
    return 0.0142 + 0.0032 * smooth(0.17, 0.32, x) - 0.0036 * smooth(0.56, 0.80, x)


def _rows(x):
    """Rows of scales between the back and the lateral line."""
    return 7 - 3 * smooth(0.40, 0.64, x)


class Body:
    """Position, scale lattice and relief for every body texel."""

    def __init__(self, ss):
        px = self.px = Texels("body", ss)
        x0, phi = shape.body_from_uv(px.a, px.b)
        gx, gp = np.meshgrid(x0, phi)
        p = shape.body(gx, gp)
        self.phi = gp.astype(np.float32)
        self.x, self.y, self.z = (p[..., k].astype(np.float32) for k in range(3))
        step = np.hypot(np.diff(p[..., 1], axis=0), np.diff(p[..., 2], axis=0))
        arc = np.concatenate([np.zeros((1, step.shape[1])), np.cumsum(step, 0)])
        columns = np.arange(arc.shape[1])

        def arc_at(angle):
            row = np.interp(angle, phi + np.arange(len(phi)) * 1e-12, np.arange(len(phi)))
            i = int(min(row, len(phi) - 2))
            return arc[i, columns] + (row - i) * (arc[i + 1, columns] - arc[i, columns])

        back = arc_at(0)
        side = np.maximum(arc_at(np.radians(94)) - back, 1e-4)
        self.t = (arc - back).astype(np.float32)  # Signed arc from the back.
        self.T = (self.t / side).astype(np.float32)  # 1 is the lateral line.
        self.side = side.astype(np.float32)
        self.d = (gx - shape.GILL).astype(np.float32)
        self.gill = shape.gill_side(gp).astype(np.float32)
        self.x0 = x0
        # Scales start behind the skull and behind the gill cover.
        fade = mix(0.013, 0.004, self.gill)
        self.scaled = smooth(-0.001, 1, self.d / fade) * (1 - smooth(0.800, 0.826, self.x))
        self._lattice()
        self._relief()

    def _lattice(self):
        table = np.linspace(0, 1, 4000)
        turns = np.concatenate([[0], np.cumsum(np.diff(table) / _pitch(table[1:]))])
        u, v = self.x * 1.0, self.t * 1.0
        a = np.interp(self.x0, table, turns).astype(np.float32)[None]
        rows = _rows(self.x0).astype(np.float32)[None]
        q = self.T * rows
        # Real rows wander a little and no two scales match.
        a = a + 0.22 * noise(u * 14, v * 16, 11) + 0.08 * noise(u * 45, v * 45, 12)
        q = q + 0.15 * noise(u * 13, v * 15, 13) * smooth(0.0, 1.5, np.abs(q)) + 0.035 * noise(u * 50, v * 50, 14)
        near = np.round(q)
        # The front scale lies on top. Of all scales that cover a texel, keep
        # the one whose tip is nearest to the head.
        lead = np.full(self.x.shape, 1e6, np.float32)
        self.behind = np.ones_like(lead)
        self.row, self.ring, self.dq = np.zeros_like(lead), np.zeros_like(lead), np.zeros_like(lead)
        for dj in (-1, 0, 1):
            j = near + dj
            shift = 0.5 * np.mod(j, 2) + 0.02
            dq = q - j - 0.10 * (_hash(j, near * 0, 5) - 0.5)
            wide = np.clip(np.abs(dq) / 0.80, 0, 1)
            edge = -1.05 * (1 - np.sqrt(1 - wide**2))
            first = np.ceil(a - edge - shift)
            for di in (-1, 0, 1):
                i = first + di
                size = 0.24 * (_hash(i, j, 21) - 0.5)
                tip = i + shift + size
                behind = tip + edge * (1 + 0.20 * (_hash(i, j, 22) - 0.5)) - a
                hit = (behind >= 0) & (wide < 1) & (tip < lead)
                lead = np.where(hit, tip, lead)
                self.behind = np.where(hit, np.minimum(behind, 1.2), self.behind)
                self.row = np.where(hit, j, self.row)
                self.ring = np.where(hit, i + shift, self.ring)
                self.dq = np.where(hit, dq, self.dq)
        self.id1 = _hash(self.ring * 2, self.row, 31)
        self.id2 = _hash(self.ring * 2, self.row, 32)
        pitch = _pitch(self.x0).astype(np.float32)[None]
        self.pitch = pitch
        self.cx = self.x + (self.ring - 0.45 - a) * pitch
        self.cT = self.T + (self.row - q) / rows
        self.lateral = np.abs(np.abs(self.row) - np.round(rows)) < 0.5

    def _relief(self):
        x, a, d, y = self.x, np.abs(self.phi), self.d, np.abs(self.y)
        up = self.z > -0.012
        e = self.behind
        # A scale rises to a rounded free edge and dips under its neighbour.
        rise = (1 - 0.80 * np.minimum(e, 1.1)) * smooth(-0.02, 0.15, e)
        rise = rise - 0.10 * self.dq**2 + 0.05 * np.cos(self.dq * 34) * smooth(0.1, 0.5, e)
        tone = 0.85 + 0.35 * self.id1
        h = 0.00046 * (rise * tone - 0.45) * self.scaled * (1 - 0.35 * smooth(0.60, 0.80, x))
        h = h - 0.00030 * self.lateral * bump(self.dq, 0, 0.09) * smooth(0.08, 0.2, e) * (1 - smooth(0.4, 0.55, e)) * self.scaled
        bare = self.bare = (1 - self.scaled) * (x < 0.4)
        # Gill cover: a thin lip, a deep slot and a second plate in front.
        step = smooth(-0.0012, 0.0012, d)
        lip = 0.0009 * np.exp(np.minimum(d, 0) / 0.006)
        slot = -0.0012 * np.exp(-np.maximum(d, 0) / 0.0045)
        h = h + self.gill * mix(lip, slot, step)
        h = h - 0.00035 * (1 - self.gill) * bump(d, 0.001, 0.004) * smooth(2.0, 1.4, a)
        plate = 0.128 - 0.055 * ((a - 1.75) / 1.0) ** 2
        cheek = smooth(np.radians(56), np.radians(74), a) * smooth(2.6, 2.2, a)
        fold = x - plate
        h = h + cheek * (0.0005 * np.exp(np.minimum(fold, 0) / 0.007) * (1 - smooth(-0.001, 0.0015, fold)) - 0.0004 * np.exp(-np.maximum(fold, 0) / 0.006) * smooth(-0.001, 0.0015, fold))
        fan = np.arctan2(a - 1.32, (x - 0.128) * 14)
        h = h + 0.00007 * np.sin(fan * 34 + 2 * noise(x * 40, a * 5, 3)) * self.gill * smooth(0.002, 0.014, fold) * smooth(0, -0.004, d)
        # Nostrils: two openings on each side with a skin flap between them.
        rear = np.hypot((x - 0.0405) / 0.0038, (y - 0.0238) / 0.0042)
        flap = np.hypot((x - 0.0375) / 0.0032, (y - 0.0226) / 0.0040)
        front = np.hypot((x - 0.0335) / 0.0019, (y - 0.0218) / 0.0024)
        slit = smooth(1.15, 0.65, rear) * smooth(0.75, 1.2, flap)
        self.nostril = np.maximum(slit, 0.55 * smooth(1.25, 0.4, front)) * up * (a < 1.5)
        self.flap = smooth(1.3, 0.5, flap) * up * (a < 1.5)
        h = h - 0.0010 * slit * up - 0.0006 * smooth(1.3, 0.3, front) * up + 0.00015 * self.flap
        # Lips, eye rim, skull seams and the pores of the head.
        jaw = smooth(1.95, 1.5, a)
        self.lip = bump(x + 0.0012 * noise(x * 0, a * 5, 8), 0.0125, 0.0026) * jaw * (0.6 + 0.4 * noise(x * 0, a * 3, 7))
        h = h - 0.00022 * self.lip - 0.0010 * bump(x, 0.004, 0.005) * bump(a, 1.98, 0.10)
        eye = shape.skin(shape.EYE_X, shape.EYE_PHI)
        self.eye = np.sqrt((x - eye[0]) ** 2 + (y - eye[1]) ** 2 + (self.z - eye[2]) ** 2)
        h = h + 0.0006 * bump(self.eye, 0.0118, 0.0018) - 0.0005 * bump(self.eye, 0.0158, 0.0022)
        broken = smooth(-0.2, 0.7, noise(x * 55, y * 55, 6))
        h = h - 0.00012 * bare * broken * bump(self.y + 0.0012 * noise(x * 40, 0 * x, 4), 0.0, 0.0016) * bump(x, 0.115, 0.030) * up
        arch = 0.030 + 0.16 * (x - 0.09) + 0.0040 * noise(x * 42, np.sign(self.y) * 3, 9)
        h = h - 0.00012 * bare * broken * bump(y, arch, 0.0022) * smooth(0.075, 0.09, x) * smooth(0.155, 0.135, x) * (a < 1.3)
        cell_x, cell_t = np.floor(x * 230), np.floor(self.t * 230)
        dot = np.hypot(x * 230 - cell_x - 0.5, self.t * 230 - cell_t - 0.5)
        near_eye = np.maximum(bump(self.eye, 0.0195, 0.0030), bump(y, arch, 0.0035) * smooth(0.06, 0.08, x) * (x < 0.15))
        pore = smooth(0.30, 0.10, dot) * (_hash(cell_x, cell_t, 41) > 0.80) * near_eye * bare
        self.pore = pore
        h = h - 0.00009 * pore
        h = h + 0.00005 * fbm(x * 190, self.t * 190, 51, 3) * mix(1.0, 0.6, self.scaled)
        self.height = h


# Pigment ---------------------------------------------------------------------


def plates(specs, seed, rough=1.0, power=2.6):
    """Join tilted ovals into plates. The value is a distance: inside is > 0."""

    def field(x, T):
        t = T * 0.135
        # Plates have softer outlines on the smooth head than on the scales.
        small = rough * (0.30 + 0.70 * smooth(0.13, 0.19, x))
        wx = x + rough * 0.0130 * noise(x * 17, t * 17, seed) + small * 0.0050 * noise(x * 46, t * 46, seed + 1)
        wt = t + rough * 0.0150 * noise(x * 17, t * 17, seed + 2) + small * 0.0060 * noise(x * 46, t * 46, seed + 3)
        best = np.full(np.broadcast(x, T).shape, -1, np.float32)
        for cx, ct, rx, rt, turn, sign in specs:
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            dx, dt = wx - cx, wt - ct
            p, q = np.abs(dx * c + dt * s) / rx, np.abs(dt * c - dx * s) / rt
            inside = (1 - (p**power + q**power) ** (1 / power)) * min(rx, rt)
            if sign > 0:
                # Joined ovals flow into each other without a sharp notch.
                near = np.clip(0.5 + 0.5 * (inside - best) / 0.010, 0, 1)
                best = mix(best, inside, near) + 0.010 * near * (1 - near)
            else:
                best = np.minimum(best, -inside)
        return best

    return field


def lay(body, field, soft=0.0022, grain=0.004, seed=71, follow=1.0):
    """Return the pigment cover and the sashi, the veiled front edge.

    A scale takes pigment as a whole, so the plate edge follows the scales. At
    the front edge a clear scale lies over a coloured one and veils it.
    """
    fine = 0.0016 * noise(body.x * 120, body.t * 120, seed + 1) + 0.0010 * noise(body.x * 260, body.t * 260, seed + 2)
    fine = fine * (0.45 + 0.55 * body.scaled)
    exact = field(body.x, body.T) + fine
    own = follow * (0.35 + 0.65 * smooth(0.15, 0.6, _hash(body.ring * 2, body.row, seed + 3)))
    whole = mix(exact, field(body.cx, body.cT) + grain * (_hash(body.ring * 2, body.row, seed) - 0.5), own)
    whole = smooth(-soft, soft, whole)
    skin = smooth(-0.0018, 0.0018, exact)
    cover = mix(skin, whole, body.scaled)
    ahead = smooth(-soft, soft, field(body.cx + body.pitch * 1.0, body.cT))
    veil = np.clip(ahead - whole, 0, 1) * smooth(0.85, 0.05, body.behind) * body.scaled
    front = np.clip(smooth(-0.0065, 0.001, field(body.x + 0.003, body.T) + fine) - skin, 0, 1) * body.bare
    return blur(cover.astype(np.float32), 0.8), blur((veil + 0.6 * front).astype(np.float32), 1.0)


def white_skin(body):
    """Warm white skin. Each scale is a little darker where it is covered."""
    x, T = body.x, np.abs(body.T)
    c = np.broadcast_to(rgb(233, 227, 217), (*x.shape, 3)).copy()
    slow = fbm(x * 9, body.t * 9, 61, 3)
    c = over(c, rgb(240, 236, 230), smooth(-0.3, 0.9, slow) * 0.6)
    c = over(c, rgb(219, 211, 206), smooth(0.1, 1.2, -slow) * 0.5)
    s = body.scaled
    e = body.behind
    c = over(c, rgb(178, 176, 184), s * smooth(0.40, 1.02, e) * (0.28 + 0.28 * body.id2))
    c = over(c, rgb(249, 246, 240), s * smooth(0.42, 0.05, e) * (0.20 + 0.35 * body.id1))
    c = over(c, rgb(214, 205, 200), s * (body.id2 > 0.86) * 0.35)
    # Blood and fat below the skin give faint pink and cream clouds.
    c = over(c, rgb(238, 212, 200), smooth(0.25, 1.1, fbm(x * 15, body.t * 15, 63, 3)) * 0.34)
    c = over(c, rgb(238, 226, 200), smooth(0.25, 1.1, fbm(x * 13, body.t * 13, 64, 3)) * 0.38)
    c = over(c, rgb(204, 208, 216), smooth(0.35, 0.0, T) * s * 0.20)
    # The belly has thin pale skin.
    c = over(c, rgb(240, 236, 230), smooth(1.15, 1.7, T) * 0.7)
    # The head is thin skin over bone: cream on top, pink at the lips.
    bare = body.bare
    c = over(c, rgb(234, 222, 203), bare * smooth(0.02, 0.07, x) * (0.50 - 0.22 * smooth(0.10, 0.16, x)))
    c = over(c, rgb(205, 206, 208), bare * bump(x, 0.112, 0.032) * bump(T, 0.0, 0.42) * 0.42)
    c = over(c, rgb(232, 198, 182), smooth(0.050, 0.002, x + 0.008 * noise(x * 50, body.t * 50, 67)) * 0.60)
    c = over(c, rgb(226, 190, 178), body.gill * bump(body.d, -0.006, 0.011) * 0.42)
    c = over(c, rgb(222, 200, 188), bare * smooth(0.25, 1.1, fbm(x * 60, body.t * 60, 66, 3)) * 0.35)
    # Fine vessels show through the thin skin of the head and the throat.
    vessel = 1 - np.abs(fbm(x * 38, body.t * 38, 68, 4))
    c = over(c, rgb(214, 158, 146), smooth(0.95, 1.0, vessel) * bare * smooth(0.0, 0.8, noise(x * 22, body.t * 22, 69)) * 0.38)
    return c


def finish_head(body, c, dark, tint):
    """Add the parts of the head that every variety shares."""
    c = over(c, dark, body.nostril * 0.62)
    c = over(c, tint, body.flap * 0.25 * (1 - body.nostril))
    c = over(c, dark, body.gill * smooth(-0.0004, 0.0012, body.d) * np.exp(-np.maximum(body.d, 0) / 0.0030) * 0.62)
    c = over(c, tint, bump(body.eye, 0.0128, 0.0026) * 0.35)
    c = over(c, dark, smooth(0.0112, 0.0092, body.eye) * 0.85)
    c = over(c, tint, body.lip * 0.22 + body.pore * 0.25)
    c = over(c, dark, bump(body.x, 0.0035, 0.004) * bump(np.abs(body.phi), 1.98, 0.08) * 0.6)
    return c


def red_pigment(body):
    x, e, s = body.x, body.behind, body.scaled
    slow = fbm(x * 11, body.t * 11, 81, 3)
    c = np.broadcast_to(rgb(198, 55, 22), (*x.shape, 3)).copy()
    c = over(c, rgb(219, 92, 40), smooth(0.0, 1.0, slow) * 0.6)
    c = over(c, rgb(176, 40, 22), smooth(0.0, 1.0, -slow) * 0.6)
    c = over(c, rgb(154, 32, 18), s * smooth(0.42, 1.02, e) * (0.28 + 0.34 * body.id2))
    c = over(c, rgb(230, 106, 52), s * smooth(0.40, 0.04, e) * (0.10 + 0.40 * body.id1))
    c = over(c, rgb(210, 74, 32), body.bare * 0.55)
    c = over(c, rgb(226, 120, 72), smooth(0.75, 1.35, np.abs(body.T)) * 0.55)
    return over(c, rgb(186, 48, 24), 0.35 * smooth(0.2, 1.2, fbm(x * 90, body.t * 90, 85, 3)))


def paint_red(body, c, field, seed=71):
    cover, veil = lay(body, field, seed=seed)
    # Thin pigment lets some white skin show through.
    thin = 0.97 - 0.13 * smooth(0.1, 1.1, fbm(body.x * 24, body.t * 24, seed + 5, 3))
    c = over(c, rgb(201, 158, 156), veil * 0.55)
    return over(c, red_pigment(body), cover * thin)


KOHAKU = plates(
    [
        # x, side, half length, half width, tilt, add or cut
        (0.098, 0.004, 0.049, 0.043, 6, 1),
        (0.132, -0.030, 0.026, 0.034, -20, 1),
        (0.082, 0.036, 0.020, 0.022, 30, 1),
        (0.245, 0.020, 0.062, 0.078, -14, 1),
        (0.330, -0.030, 0.038, 0.050, 18, 1),
        (0.205, -0.070, 0.020, 0.030, 0, -1),
        (0.478, 0.030, 0.052, 0.062, 16, 1),
        (0.540, -0.018, 0.030, 0.046, -20, 1),
        (0.690, 0.000, 0.040, 0.090, 10, 1),
        (0.655, -0.062, 0.022, 0.030, 0, -1),
    ],
    101,
)
SANKE = plates(
    [
        (0.092, 0.000, 0.043, 0.040, 6, 1),
        (0.126, 0.026, 0.028, 0.032, -15, 1),
        (0.262, -0.018, 0.066, 0.070, 12, 1),
        (0.322, 0.040, 0.028, 0.040, 0, 1),
        (0.500, 0.012, 0.060, 0.064, -18, 1),
        (0.455, -0.062, 0.022, 0.030, 0, 1),
        (0.700, 0.004, 0.032, 0.080, -8, 1),
    ],
    131,
)
SUMI = plates(
    [
        (0.212, 0.046, 0.024, 0.017, 24, 1),
        (0.232, 0.060, 0.014, 0.020, 0, 1),
        (0.356, -0.030, 0.030, 0.015, -16, 1),
        (0.374, -0.046, 0.013, 0.018, 0, 1),
        (0.436, 0.056, 0.022, 0.018, 14, 1),
        (0.580, -0.036, 0.025, 0.018, -22, 1),
        (0.628, 0.034, 0.018, 0.018, 24, 1),
        (0.262, -0.098, 0.018, 0.016, 0, 1),
    ],
    161,
    rough=0.9,
    power=2.2,
)
TANCHO = plates([(0.1000, 0.0, 0.0315, 0.0365, 0, 1)], 193, rough=0.16, power=2.0)


def paint_body(body, fish):
    if fish == "ogon":
        return ogon_body(body)
    c = white_skin(body)
    dark, tint = rgb(84, 58, 52), rgb(206, 160, 146)
    if fish == "tancho":
        # A trace of blue-grey in the scales sets off the red spot.
        c = over(c, rgb(214, 217, 222), 0.16 * body.scaled)
        c = paint_red(body, c, TANCHO, 75)
    else:
        c = paint_red(body, c, KOHAKU if fish == "kohaku" else SANKE)
    if fish == "sanke":
        cover, veil = lay(body, SUMI, soft=0.0014, grain=0.006, seed=78, follow=0.55)
        ink = np.broadcast_to(rgb(26, 26, 30), c.shape).copy()
        ink = over(ink, rgb(58, 60, 70), body.scaled * smooth(0.30, 0.03, body.behind) * (0.15 + 0.4 * body.id1))
        ink = over(ink, rgb(14, 14, 18), body.scaled * smooth(0.5, 1.0, body.behind) * 0.7)
        c = over(c, rgb(126, 132, 148), veil * 0.60)
        c = over(c, ink, cover * (0.97 - 0.12 * smooth(0, 1, fbm(body.x * 40, body.t * 40, 79, 3))))
    return finish_head(body, c, dark, tint)


def ogon_body(body):
    x, T, e, s = body.x, np.abs(body.T), body.behind, body.scaled
    slow = fbm(x * 8, body.t * 8, 91, 3)
    c = np.broadcast_to(rgb(212, 154, 50), (*x.shape, 3)).copy()
    c = over(c, rgb(226, 176, 76), smooth(0.0, 1.0, slow) * 0.6)
    c = over(c, rgb(186, 124, 34), smooth(0.0, 1.0, -slow) * 0.55)
    # Fukurin: bright skin rims the scales and draws a net.
    c = over(c, rgb(142, 88, 22), s * smooth(0.36, 1.0, e) * (0.42 + 0.30 * body.id2))
    c = over(c, rgb(248, 214, 126), s * smooth(0.36, 0.05, e) * (0.34 + 0.40 * body.id1))
    c = over(c, rgb(168, 116, 38), s * (body.id2 > 0.84) * 0.30)
    c = over(c, rgb(232, 204, 138), smooth(0.7, 1.5, T) * 0.75)
    # A clear head has no marks.
    bare = body.bare
    c = over(c, rgb(230, 182, 84), bare * 0.70)
    c = over(c, rgb(238, 206, 134), bare * bump(x, 0.105, 0.035) * bump(T, 0, 0.45) * 0.5)
    c = over(c, rgb(222, 168, 108), smooth(0.034, 0.004, x) * 0.5)
    c = over(c, rgb(206, 158, 72), bare * smooth(0.2, 1.1, fbm(x * 60, body.t * 60, 96, 3)) * 0.35)
    return finish_head(body, c, rgb(88, 56, 26), rgb(196, 142, 72))


# Fins ------------------------------------------------------------------------

# rays, membrane opacity in the middle and at the edge, notch depth
FIN_STYLE = {
    "pectoral": (17, 0.74, 0.46, 0.040),
    "pelvic": (9, 0.72, 0.46, 0.040),
    "dorsal": (20, 0.78, 0.54, 0.060),
    "anal": (7, 0.72, 0.48, 0.050),
    "caudal": (23, 0.74, 0.42, 0.050),
}


class FinTexels:
    """Opacity, ray mask and relief of one fin in ray coordinates."""

    def __init__(self, fin, ss):
        name = fin.name
        rays, middle, end, notch = FIN_STYLE[name]
        seed = 200 + 10 * list(FIN_STYLE).index(name)
        px = self.px = Texels(name, ss)
        f, g = np.meshgrid(px.a, px.b)
        f, g = f.astype(np.float32), g.astype(np.float32)
        self.f, self.g = f, g
        # World distance across the rays keeps their width natural.
        cf, cg = np.meshgrid(np.linspace(0, 1, 161), np.linspace(0, 1, 41))
        p = fin.points(cf, cg)
        gap = np.linalg.norm(np.gradient(p, 1 / 160, axis=1), axis=-1)
        i, k = np.clip(f * 160, 0, 159.999), np.clip(g * 40, 0, 39.999)
        i0, k0 = i.astype(int), k.astype(int)
        i, k = i - i0, k - k0
        across = mix(mix(gap[k0, i0], gap[k0, i0 + 1], i), mix(gap[k0 + 1, i0], gap[k0 + 1, i0 + 1], i), k).astype(np.float32)

        u = f * rays + 0.10 * noise(f * rays * 0.7, g * 2.2, seed) * smooth(0.1, 0.7, g)
        ray = np.clip(np.floor(u), 0, rays - 1)
        c = u - ray - 0.5
        split1 = 0.34 + 0.16 * _hash(ray, ray * 0, seed + 1)
        split2 = 0.64 + 0.14 * _hash(ray, ray * 0 + 1, seed + 1)
        first = 0.235 * smooth(0, 0.42, g - split1)
        second = 0.115 * smooth(0, 0.34, g - split2)
        d = np.abs(np.abs(np.abs(c) - first) - second)
        width = 0.00082 * mix(1.35, 0.62, g)
        spread = np.maximum(across / rays, 1e-5)
        line = np.exp(-((d * spread / width) ** 2))
        # The front edge is a stout ray without branches.
        lead = np.exp(-(((f * across - 0.0016) / 0.0017) ** 2)) * mix(1.0, 0.55, g)
        if name == "caudal":
            lead = np.maximum(lead, np.exp(-((((1 - f) * across - 0.0016) / 0.0017) ** 2)) * mix(1.0, 0.55, g))
        self.rays = np.clip(np.maximum(line, lead), 0, 1)

        folds = noise(f * 7, g * 0.9, seed + 2) + 0.5 * noise(f * 17, g * 1.4, seed + 3)
        root = smooth(0.0, 0.42, g)
        sheet = mix(0.98, middle, root) + (end - middle) * smooth(0.35, 1.0, g)
        sheet = sheet * (1 + 0.20 * folds * root)
        solid = mix(1.0, min(end + 0.42, 0.95), smooth(0.1, 1.0, g))
        alpha = mix(sheet, solid, self.rays * 0.72)

        # The free edge dips between rays and has a few small tears.
        edge = 0.968 + 0.014 * noise(f * 9, 0 * f, seed + 4) + 0.007 * noise(f * 37, 0 * f, seed + 5)
        edge = edge - 0.005 * (np.abs(c) * 2) ** 2
        between = np.round(u)
        tear = _hash(between, between * 0 + 7, seed + 6)
        reach = (u - between) * spread
        edge = edge - notch * np.clip((tear - 0.66) * 3, 0, 1) * np.exp(-np.abs(reach) / (0.0010 + 0.0016 * tear))
        alpha = alpha * smooth(0, 0.016, edge - g)
        side = 0.0011 / np.maximum(across, 1e-5)
        alpha = alpha * smooth(0, side, f) * smooth(0, side, 1 - f)
        solid_root = 1 - smooth(0.03, 0.16, g)
        if name == "caudal":
            # Flesh runs out over the first part of the tail rays.
            run = g * fin.length(px.a).astype(np.float32)[None]
            solid_root = np.maximum(solid_root, 0.96 * (1 - smooth(0.022, 0.066, run + 0.006 * noise(f * 23, g * 2, seed + 8))))
        self.alpha = np.clip(np.maximum(alpha, solid_root * smooth(0, side, f) * smooth(0, side, 1 - f)), 0, 1)
        self.folds = folds
        joints = 0.5 + 0.5 * np.cos(g * 170 + 6 * _hash(ray, ray * 0 + 2, seed))
        self.height = 0.00046 * (self.rays * (0.9 + 0.1 * joints) - 0.35) + 0.00018 * folds * root
        self.name = name


def paint_fin(t, fish):
    f, g = t.f, t.g
    if fish == "ogon":
        root, ray, sheet = rgb(212, 160, 62), rgb(240, 212, 142), rgb(226, 196, 122)
        flush, flush_amount = rgb(202, 142, 44), 0.55
    else:
        root, ray, sheet = rgb(236, 228, 218), rgb(248, 245, 239), rgb(230, 230, 227)
        flush, flush_amount = rgb(226, 178, 160), 0.38
    c = mix(sheet, ray, t.rays[..., None] * 0.85)
    c = over(c, root, smooth(0.40, 0.02, g))
    if t.name == "caudal" and fish != "ogon":
        c = over(c, rgb(238, 234, 228), smooth(0.42, 0.18, g) * bump(f, 0.5, 0.34) * 0.8)
    c = over(c, flush, flush_amount * smooth(0.34, 0.20, g) * smooth(0.0, 0.16, g) * (0.6 + 0.4 * noise(f * 8, g * 3, 301)))
    c = over(c, sheet * 0.93, smooth(0.0, 1.0, -t.folds) * 0.5)
    if fish == "sanke" and t.name in ("pectoral", "caudal"):
        # A few rays carry black pigment, as in good Sanke.
        for at, wide, start, stop in ((0.36, 0.020, 0.04, 0.62), (0.47, 0.013, 0.02, 0.44), (0.63, 0.016, 0.05, 0.52)):
            drift = at + 0.012 * noise(g * 5, g * 0 + at * 9, 311)
            streak = smooth(1, 0.35, np.abs(f - drift) / (wide * mix(1.6, 0.8, g))) * smooth(start - 0.05, start + 0.06, g) * smooth(stop, stop - 0.22, g)
            c = over(c, rgb(44, 43, 50), streak * (0.55 + 0.35 * t.rays) * (0.9 if t.name == "pectoral" else 0.75))
    if fish == "kohaku" and t.name == "dorsal":
        blush = smooth(0.30, 0.38, f) * smooth(0.66, 0.56, f) * smooth(0.55, 0.05, g)
        c = over(c, rgb(214, 96, 58), blush * 0.75)
    if fish == "sanke" and t.name == "dorsal":
        blush = smooth(0.34, 0.42, f) * smooth(0.72, 0.62, f) * smooth(0.55, 0.05, g)
        c = over(c, rgb(214, 96, 58), blush * 0.7)
        c = over(c, rgb(48, 47, 54), smooth(1, 0.4, np.abs(f - 0.20) / 0.05) * smooth(0.7, 0.2, g) * 0.75)
    return c


def paint_eye(px, fish):
    a, b = np.meshgrid(px.a, px.b)
    x, y = (a - 0.5) / 0.49, (0.5 - b) / 0.49
    r, turn = np.hypot(x, y), np.arctan2(y, x)
    gold = fish == "ogon"
    skin = rgb(214, 168, 88) if gold else rgb(226, 208, 194)
    c = np.broadcast_to(skin, (*r.shape, 3)).copy()
    ragged = 0.02 * noise(np.cos(turn) * 4, np.sin(turn) * 4, 402)
    iris = mix(rgb(196, 176, 128), rgb(222, 206, 164), (0.5 + 0.5 * noise(turn * 9, r * 3, 401))[..., None])
    iris = over(iris, rgb(118, 82, 44), smooth(0.0, 0.8, y / np.maximum(r, 1e-3)) * 0.55)
    iris = over(iris, rgb(70, 50, 34), smooth(0.54, 0.47, r) * 0.6)
    c = over(c, rgb(52, 44, 42), smooth(0.94, 0.84, r) * 0.80)
    c = over(c, iris, smooth(0.82, 0.77, r + ragged))
    c = over(c, rgb(30, 25, 24), bump(r, 0.79, 0.030) * 0.8)
    c = over(c, rgb(9, 9, 11), smooth(0.50, 0.46, r + ragged - 0.02 * x))
    return c


def paint_barbel(px, fish):
    a, b = np.meshgrid(px.a, px.b)
    base, tip = (rgb(214, 162, 74), rgb(236, 204, 136)) if fish == "ogon" else (rgb(226, 194, 180), rgb(238, 226, 214))
    c = mix(base, tip, smooth(0.0, 0.7, a)[..., None])
    return over(c, base * 0.85, 0.4 * smooth(0.1, 0.9, noise(a * 14, b * 3, 411)))


# Atlas -----------------------------------------------------------------------


def _shrink(a, ss):
    if ss == 1:
        return a
    h, w = a.shape[0] // ss, a.shape[1] // ss
    return a.reshape(h, ss, w, ss, *a.shape[2:]).mean((1, 3))


def _to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def paint(ss=2, varieties=("kohaku", "ogon", "sanke", "tancho")):
    """Return {name: RGBA bytes} and the relief as grey bytes, at half the atlas size."""
    size = (shape.HEIGHT * ss, shape.WIDTH * ss)
    body = Body(ss)
    sheets = [FinTexels(fin, ss) for fin, _, _ in shape.fins().values()]
    eye, barbel = Texels("eye", ss), Texels("barbel", ss)
    alpha = np.zeros(size, np.float32)
    relief = np.zeros(size, np.float32)
    alpha[body.px.cut] = alpha[eye.cut] = alpha[barbel.cut] = 1
    relief[body.px.cut] = body.height
    for t in sheets:
        alpha[t.px.cut] = t.alpha
        relief[t.px.cut] = t.height
    grey = np.clip(_shrink(relief, ss * 2) / RELIEF_RANGE + 0.5, 0, 1)
    print("relief spans", relief.min().round(5), relief.max().round(5))
    out = {"detail": np.round(grey * 255).astype(np.uint8)}
    cover = np.round(np.clip(_shrink(alpha, ss * 2), 0, 1) * 255).astype(np.uint8)
    for fish in varieties:
        c = np.broadcast_to(rgb(226, 196, 122) if fish == "ogon" else rgb(228, 226, 222), (*size, 3)).astype(np.float32).copy()
        c[body.px.cut] = paint_body(body, fish)
        for t in sheets:
            c[t.px.cut] = paint_fin(t, fish)
        c[eye.cut] = paint_eye(eye, fish)
        c[barbel.cut] = paint_barbel(barbel, fish)
        c = _to_srgb(_shrink(_to_linear(np.clip(c, 0, 1)), ss * 2))
        out[fish] = np.dstack([np.round(np.clip(c, 0, 1) * 255).astype(np.uint8), cover])
    return out
