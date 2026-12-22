const { sin, cos, atan2, exp, abs, hypot, PI, random } = Math
const tau = PI * 2
export const clamp = (x, m = -1, M = 1) => Math.max(m, Math.min(M, x))
const angle = (x) => atan2(sin(x), cos(x))
const ease = (s, dt) => 1 - exp(-s * dt)
const range = (lo, hi) => lo + (hi - lo) * random()

// Finite difference wave equation, fixed timestep and nearly square cells.
// The renderer turns these heights into refraction, reflections and caustics.
class Water {
  constructor(width, height) {
    const cell = Math.max(4.15, Math.max(width, height) / 480)
    this.w = Math.ceil(width / cell)
    this.h = Math.ceil(height / cell)
    this.sx = this.w / width
    this.sy = this.h / height
    this.now = new Float32Array(this.w * this.h)
    this.prev = this.now.slice()
    this.acc = 0
  }
  pulse(x, y, power, radius = 4.4) {
    const { w, h, prev } = this
    // A wider push moves more water, so scale it to keep the same ripple.
    power *= 9 / (radius * radius + 2)
    const cx = x * this.sx,
      cy = y * this.sy
    for (let j = Math.max(1, Math.floor(cy - radius)); j < Math.min(h - 1, cy + radius); j++) {
      for (let i = Math.max(1, Math.floor(cx - radius)); i < Math.min(w - 1, cx + radius); i++) {
        const d = ((cx - i) ** 2 + (cy - j) ** 2) / (radius * radius)
        if (d < 1) prev[i + j * w] -= power * (1 - d) ** 3
      }
    }
  }
  // The slope at a point, for things that float.
  slope(x, y) {
    const { w, h, now } = this
    const i = clamp(Math.floor(x * this.sx), 1, w - 2) + clamp(Math.floor(y * this.sy), 1, h - 2) * w
    return [now[i + 1] - now[i - 1], now[i + w] - now[i - w]]
  }
  step(dt) {
    this.acc += dt * 79
    const { w, h } = this
    while (this.acc >= 1) {
      this.acc--
      const a = this.now,
        b = this.prev
      for (let y = 1; y < h - 1; y++) {
        const end = (y + 1) * w - 1
        for (let i = y * w + 1; i < end; i++) {
          const lap = a[i - 1] + a[i + 1] + a[i - w] + a[i + w] - 4 * a[i]
          b[i] = a[i] + 0.976 * (a[i] - b[i]) + 0.457 * lap
        }
      }
      this.prev = a
      this.now = b
    }
  }
}

class Vertices {
  constructor(n) {
    this.data = new Float32Array(n)
    this.length = 0
  }
  view() {
    return this.data.subarray(0, this.length)
  }
  point(x, y, size, kind, rotation, opacity) {
    const k = this.length,
      a = this.data
    a[k] = x
    a[k + 1] = y
    a[k + 2] = size
    a[k + 3] = kind
    a[k + 4] = rotation
    a[k + 5] = opacity
    this.length += 6
  }
  vertex(x, y, u, v, z) {
    const k = this.length,
      a = this.data
    a[k] = x
    a[k + 1] = y
    a[k + 2] = u
    a[k + 3] = v
    a[k + 4] = z
    this.length += 5
  }
  quad(a, b, c, d, z) {
    this.vertex(...a, z)
    this.vertex(...b, z)
    this.vertex(...c, z)
    this.vertex(...c, z)
    this.vertex(...b, z)
    this.vertex(...d, z)
  }
}

// The renderer sizes its spine texture from these.
export const joints = 42
export const shoal = 5
class Koi {
  constructor(i, [u, v, heading, len, skin, curve], w, h) {
    this.id = i
    this.x = w * u
    this.y = h * v
    this.dir = heading
    this.len = len
    this.skin = skin
    this.phase = i * 2.07 + 1
    this.pace = 39 + i * 3
    this.bones = Float32Array.from({ length: joints + 1 }, (_, k) => heading + curve * (k / joints) ** 1.65)
    this.target = null
    this.next = 2 + i * 0.77
    this.ring = 0.6 + i * 0.63
    this.tail = [0, 0]
    this.trail = new Float32Array(30 * 3)
    this.tip = 0
    this.lastSpark = 0
    this.effort = 0.5
    this.roll = this.pitch = this.fold = 0
    this.stroke = 0.3
    this.turn = 0
    // Greater values place a koi closer to the surface.
    this.level = [0.95, 0.93, 0.75, 0.95, 0.82][i]
    this.depth = this.level
  }
  swim(world, dt) {
    const { w, h, nx, ny, t, food, school, wave } = world
    const drive = hypot(nx, ny)
    let gx,
      gy,
      meal,
      near = Infinity
    // Each school member has a preferred lane. Only the closest fish
    // pursue one piece of food, so the others fan out around them.
    meal = this.meal
    if (meal) {
      near = hypot(this.x - meal.x, this.y - meal.y)
      gx = meal.x
      gy = meal.y
      if (near < 39) {
        food.splice(food.indexOf(meal), 1)
        wave.pulse(gx, gy, 1.24)
        world.bubbles(gx, gy, 6)
        world.note(gx / w, 0.24)
        this.next = 0
      }
    } else if (drive > 0.07) {
      const a = (this.id * tau) / shoal + t * 0.27
      const rx = Math.min(w * 0.235, 285),
        ry = Math.min(h * 0.235, 285)
      gx = w * 0.5 + nx * (w * 0.5 - rx - 80) + cos(a) * rx
      gy = h * 0.5 + ny * (h * 0.5 - ry - 80) + sin(a) * ry
      this.next = 0
    } else {
      if (t > this.next || (this.target && hypot(this.x - this.target[0], this.y - this.target[1]) < 75)) {
        this.next = t + range(3, 7)
        const a = this.dir + range(-1.35, 1.35)
        this.target = [
          clamp(this.x + cos(a) * 490, w * 0.18, w * 0.82),
          clamp(this.y + sin(a) * 490, h * 0.19, h * 0.81),
        ]
      }
      gx = this.target?.[0] ?? this.x + cos(this.dir) * 200
      gy = this.target?.[1] ?? this.y + sin(this.dir) * 200
    }
    let tx = gx - this.x,
      ty = gy - this.y
    const dist = hypot(tx, ty) || 1
    tx /= dist
    ty /= dist
    // Look ahead, then steer and brake before contact with a bank or a neighbour.
    const hx = cos(this.dir),
      hy = sin(this.dir)
    let brake = 1
    for (const other of school) {
      if (other === this) continue
      const sx = cos(other.dir),
        sy = sin(other.dir)
      for (let k = 0; k < 3; k++) {
        const dx = this.x - other.x + sx * k * 96,
          dy = this.y - other.y + sy * k * 96
        const d2 = dx * dx + dy * dy
        const space = k ? 165 : 225
        if (d2 >= space * space) continue
        const d = Math.sqrt(d2) || 1
        const towards = -(dx * hx + dy * hy) / d
        const f = (1 - d / space) * (k ? 0.95 : 3.3) * (meal ? 0.65 : 1)
        tx += (dx / d) * f
        ty += (dy / d) * f
        if (!k && towards > 0.18 && d < 148) brake = Math.min(brake, clamp((d - 65) / 83, 0.18, 1))
      }
    }
    if (!meal && food.length) {
      const dx = this.x - food[0].x,
        dy = this.y - food[0].y
      const d = hypot(dx, dy) || 1
      const force = clamp(1 - d / 290, 0, 1) * 2.6
      tx += (dx / d) * force
      ty += (dy / d) * force
    }
    const border = meal ? 40 : 154
    const ahead = Math.min(89, this.pace * 0.48)
    const ex = this.x + hx * ahead,
      ey = this.y + hy * ahead
    const force = (a, b) => clamp(1 - a / border, 0, 2) - clamp(1 - (b - a) / border, 0, 2)
    tx += force(ex, w) * (meal ? 0.6 : 2.2)
    ty += force(ey, h) * (meal ? 0.6 : 2.2)
    const err = angle(atan2(ty, tx) - this.dir)
    const speed = meal
      ? clamp(dist * 2.5, 57, 323)
      : drive > 0.07
        ? clamp(dist * 1.2, 43, 149 + drive * 108)
        : 38 + this.id * 2 + 14 * sin(t * (0.95 + this.id * 0.13) + this.id)
    const turnLimit = meal ? 3.25 : 2.38
    const desiredSpeed = speed * clamp(1 - abs(err) * 0.39, 0.2, 1) * brake
    const before = this.pace
    this.pace += (desiredSpeed - this.pace) * ease(desiredSpeed < this.pace ? 8 : 4, dt)
    // Koi beat the tail in bursts, then glide with a straight body.
    const burst = 0.5 + 0.5 * sin(t * (0.62 + this.id * 0.07) + this.id * 1.9)
    const push = clamp((this.pace - before) / (dt * 90 + 0.001), 0, 1)
    const work = clamp(0.2 + 0.42 * burst + this.pace * 0.0021 + push * 0.4 + Math.min(abs(err), 1) * 0.25, 0, 1.25)
    this.effort += (work - this.effort) * ease(2.6, dt)
    this.phase += dt * (1.7 + this.pace * 0.021 + this.effort * 1.5)
    const turn = clamp(err * 3.45, -turnLimit, turnLimit)
    this.dir += turn * dt
    this.turn += (turn - this.turn) * ease(3.5, dt)
    // Bank into a turn: a right turn lowers the right side, which is a negative roll.
    // Paddle with open fins when slow and fold them at speed.
    this.roll = clamp(this.turn * -0.24, -0.5, 0.5) + 0.05 * sin(t * 0.7 + this.id * 2)
    const slow = clamp(1.25 - this.pace / 95, 0, 1)
    this.fold += (clamp(0.62 - slow * 0.75, -0.1, 0.55) - this.fold) * ease(2.2, dt)
    this.stroke += (0.12 + 0.36 * slow + 0.12 * Math.min(1, abs(this.turn)) - this.stroke) * ease(3, dt)
    const dx = cos(this.dir) * this.pace * dt,
      dy = sin(this.dir) * this.pace * dt
    this.x += dx * clamp(((dx < 0 ? this.x : w - this.x) - 12) / 50, 0, 1)
    this.y += dy * clamp(((dy < 0 ? this.y : h - this.y) - 12) / 50, 0, 1)
    const level = meal ? 1 : this.level + 0.05 * sin(t * 0.85 + this.id * 2.3)
    const rise = (level - this.depth) * ease(2, dt)
    this.depth += rise
    this.pitch += (clamp((rise / (dt + 0.001)) * 0.9, -0.2, 0.2) - this.pitch) * ease(3, dt)
    // The back of a koi needs water above it, so a larger fish swims a little deeper.
    this.sunk = 20 + this.len * 0.11 + (1 - this.depth) * 300
    const follow = exp(-dt * (23 + this.pace * 0.078))
    this.bones[0] = this.dir
    for (let j = 1; j <= joints; j++) {
      // Propagate the turn from head to tail, with a flexible caudal joint.
      const prev = this.bones[j - 1]
      this.bones[j] = prev + clamp((this.bones[j] - prev) * follow, -0.073, 0.073)
    }
    if (t > this.ring) {
      this.ring = t + range(2.3, 4.9)
      wave.pulse(this.x, this.y, range(0.5, 0.95))
    }
    if (this.tail[0] && cos(this.phase) > 0.7)
      wave.pulse(this.tail[0], this.tail[1], dt * (2.3 + this.pace * 0.026))
    if (this.pace > 95 && t > (this.wake ?? 0)) {
      this.wake = t + 0.15
      wave.pulse(this.x - 38 * hx, this.y - 38 * hy, 0.14 + this.pace * 0.00066, 5)
    }
  }
  // Write the curve of the spine, one texel per joint: x, y and direction.
  body(world) {
    const { spines, nx, ny } = world
    const { len, phase, effort } = this
    const swing = 0.3 + 0.7 * effort
    let x = this.x + cos(this.dir) * len * 0.061,
      y = this.y + sin(this.dir) * len * 0.061,
      prior = this.dir,
      k = this.id * (joints + 1) * 4
    for (let i = 0; i <= joints; i++) {
      const v = i / joints
      // The wave grows towards the tail and the head answers it slightly.
      const flex = 0.05 * (1 - v) + 0.6 * v ** 1.8
      const wave = sin(phase - v * 5.4) * flex * swing + sin(phase * 0.47 - v * 3.4) * v * 0.12
      // The skull and gills stay rigid. The spine bends behind them.
      const limit = 0.006 + 0.1 * clamp((v - 0.16) / 0.3, 0, 1)
      const a = prior + clamp(this.bones[i] + wave - prior, -limit, limit)
      prior = a
      if (i) {
        x -= (cos(a) * len) / joints
        y -= (sin(a) * len) / joints
      }
      spines[k++] = x
      spines[k++] = y
      spines[k++] = a
      spines[k++] = 0
      if (i === joints - 5) {
        this.tail[0] = x + nx * this.sunk * 0.13
        this.tail[1] = y + ny * this.sunk * 0.13
      }
    }
  }
}

const layout = [
  [0.34, 0.38, 1.19, 432, 0, -2.38],
  [0.57, 0.3, 2.43, 420, 1, 1.47],
  [0.265, 0.645, 0.34, 336, 2, 1.72],
  [0.57, 0.575, -0.32, 462, 0, 0.81],
  [0.77, 0.49, -1.74, 372, 3, 1.74],
]
const portrait = [
  [0.38, 0.29, 1.31, 410, 0, -1.56],
  [0.65, 0.435, 1.87, 412, 1, 1.29],
  [0.28, 0.51, 0.95, 330, 2, 1.48],
  [0.45, 0.685, -0.76, 404, 0, -0.65],
  [0.765, 0.61, -1.28, 344, 3, 1.81],
]

// The lily sheet has two large groups on top and eight small cells below, four to a row.
// Each entry places a cell: across, down, cell, width in pond units and rotation.
// Small rotations keep the rendered sunlight believable. Later entries lie on top.
const pads = {
  wide: [
    [0.19, 0.035, 5, 250, 0.3],
    [0.018, 0.555, 3, 262, 0.2],
    [0.062, 0.262, 0, 500, 0.06],
    [0.175, 0.93, 4, 256, -0.2],
    [-0.012, 0.8, 7, 262, 0.1],
    [0.072, 0.945, 2, 280, -0.1],
    [0.838, 0.028, 8, 236, 0.2],
    [0.955, 0.075, 6, 270, 0.12],
    [0.992, 0.262, 2, 276, 0.35],
    [0.905, 0.212, 5, 236, -0.25],
    [0.99, 0.485, 4, 262, 0.3],
    [0.948, 0.35, 9, 290, 0.1],
    [0.79, 0.985, 3, 256, 0.4],
    [0.938, 0.775, 1, 520, -0.05],
  ],
  tall: [
    [0.0, 0.335, 3, 262, 0.2],
    [0.1, 0.17, 0, 440, 0.06],
    [1.0, 0.36, 4, 240, 0.3],
    [0.95, 0.262, 2, 272, 0.35],
    [1.0, 0.185, 6, 240, 0.12],
    [-0.02, 0.6, 7, 250, 0.1],
    [0.2, 0.985, 4, 240, -0.2],
    [0.02, 0.945, 2, 280, -0.1],
    [1.02, 0.69, 5, 240, -0.25],
    [0.955, 0.318, 9, 270, 0.1],
    [0.64, 1.0, 8, 226, 0.2],
    [0.87, 0.865, 1, 450, -0.05],
  ],
}
const cell = (i) => (i < 2 ? [i / 2, 0, 0.5] : [((i - 2) % 4) / 4, i < 6 ? 0.5 : 0.75, 0.25])

export class Pond {
  constructor(note) {
    this.note = note
    this.t = this.nx = this.ny = this.night = 0
    this.spray = []
    this.rain = 0
    this.drops = 0
    this.flowX = this.flowY = this.vx = this.vy = 0
    this.food = []
    this.petals = []
    this.fireflies = []
    this.spines = new Float32Array(shoal * (joints + 1) * 4)
    this.leaves = new Vertices(14 * 2 * 6 * 5)
    this.points = new Vertices(3000)
    this.trails = new Vertices(shoal * 30 * 6)
    for (let i = 0; i < 105; i++) this.fireflies.push([random(), random(), range(0, tau), range(0, 1)])
  }
  resize(w, h) {
    const oldW = this.w,
      oldH = this.h
    this.w = w
    this.h = h
    this.wave = new Water(w, h)
    if (this.school) {
      // Preserve the animals and floating objects through rotation and fullscreen.
      for (const item of [...this.school, ...this.food, ...this.petals]) {
        item.x *= w / oldW
        item.y *= h / oldH
      }
      for (const fish of this.school) {
        fish.next = 0
        fish.tail = [0, 0]
        fish.trail.fill(0)
      }
      return
    }
    this.school = (w < h ? portrait : layout).map((f, i) => new Koi(i, f, w, h))

    for (let i = 0; i < 21; i++) this.petal(false)
    for (let i = 0; i < 43; i++) {
      if (i === 0 || i === 17 || i === 29) {
        this.wave.pulse(w * 0.25, h * 0.48, 1.7)
        this.wave.pulse(w * 0.725, h * 0.29, 1.55)
        this.wave.pulse(w * 0.48, h * 0.67, 1.4)
      }
      this.wave.step(1 / 79)
    }
  }
  petal(fall) {
    // Cells 0 to 4 are petals. Now and then a leaf comes down instead.
    const kind = random() < 0.1 ? (random() < 0.6 ? 5 : 6) : Math.floor(random() * 5)
    this.petals.push({
      x: random() * this.w,
      y: random() * this.h,
      a: random() * tau,
      kind,
      size: kind > 4 ? range(44, 58) : range(22, 32),
      vx: 0,
      vy: 0,
      alt: fall ? range(70, 440) : 0,
      fade: fall ? range(9, 18) : Infinity,
    })
  }
  bubbles(x, y, n) {
    for (let i = 0; i < n && this.spray.length < 150; i++) {
      const a = random() * tau,
        v = range(20, 97)
      this.spray.push({
        x,
        y,
        dx: cos(a) * v,
        dy: sin(a) * v,
        age: 0,
        life: range(0.38, 1.22),
        size: range(5, 15),
      })
    }
  }
  shake() {
    for (let i = 0; i < 38 && this.petals.length < 115; i++) this.petal(true)
    for (let i = 0; i < 7; i++) this.wave.pulse(this.w * random(), this.h * random(), 3.7, 4.5)
    this.note(0.5, 1, true)
  }
  feed(x, y) {
    for (let i = 0; i < 6; i++) {
      const a = (tau * i) / 6,
        r = range(12, 38)
      this.food.push({ x: x + cos(a) * r, y: y + sin(a) * r, a, born: this.t })
    }
    if (this.food.length > 66) this.food.splice(0, 6)
    this.bubbles(x, y, 7)
    this.note(x / this.w, 0.78)
    this.wave.pulse(x, y, 4.2, 5)
  }
  plants() {
    const { w, h, t, flowX: nx, flowY: ny, leaves, wave } = this
    for (const [u, v, i, d, r] of h > w ? pads.tall : pads.wide) {
      const [left, top, side] = cell(i)
      const [sx, sy] = wave.slope(clamp(u * w, 20, w - 20), clamp(v * h, 20, h - 20))
      const a = r + sin(t * 0.34 + v * 5 + u) * 0.024 + (ny + nx) * 0.03
      const x = u * w + sin(t * 0.51 + v * 6) * 4 + nx * 24 - sx * 3
      const y = v * h + cos(t * 0.49 + v * 4 + u * 3) * 4 + ny * 24 - sy * 3
      for (const shade of [true, false]) {
        const k = shade ? d * 1.03 : d
        const vert = (s, b) => [
          x + ((s - 0.5) * cos(a) - (b - 0.5) * sin(a)) * k + (shade ? 5 : 0),
          y + ((s - 0.5) * sin(a) + (b - 0.5) * cos(a)) * k + (shade ? 7 : 0),
          left + (0.002 + s * 0.996) * side,
          top + (0.002 + b * 0.996) * side,
        ]
        leaves.quad(vert(0, 0), vert(1, 0), vert(0, 1), vert(1, 1), shade ? -0.5 : 1)
      }
    }
  }
  floats(dt) {
    const { points, w, h, t, flowX: nx, flowY: ny, night, wave } = this
    for (let i = this.spray.length - 1; i >= 0; i--) {
      const b = this.spray[i]
      b.age += dt
      if (b.age >= b.life) {
        this.spray.splice(i, 1)
        continue
      }
      const fade = 1 - b.age / b.life
      b.x += (b.dx * fade + nx * 70) * dt
      b.y += (b.dy * fade + ny * 70 - 15) * dt
      points.point(b.x, b.y, b.size * (1.15 - 0.47 * fade), 8, 0, Math.min(1, fade * 3))
    }
    this.drops += this.rain * dt * 57
    while (this.drops >= 1) {
      this.drops--
      const x = range(0, w),
        y = range(0, h)
      wave.pulse(x, y, range(1.4, 2.8), range(2.8, 3.8))
      this.bubbles(x, y, 1)
    }
    for (const p of this.petals) {
      if (p.alt > 0) {
        p.alt = Math.max(0, p.alt - 178 * dt)
        p.a += dt * 3.7
        p.x += dt * 52 * cos(p.a)
        if (!p.alt) wave.pulse(p.x, p.y, 0.84)
      }
      p.fade -= dt
      const [sx, sy] = wave.slope(p.x, p.y)
      p.vx += (nx * 225 + 6 + sin(t * 0.75 + p.y * 0.018) * 9 - clamp(sx * 322, -360, 360) - p.vx) * ease(2.5, dt)
      p.vy += (ny * 225 + cos(t * 0.69 + p.x * 0.012) * 9 - clamp(sy * 322, -360, 360) - p.vy) * ease(2.5, dt)
      p.x = (p.x + p.vx * dt + w + 28) % (w + 28)
      p.y = (p.y + p.vy * dt + h + 28) % (h + 28)
      p.a += dt * (0.18 + sin(t + p.x * 0.03) * 0.41 + nx + 0.6 * ny)
      points.point(p.x, p.y - p.alt, p.size * (1 + p.alt * 0.002), p.kind, p.a, clamp(p.fade, 0, 1))
    }
    this.petals = this.petals.filter((p) => p.fade > 0)
    this.food = this.food.filter((p) => t - p.born < 12)
    for (const p of this.food) {
      p.x = clamp(p.x + dt * (nx * 115 + cos(p.a) * 6), 16, w - 16)
      p.y = clamp(p.y + dt * (ny * 115 + sin(p.a) * 6), 16, h - 16)
      points.point(p.x, p.y, 17, 7, p.a, clamp(12 - t + p.born, 0, 1))
    }
    for (const [x, y, a, r] of this.fireflies) {
      const glint = (0.5 + 0.5 * sin(t * (0.54 + r) + a * 8)) ** 3
      points.point(
        w * x + cos(t * 0.47 + a) * 33 + nx * 55,
        h * y + sin(t * 0.55 + a * 4) * 35 + ny * 55,
        (5 + 7 * r) * (1 + night * 1.7),
        11,
        r,
        // A few motes catch the sun. More fireflies come out at night.
        glint * (0.28 * (1 - night) + night * 0.95) * (r > 0.45 * night ? 1 : 0),
      )
    }
  }
  assignFood() {
    for (const f of this.school) f.meal = null
    if (!this.food.length) return
    for (const p of this.food) p.taken = false
    for (let n = 0; n < Math.min(this.food.length > 8 ? 4 : 2, this.food.length); n++) {
      let min = Infinity,
        hunter,
        meal
      for (const f of this.school) {
        if (f.meal) continue
        for (const p of this.food) {
          if (p.taken) continue
          const dx = p.x - f.x,
            dy = p.y - f.y
          const score = hypot(dx, dy) - 0.18 * (cos(f.dir) * dx + sin(f.dir) * dy)
          if (score < min) {
            min = score
            hunter = f
            meal = p
          }
        }
      }
      hunter.meal = meal
      meal.taken = true
    }
  }
  step(dt, x, y, dark, rain = false) {
    this.t += dt
    this.leaves.length = this.points.length = this.trails.length = 0
    // A fast cue for the hand and a slower underdamped surface for the water.
    this.nx += (x - this.nx) * ease(12, dt)
    this.ny += (y - this.ny) * ease(12, dt)
    const ox = this.flowX,
      oy = this.flowY
    this.vx += ((this.nx - ox) * 62 - 9 * this.vx) * dt
    this.vy += ((this.ny - oy) * 62 - 9 * this.vy) * dt
    const dx = this.vx * dt,
      dy = this.vy * dt
    this.flowX += dx
    this.flowY += dy
    this.rain += (Number(rain) - this.rain) * ease(rain ? 2.1 : 1.15, dt)
    this.night += (Number(dark) - this.night) * ease(2.1, dt)
    // A change in gravity displaces water near the two opposing banks.
    if (abs(dx) + abs(dy) > 0.0005) {
      const { wave, w, h } = this
      for (let i = 0; i < 1; i += 0.047) {
        wave.pulse(21, h * i, dx * 4.1, 5)
        wave.pulse(w - 21, h * i, -dx * 4.1, 5)
        wave.pulse(w * i, 21, dy * 4.1, 5)
        wave.pulse(w * i, h - 21, -dy * 4.1, 5)
      }
    }
    this.assignFood()
    for (const f of this.school) f.swim(this, dt)
    // Resolve close passes with a soft, symmetric displacement.
    for (let i = 0; i < this.school.length; i++) {
      const a = this.school[i]
      for (let j = 0; j < i; j++) {
        const b = this.school[j],
          dx = a.x - b.x,
          dy = a.y - b.y,
          d2 = dx * dx + dy * dy
        if (d2 > 108 * 108) continue
        const d = Math.sqrt(d2) || 0.01,
          push = ((108 - d) * ease(11, dt) * 0.5) / d
        a.x = clamp(a.x + dx * push, 12, this.w - 12)
        b.x = clamp(b.x - dx * push, 12, this.w - 12)
        a.y = clamp(a.y + dy * push, 12, this.h - 12)
        b.y = clamp(b.y - dy * push, 12, this.h - 12)
      }
    }
    // Fins blend over whatever lies below them, so draw the deepest fish first.
    this.school.sort((a, b) => b.sunk - a.sunk)
    for (const f of this.school) f.body(this)
    if (this.night > 0.01) {
      for (const f of this.school) {
        if (this.t > f.lastSpark + 0.044) {
          const i = f.tip
          f.trail[i] = f.tail[0] + range(-14, 14)
          f.trail[i + 1] = f.tail[1] + range(-14, 14)
          f.trail[i + 2] = this.t
          f.lastSpark = this.t
          f.tip = (i + 3) % f.trail.length
        }
        for (let i = 0; i < f.trail.length; i += 3) {
          const life = 1 - (this.t - f.trail[i + 2]) * 0.78
          if (life > 0 && f.trail[i + 2]) {
            this.trails.point(
              f.trail[i] + (1 - life) * this.flowX * 60,
              f.trail[i + 1] + (1 - life) * this.flowY * 60,
              7 + life * (i % 2 ? 20 : 11),
              0,
              0,
              life * this.night * 0.7,
            )
          }
        }
      }
    }
    this.wave.step(dt)
    this.plants()
    this.floats(dt)
  }
}
