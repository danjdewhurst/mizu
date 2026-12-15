const { sin, cos, atan2, exp, abs, hypot, PI, random } = Math
const tau = PI * 2
export const clamp = (x, m = -1, M = 1) => Math.max(m, Math.min(M, x))
const angle = (x) => atan2(sin(x), cos(x))
const ease = (s, dt) => 1 - exp(-s * dt)
const range = (lo, hi) => lo + (hi - lo) * random()

// Finite difference wave equation, fixed timestep and nearly square cells.
// The normal map drives refraction, reflected light and bioluminescence.
class Water {
  constructor(width, height) {
    const cell = Math.max(4.15, Math.max(width, height) / 480)
    this.w = Math.ceil(width / cell)
    this.h = Math.ceil(height / cell)
    this.sx = this.w / width
    this.sy = this.h / height
    this.now = new Float32Array(this.w * this.h)
    this.prev = this.now.slice()
    this.normals = new Uint8ClampedArray(this.now.length * 2).fill(128)
    this.acc = 0
  }
  pulse(x, y, power, radius = 2.6) {
    const { w, h, prev } = this
    const cx = x * this.sx,
      cy = y * this.sy
    for (let j = Math.max(1, Math.floor(cy - radius)); j < Math.min(h - 1, cy + radius); j++) {
      for (let i = Math.max(1, Math.floor(cx - radius)); i < Math.min(w - 1, cx + radius); i++) {
        const d = ((cx - i) ** 2 + (cy - j) ** 2) / (radius * radius)
        if (d < 1) prev[i + j * w] -= power * (1 - d) ** 2
      }
    }
  }
  step(dt, gradients = true) {
    this.acc += dt * 79
    const { w, h, normals } = this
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
    if (!gradients) return
    const a = this.now
    for (let i = w + 1; i < a.length - w - 1; i++) {
      normals[2 * i] = 128 + (a[i + 1] - a[i - 1]) * 113
      normals[2 * i + 1] = 128 + (a[i + w] - a[i - w]) * 113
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

const joints = 42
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
      const a = (this.id * tau) / 5 + t * 0.27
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
    this.pace += (desiredSpeed - this.pace) * ease(desiredSpeed < this.pace ? 8 : 4, dt)
    this.phase += dt * (2.32 + this.pace * 0.015 + Math.min(abs(err), 1) * 0.62)
    this.dir += clamp(err * 3.45, -turnLimit, turnLimit) * dt
    const dx = cos(this.dir) * this.pace * dt,
      dy = sin(this.dir) * this.pace * dt
    this.x += dx * clamp(((dx < 0 ? this.x : w - this.x) - 12) / 50, 0, 1)
    this.y += dy * clamp(((dy < 0 ? this.y : h - this.y) - 12) / 50, 0, 1)
    const level = meal ? 1 : this.level + 0.05 * sin(t * 0.85 + this.id * 2.3)
    this.depth += (level - this.depth) * ease(2, dt)
    const follow = exp(-dt * (23 + this.pace * 0.078))
    this.bones[0] = this.dir
    for (let j = 1; j <= joints; j++) {
      // Propagate the turn from head to tail, with a flexible caudal joint.
      const prev = this.bones[j - 1]
      this.bones[j] = prev + clamp((this.bones[j] - prev) * follow, -0.073, 0.073)
    }
    if (t > this.ring) {
      this.ring = t + range(2.3, 4.9)
      wave.pulse(this.x, this.y, range(0.79, 1.38))
    }
    if (this.tail[0] && cos(this.phase) > 0.7)
      wave.pulse(this.tail[0], this.tail[1], dt * (2.3 + this.pace * 0.026))
    if (this.pace > 95 && t > (this.wake ?? 0)) {
      this.wake = t + 0.15
      wave.pulse(this.x - 38 * hx, this.y - 38 * hy, 0.14 + this.pace * 0.00066, 2.8)
    }
  }
  body(world) {
    const { fish, nx, ny } = world
    const { len, skin, phase, depth } = this
    let x = this.x + nx * 14,
      y = this.y + ny * 14
    x += cos(this.dir) * len * 0.061
    y += sin(this.dir) * len * 0.061
    const z = depth
    let lx,
      ly,
      rx,
      ry,
      prior = this.dir
    const u = (skin + 0.006) / 4,
      end = (skin + 0.994) / 4
    for (let i = 0; i <= joints; i++) {
      const v = i / joints
      const flex = 0.04 + 0.82 * v * v
      const desired = this.bones[i] + sin(phase - v * 6.5) * flex + sin(phase * 0.47 - v * 3.4) * v * 0.25
      const a = prior + clamp(desired - prior, -0.119, 0.119)
      prior = a
      const dx = cos(a),
        dy = sin(a)
      if (i) {
        x -= (dx * len) / joints
        y -= (dy * len) / joints
      }
      const flare = exp(-((v - 0.3) ** 2) / 0.009) * sin(phase * 1.26) * 0.09
      const r = len * (0.148 + flare * 0.13)
      const x1 = x - dy * r,
        y1 = y + dx * r,
        x2 = x + dy * r,
        y2 = y - dx * r
      if (i) {
        const prev = (i - 1) / joints
        fish.vertex(lx, ly, u, prev, z)
        fish.vertex(rx, ry, end, prev, z)
        fish.vertex(x1, y1, u, v, z)
        fish.vertex(x1, y1, u, v, z)
        fish.vertex(rx, ry, end, prev, z)
        fish.vertex(x2, y2, end, v, z)
      }
      lx = x1
      ly = y1
      rx = x2
      ry = y2
      if (i === joints - 5) {
        this.tail[0] = x
        this.tail[1] = y
      }
    }
  }
}

const layout = [
  [0.34, 0.38, 1.19, 505, 0, -2.38],
  [0.57, 0.3, 2.43, 490, 1, 1.47],
  [0.265, 0.645, 0.34, 363, 2, 1.72],
  [0.57, 0.575, -0.32, 538, 0, 0.81],
  [0.77, 0.49, -1.74, 419, 3, 1.74],
]
const portrait = [
  [0.38, 0.29, 1.31, 477, 0, -1.56],
  [0.65, 0.435, 1.87, 480, 1, 1.29],
  [0.28, 0.51, 0.95, 366, 2, 1.48],
  [0.45, 0.685, -0.76, 467, 0, -0.65],
  [0.765, 0.61, -1.28, 370, 3, 1.81],
]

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
    this.fish = new Vertices(joints * 5 * 6 * 5)
    this.leaves = new Vertices(1500)
    this.points = new Vertices(4200)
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
      this.wave.step(1 / 79, false)
    }
  }
  petal(fall) {
    this.petals.push({
      x: random() * this.w,
      y: random() * this.h,
      a: random() * tau,
      size: range(15, 28),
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
    for (let i = 0; i < 7; i++) this.wave.pulse(this.w * random(), this.h * random(), 1.85, 4.5)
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
    this.wave.pulse(x, y, 2.45, 3.5)
  }
  plants() {
    const { w, h, t, flowX: nx, flowY: ny, leaves } = this
    const vertical = h > w
    const pads = vertical
      ? [
          [0.09, 0.185, 306, 2, 0.23],
          [1.03, 0.287, 286, 1, 0.3],
          [0.025, 0.98, 325, 1, -0.7],
          [0.919, 0.84, 314, 0, 0.61],
          [-0.08, 0.62, 266, 3, -0.5],
        ]
      : [
          [0.002, 0.87, 420, 1, 0.37],
          [0.063, 0.31, 410, 2, 0.18],
          [1, 0.273, 403, 1, 0.15],
          [1.012, 0.65, 476, 3, 0.38],
          [0.963, 0.792, 453, 0, 0.62],
        ]
    for (const shade of [true, false]) {
      for (const [u, v, d, skin, r] of pads) {
        const a = r + sin(t * 0.34 + v * 5) * 0.029 + ny * 0.053
        const x = u * w + sin(t * 0.51 + v * 6) * 4 + nx * 28 + (shade ? 8 : 0)
        const y = v * h + cos(t * 0.49 + v * 4) * 5 + ny * 28 + (shade ? 16 : 0)
        const vert = (s, b) => [
          x + ((s - 0.5) * cos(a) - (b - 0.5) * sin(a)) * d,
          y + ((s - 0.5) * sin(a) + (b - 0.5) * cos(a)) * d,
          ((skin % 2) + 0.006 + s * 0.988) / 2,
          (Math.floor(skin / 2) + 0.006 + b * 0.988) / 2,
        ]
        leaves.quad(vert(0, 0), vert(1, 0), vert(0, 1), vert(1, 1), shade ? -0.52 : 1)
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
      points.point(b.x, b.y, b.size * (1.15 - 0.47 * fade), 3, 0, Math.min(1, fade * 3))
    }
    this.drops += this.rain * dt * 57
    while (this.drops >= 1) {
      this.drops--
      const x = range(0, w),
        y = range(0, h)
      wave.pulse(x, y, range(0.48, 1.03), range(1.9, 2.45))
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
      const i =
        2 *
        (clamp(Math.floor(p.y * wave.sy), 0, wave.h - 1) * wave.w +
          clamp(Math.floor(p.x * wave.sx), 0, wave.w - 1))
      const push = (k) => ((wave.normals[k] ?? 128) - 128) * 2.85
      p.vx += (nx * 225 + 6 + sin(t * 0.75 + p.y * 0.018) * 9 - push(i) - p.vx) * ease(2.5, dt)
      p.vy += (ny * 225 + cos(t * 0.69 + p.x * 0.012) * 9 - push(i + 1) - p.vy) * ease(2.5, dt)
      p.x = (p.x + p.vx * dt + w + 28) % (w + 28)
      p.y = (p.y + p.vy * dt + h + 28) % (h + 28)
      p.a += dt * (0.18 + sin(t + p.x * 0.03) * 0.41 + nx + 0.6 * ny)
      points.point(p.x, p.y - p.alt, p.size * (1 + p.alt * 0.002), 0, p.a, clamp(p.fade, 0, 1))
    }
    this.petals = this.petals.filter((p) => p.fade > 0)
    this.food = this.food.filter((p) => t - p.born < 12)
    for (const p of this.food) {
      p.x = clamp(p.x + dt * (nx * 115 + cos(p.a) * 6), 16, w - 16)
      p.y = clamp(p.y + dt * (ny * 115 + sin(p.a) * 6), 16, h - 16)
      points.point(p.x, p.y, 13, 1, 0, clamp(12 - t + p.born, 0, 1))
    }
    for (const [x, y, a, r] of this.fireflies) {
      const glint = (0.5 + 0.5 * sin(t * (0.54 + r) + a * 8)) ** 3
      points.point(
        w * x + cos(t * 0.47 + a) * 33 + nx * 55,
        h * y + sin(t * 0.55 + a * 4) * 35 + ny * 55,
        (8 + 24 * r) * (1 + night * 0.75),
        2,
        r,
        glint * (0.68 + night * 0.58),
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
    this.fish.length = this.leaves.length = this.points.length = 0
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
        wave.pulse(21, h * i, dx * 1.65, 5)
        wave.pulse(w - 21, h * i, -dx * 1.65, 5)
        wave.pulse(w * i, 21, dy * 1.65, 5)
        wave.pulse(w * i, h - 21, -dy * 1.65, 5)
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
    this.school.sort((a, b) => a.depth - b.depth)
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
            this.points.point(
              f.trail[i] + (1 - life) * this.flowX * 60,
              f.trail[i + 1] + (1 - life) * this.flowY * 60,
              11 + life * (i % 2 ? 36 : 19),
              4,
              0,
              life * this.night * 0.77,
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
