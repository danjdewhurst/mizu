import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { readKoi } from '../public/koi.js'
import { Pond, joints, shoal } from '../public/pond.js'

const create = () => {
  const pond = new Pond(() => {})
  pond.resize(815, 1440000 / 815)
  return pond
}

test('Tilt takes effect promptly, then the surface settles', () => {
  const p = create()
  for (let i = 0; i < 4; i++) p.step(1 / 60, 1, 0, false)
  assert.ok(p.nx >= 0.5)
  assert.ok(p.flowX > 0 && p.flowX < p.nx)
  for (let i = 0; i < 120; i++) p.step(1 / 60, 0, 0, false)
  assert.ok(Math.abs(p.flowX) < 0.002)
})

test('A long press brings rain without food. The shower passes after release.', () => {
  const p = create()
  for (let i = 0; i < 90; i++) p.step(1 / 60, 0, 0, true, true)
  assert.equal(p.food.length, 0)
  assert.ok(p.rain > 0.9 && p.spray.length > 0)
  for (let i = 0; i < 240; i++) p.step(1 / 60, 0, 0, true, false)
  assert.ok(p.rain < 0.02)
})

test('Food attracts fish and disappears after a bite', () => {
  const p = create()
  p.feed(p.w * 0.5, p.h * 0.5)
  assert.equal(p.food.length, 6)
  for (let i = 0; i < 120; i++) p.step(1 / 60, 0, 0, false)
  assert.ok(p.food.length < 6)
})

test('Koi rise toward food and draw in order from deep to shallow', () => {
  const p = create()
  const idle = create()
  const deep = p.school.reduce((a, b) => (a.depth < b.depth ? a : b))
  const control = idle.school.find((fish) => fish.id === deep.id)
  p.feed(deep.x, deep.y - 230)
  for (let frame = 0; frame < 24; frame++) {
    p.step(1 / 60, 0, 0, false)
    idle.step(1 / 60, 0, 0, false)
    for (let i = 1; i < p.school.length; i++) assert.ok(p.school[i - 1].sunk >= p.school[i].sunk)
  }
  assert.ok(deep.depth > control.depth + 0.1)
  assert.ok(p.school.every((fish) => fish.depth > 0 && fish.depth <= 1))
})

test('The body and the resting fins of each koi stay under the surface', () => {
  const file = fs.readFileSync(new URL('../public/art/koi.bin', import.meta.url))
  const { bytes } = readKoi(file.buffer.slice(file.byteOffset, file.byteOffset + file.length))
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const mesh = Array.from({ length: bytes.length / 16 }, (_, i) => [0, 2, 4].map((k) => view.getInt16(i * 16 + k, true) / 32767))
  const p = create()
  for (let frame = 0; frame < 420; frame++) {
    if (frame === 60) p.feed(p.w * 0.5, p.h * 0.5)
    p.step(1 / 60, 0, 0, false)
    if (frame % 12) continue
    for (const { len, roll, pitch, sunk } of p.school) {
      // The same roll and pitch as in the vertex shader, without the beat of the fins.
      const high = mesh.reduce((top, [x, y, z]) => {
        return Math.max(top, Math.sin(roll) * y + Math.cos(roll) * z - pitch * (x - 0.32))
      }, -1)
      assert.ok(high * len < sunk)
    }
  }
})

test('Koi bank into turns and point up as they rise', () => {
  const p = create()
  // The first real frame takes no time.
  p.step(0, 0, 0, false)
  let turns = 0,
    climbs = 0
  for (let frame = 0; frame < 600; frame++) {
    if (frame % 200 === 60) {
      const deep = p.school.reduce((a, b) => (a.depth < b.depth ? a : b))
      p.feed(deep.x, deep.y - 230)
    }
    const before = p.school.map((fish) => [fish, fish.depth])
    p.step(1 / 60, 0, 0, false)
    for (const [fish, depth] of before) {
      // Positive turns go right, and the right side of the mesh has positive y.
      if (Math.abs(fish.turn) > 0.6) {
        assert.equal(Math.sign(fish.roll), -Math.sign(fish.turn))
        turns++
      }
      if (fish.depth - depth > 0.002 && fish.pitch > 0.03) climbs++
      assert.ok(fish.pitch >= -0.2 && fish.pitch <= 0.2)
      assert.ok(Math.abs(fish.roll) <= 0.55 && fish.fold >= -0.1 && fish.fold <= 0.55)
      assert.ok(fish.stroke > 0 && fish.stroke < 0.65 && fish.effort >= 0 && fish.effort <= 1.25)
    }
  }
  assert.ok(turns > 100, `${turns} frames in a turn`)
  assert.ok(climbs > 5, `${climbs} frames in a climb`)
})

test('Tilts and shakes move the water about as much as food does', () => {
  const swell = (act, x) => {
    const p = create()
    for (let i = 0; i < 90; i++) p.step(1 / 60, 0, 0, false)
    act(p)
    let peak = 0
    for (let i = 0; i < 50; i++) {
      p.step(1 / 60, x, 0, false)
      const { w, now } = p.wave
      let sum = 0
      for (let k = w; k < now.length - w; k++) sum += (now[k + 1] - now[k - 1]) ** 2 + (now[k + w] - now[k - w]) ** 2
      peak = Math.max(peak, Math.sqrt(sum / now.length))
    }
    return peak
  }
  const food = swell((p) => p.feed(p.w * 0.5, p.h * 0.5), 0)
  assert.ok(swell(() => {}, 1) > food)
  assert.ok(swell((p) => p.shake(), 0) > food)
})

test('Sprites use only cells that the artwork has', () => {
  for (const [w, h] of [
    [815, 1767],
    [1518, 949],
  ]) {
    const p = new Pond(() => {})
    p.resize(w, h)
    p.feed(w / 2, h / 2)
    p.shake()
    for (let i = 0; i < 30; i++) p.step(1 / 60, 0, 0, true, true)
    const points = p.points.view()
    for (let k = 3; k < points.length; k += 6) assert.ok([0, 1, 2, 3, 4, 5, 6, 7, 8, 11].includes(points[k]))
    const leaves = p.leaves.view()
    for (let k = 0; k < leaves.length; k += 30) {
      const u = [],
        v = []
      for (let i = k; i < k + 30; i += 5) {
        u.push(leaves[i + 2])
        v.push(leaves[i + 3])
      }
      // Two large cells fill the top half of the sheet. Eight small ones lie below.
      const top = Math.min(...v),
        side = top < 0.5 ? 0.5 : 0.25
      const cell = (x) => Math.floor(x / side)
      assert.ok(Math.min(...u) >= 0 && Math.max(...u) <= 1 && top >= 0 && Math.max(...v) <= 1)
      assert.equal(cell(Math.min(...u)), cell(Math.max(...u)))
      assert.equal(cell(top), cell(Math.max(...v)))
    }
  }
})

test('Each spine keeps its length, a rigid head and gentle bends', () => {
  const p = create()
  assert.equal(p.school.length, shoal)
  assert.equal(p.spines.length, shoal * (joints + 1) * 4)
  p.feed(p.w * 0.1, p.h * 0.1)
  for (let frame = 0; frame < 240; frame++) {
    p.step(1 / 60, Math.sin(frame * 0.05), Math.cos(frame * 0.03), false)
    for (const fish of p.school) {
      const at = (i) => p.spines.subarray((fish.id * (joints + 1) + i) * 4, (fish.id * (joints + 1) + i) * 4 + 3)
      for (let i = 1; i <= joints; i++) {
        const [x, y, a] = at(i),
          [px, py, pa] = at(i - 1)
        assert.ok(Math.abs(Math.hypot(x - px, y - py) - fish.len / joints) < 0.01)
        assert.ok(Math.abs(a - pa) < 0.107)
      }
      assert.ok(Math.abs(at(6)[2] - at(0)[2]) < 0.04)
    }
  }
})

test('Repeated turns, showers, shakes and taps keep all positions finite and buffers in bounds', () => {
  const p = create()
  for (let i = 0; i < 480; i++) {
    if (i % 80 === 0) p.resize(p.h, p.w)
    if (i % 3 === 0) p.feed(0.92 * p.w, 0.18 * p.h)
    if (i % 30 === 0) p.shake()
    p.step(i % 2 ? 0.055 : 1 / 120, Math.cos(i * 0.06), Math.sin(i * 0.04), true, true)
    for (const f of p.school) {
      assert.ok(0 <= f.x && f.x <= p.w && 0 <= f.y && f.y <= p.h)
      assert.ok([f.sunk, f.roll, f.pitch, f.fold, f.stroke, f.effort, f.phase].every(Number.isFinite))
    }
    if (i % 10 === 0) assert.ok(p.spines.every(Number.isFinite))
    for (const batch of [p.points, p.trails, p.leaves]) {
      assert.ok(batch.length <= batch.data.length)
      if (i % 10 === 0) assert.ok(batch.view().every(Number.isFinite))
    }
  }
  assert.ok(p.wave.now.every(Number.isFinite))
})
