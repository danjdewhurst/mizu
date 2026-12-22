import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Pond } from '../public/pond.js'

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
    for (let i = 1; i < p.school.length; i++) assert.ok(p.school[i - 1].depth <= p.school[i].depth)
  }
  assert.ok(deep.depth > control.depth + 0.1)
  assert.ok(p.school.every((fish) => fish.depth > 0 && fish.depth <= 1))
  // The renderer places each mesh this far under the surface.
  assert.ok(deep.sunk < control.sunk - 30)
  assert.ok(p.school.every((fish) => fish.sunk > fish.len * 0.1))
})

test('Each spine keeps its length, a rigid head and gentle bends', () => {
  const p = create()
  const joints = p.spines.length / 4 / p.school.length
  p.feed(p.w * 0.1, p.h * 0.1)
  for (let frame = 0; frame < 240; frame++) {
    p.step(1 / 60, Math.sin(frame * 0.05), Math.cos(frame * 0.03), false)
    for (const fish of p.school) {
      const at = (i) => p.spines.subarray((fish.id * joints + i) * 4, (fish.id * joints + i) * 4 + 3)
      for (let i = 1; i < joints; i++) {
        const [x, y, a] = at(i),
          [px, py, pa] = at(i - 1)
        assert.ok(Math.abs(Math.hypot(x - px, y - py) - fish.len / (joints - 1)) < 0.01)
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
    }
    for (const batch of [p.points, p.trails, p.leaves]) {
      assert.ok(batch.length <= batch.data.length)
      if (i % 10 === 0) assert.ok(batch.view().every(Number.isFinite))
    }
  }
  assert.ok(p.wave.now.every(Number.isFinite))
  assert.ok(p.spines.every(Number.isFinite))
})
