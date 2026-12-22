import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { readKoi } from '../public/koi.js'

const file = fs.readFileSync(new URL('../public/art/koi.bin', import.meta.url))
const data = file.buffer.slice(file.byteOffset, file.byteOffset + file.length)

test('The exported koi mesh matches the renderer', () => {
  const { bytes, index, solid, hinge, axle } = readKoi(data)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const count = bytes.length / 16
  assert.ok(count > 1000 && count < 65536)
  assert.equal(index.length % 3, 0)
  assert.ok(index.every((i) => i < count))
  const part = (i) => bytes[index[i] * 16 + 6]
  // The renderer draws the opaque body first and blends the fins over it.
  assert.ok(solid > 0 && solid < index.length)
  for (let i = 0; i < index.length; i++) assert.equal(part(i) > 0, i >= solid)
  assert.deepEqual([...new Set(Array.from(index, (_, i) => part(i)))].sort(), [0, 1, 2, 3, 4, 5, 6, 7])
  let low = 1,
    high = 0
  for (let i = 0; i < count; i++) {
    const x = view.getInt16(i * 16, true) / 32767
    low = Math.min(low, x)
    high = Math.max(high, x)
    const n = [8, 9, 10].map((k) => view.getInt8(i * 16 + k) / 127)
    assert.ok(Math.abs(Math.hypot(...n) - 1) < 0.03)
  }
  assert.ok(low > -0.03 && low < 0.01 && high > 0.97)
  for (let j = 1; j < 5; j++) {
    assert.ok(Math.abs(Math.hypot(...axle.slice(j * 3, j * 3 + 3)) - 1) < 1e-4)
    // Odd parts belong to the right side of the fish.
    assert.equal(Math.sign(hinge[j * 3 + 1]), j % 2 ? 1 : -1)
  }
})

test('A positive turn raises the tip of each paired fin', () => {
  const { bytes, hinge, axle } = readKoi(data)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  for (let j = 1; j < 5; j++) {
    const k = axle.slice(j * 3, j * 3 + 3)
    let lift = 0
    for (let i = 0; i < bytes.length / 16; i++) {
      if (bytes[i * 16 + 6] !== j || bytes[i * 16 + 7] < 200) continue
      const [x, y] = [0, 1].map((a) => view.getInt16(i * 16 + a * 2, true) / 32767 - hinge[j * 3 + a])
      // The z part of the cross product of the axis and the arm.
      lift += k[0] * y - k[1] * x
    }
    assert.ok(lift > 0)
  }
})

test('A damaged mesh reports an error', () => {
  assert.throws(() => readKoi(new ArrayBuffer(64)), /damaged/)
  const changed = data.slice(0)
  new Uint32Array(changed, 0, 4)[3] = 9
  assert.throws(() => readKoi(changed), /damaged/)
})
