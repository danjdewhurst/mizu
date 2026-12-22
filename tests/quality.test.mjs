import { test } from 'node:test'
import assert from 'node:assert/strict'
import { governor } from '../public/quality.js'

// Feed frames for some seconds. The interval can depend on the quality.
function run(pace, seconds, interval) {
  let raises = 0
  for (let t = 0; t < seconds * 1000; ) {
    const ms = typeof interval === 'function' ? interval(pace.quality, t) : interval
    const before = pace.quality
    pace.frame(ms)
    if (pace.quality > before) raises++
    t += ms
  }
  return raises
}

test('A smooth device keeps full quality', () => {
  for (const ms of [1000 / 120, 1000 / 60]) {
    const pace = governor()
    run(pace, 60, ms)
    assert.equal(pace.quality, 1)
  }
})

test('A slow device drops to the lowest quality, even at one frame per second', () => {
  for (const ms of [60, 130, 1000]) {
    const pace = governor()
    run(pace, 30, ms)
    assert.equal(pace.quality, 0.6)
  }
})

test('A short slowdown does not hold the quality down', () => {
  const pace = governor()
  run(pace, 11, 60)
  assert.equal(pace.quality, 0.6)
  // One long frame every ten seconds.
  run(pace, 30, (_, t) => (t % 10000 < 17 ? 60 : 1000 / 60))
  assert.equal(pace.quality, 1)
})

test('A capped frame rate does not count as a slow device', () => {
  const pace = governor()
  run(pace, 20, 1000 / 30)
  assert.equal(pace.quality, 1)
  run(pace, 120, 1000 / 30)
  assert.equal(pace.quality, 1)
  // The cap ends, and later the device gets slow for real.
  run(pace, 20, 1000 / 60)
  run(pace, 4, 60)
  assert.ok(pace.quality < 1)

  const european = governor()
  run(european, 6, 40)
  assert.ok(european.quality < 1)
  run(european, 90, 20)
  assert.equal(european.quality, 1)
})

test('The quality settles when a device cannot hold a higher step', () => {
  const pace = governor()
  const load = (quality) => (quality > 0.82 ? 30 : 1000 / 60)
  run(pace, 120, load)
  assert.ok(run(pace, 300, load) <= 10)
  assert.ok(pace.quality > 0.6 && pace.quality < 0.9)
})
