import { test } from 'node:test'
import assert from 'node:assert/strict'
import { sensor } from '../public/motion.js'

function setup(t, permission, fine = false) {
  t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] })
  const events = new EventTarget()
  const hint = { classList: new Set(), textContent: '' }
  hint.classList.remove = hint.classList.delete
  const button = { querySelector: () => ({}), classList: { toggle() {} } }
  const center = {}
  const elements = { '#hint': hint, '#motion': button, '#zero': center }
  const globals = {
    document: { querySelector: (id) => elements[id], addEventListener() {} },
    window: { orientation: 0, DeviceMotionEvent: { requestPermission: () => permission } },
    addEventListener: events.addEventListener.bind(events),
    removeEventListener: events.removeEventListener.bind(events),
    matchMedia: () => ({ matches: fine }),
  }
  Object.assign(globalThis, globals)
  navigator.maxTouchPoints = 5
  t.after(() => {
    for (const name of Object.keys(globals)) delete globalThis[name]
    delete navigator.maxTouchPoints
  })
  const input = sensor(() => {})
  const sample = () => events.dispatchEvent(Object.assign(new Event('devicemotion'), {
    accelerationIncludingGravity: { x: 0, y: 0, z: 9.8 },
  }))
  return { input, button, center, hint, sample }
}

for (const outcome of ['resolve', 'reject']) {
  test(`Late permission promises cannot replace a pond error on ${outcome}`, async (t) => {
    const permission = Promise.withResolvers()
    const { input, button, hint, sample } = setup(t, permission.promise, true)
    const request = button.onclick()
    input.fail('Pond error')
    if (outcome === 'resolve') permission.resolve('granted')
    else permission.reject(new Error('Permission unavailable'))
    await request
    sample()
    t.mock.timers.tick(8000)
    assert.equal(input.mode, 'idle')
    assert.equal(hint.textContent, 'Pond error')
    assert.ok(button.hidden)
  })
}

test('Restored motion tips get a fresh timeout', async (t) => {
  const { input, button, hint, sample } = setup(t, 'granted')
  await button.onclick()
  sample()
  input.dismissHint()
  assert.ok(hint.classList.has('quiet'))
  t.mock.timers.tick(4900)
  input.restoreHint()
  t.mock.timers.tick(200)
  assert.ok(!hint.classList.has('quiet'))
  t.mock.timers.tick(4800)
  assert.ok(hint.classList.has('quiet'))
})

test('A pond error cancels calibration notices and stops motion', async (t) => {
  const { input, button, center, hint, sample } = setup(t, 'granted')
  await button.onclick()
  sample()
  assert.equal(input.mode, 'motion')
  center.onclick()
  input.fail('Pond error')
  sample()
  t.mock.timers.tick(8000)
  assert.equal(input.mode, 'idle')
  assert.equal(hint.textContent, 'Pond error')
  assert.ok(!hint.classList.has('quiet'))
})

for (const fine of [false, true]) {
  test(`Motion denial stays visible with a ${fine ? 'fine' : 'coarse'} pointer`, async (t) => {
    const { input, button, hint } = setup(t, 'denied', fine)
    await button.onclick()
    input.dismissHint()
    t.mock.timers.tick(8000)
    assert.match(hint.textContent, /Motion access denied/)
    assert.ok(!hint.classList.has('quiet'))
  })
}
