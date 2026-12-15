import { clamp } from './pond.js'

const idle = 'Tap to feed · Drag to ripple · Hold for rain'
const guide = 'Tilt to guide the koi · Shake for petals'
const pointer = 'Move to guide the koi · Press Space for petals'
const ios =
  /iP(ad|hone|od)/.test(navigator.userAgent) ||
  (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
const orientation = () => window.orientation ?? screen.orientation?.angle ?? 0

export function sensor(shake) {
  const button = document.querySelector('#motion')
  const hint = document.querySelector('#hint')
  const label = button.querySelector('span')
  const center = document.querySelector('#zero')
  let watchdog,
    notice,
    fade,
    settleUntil = 0
  function restoreHint() {
    clearTimeout(fade)
    hint.classList.remove('quiet')
    if ([guide, pointer].includes(hint.textContent)) fade = setTimeout(dismissHint, 5000)
  }
  function showHint(text) {
    hint.textContent = text
    restoreHint()
  }
  function dismissHint() {
    // Keep permission prompts, calibration messages and errors visible.
    if ([idle, guide, pointer].includes(hint.textContent)) hint.classList.add('quiet')
  }
  center.onclick = () => {
    if (!last) return
    base = { x: last.x, pitch: Math.atan2(last.y, last.z), rot: orientation() }
    input.x = input.y = 0
    showHint('Tilt centered')
    clearTimeout(notice)
    notice = setTimeout(() => {
      if (input.mode === 'motion') showHint(guide)
    }, 1300)
  }
  const input = { x: 0, y: 0, mode: 'idle', dismissHint, restoreHint, fail }
  let base,
    last,
    deadline,
    lastBurst = -2000,
    source = 0,
    token = 0
  function mode(name, title, description) {
    input.mode = name
    center.hidden = name !== 'motion'
    label.textContent = title
    const live = name === 'motion' || name === 'mouse'
    showHint(description)
    button.classList.toggle('live', live)
    button.disabled = name === 'wait'
  }
  function reset() {
    clearTimeout(deadline)
    clearInterval(watchdog)
    clearTimeout(notice)
    ++token
    removeEventListener('devicemotion', read)
    input.x = input.y = source = 0
    base = last = null
    mode('idle', 'Enable motion', idle)
  }
  function fail(message) {
    // Invalidate any outstanding permission request before reporting the error.
    reset()
    button.hidden = true
    showHint(message)
  }
  function fallback(message) {
    reset()
    if (matchMedia('(pointer:fine)').matches) {
      mode('mouse', 'Stop pointer tilt', navigator.maxTouchPoints ? message + ' · ' + pointer : pointer)
    } else {
      mode('idle', 'Try motion again', message + ' · Tap to feed or drag to ripple')
    }
  }
  function read(event) {
    const g = event.accelerationIncludingGravity
    if (!g || ![g.x, g.y, g.z].every(Number.isFinite) || Math.hypot(g.x, g.y, g.z) < 1) return
    const now = performance.now()
    const rot = orientation()
    // WebKit reports the gravity vector, Android typically reports proper acceleration.
    // Determine the sign from a face-up gravity sample when possible.
    if (!source) {
      const uy = -g.x * Math.sin((rot * Math.PI) / 180) - g.y * Math.cos((rot * Math.PI) / 180)
      source = Math.abs(g.z) > 3 ? Math.sign(-g.z) : Math.abs(uy) > 4 ? Math.sign(uy) : ios ? 1 : -1
    }
    const a = (rot * Math.PI) / 180
    const x = (g.x * Math.cos(a) - g.y * Math.sin(a)) * source
    const y = (-g.x * Math.sin(a) - g.y * Math.cos(a)) * source
    const z = -g.z * source
    const pitch = Math.atan2(y, z)
    if (base && rot !== base.rot) settleUntil = now + 300
    if (!base || now < settleUntil || !last || now - last.time > 1300) {
      clearTimeout(deadline)
      mode('motion', 'Stop motion', guide)
      base = { x, pitch, rot }
      input.x = input.y = 0
      last = { x, y, z, time: now }
      return
    }
    const accel = event.acceleration
    const strength = Math.max(
      Math.hypot(accel?.x ?? 0, accel?.y ?? 0, accel?.z ?? 0),
      Math.hypot(x - last.x, y - last.y, z - last.z),
    )
    if (strength > 12 && now - lastBurst > 1500) {
      lastBurst = now
      shake()
    }
    last = { x, y, z, time: now }
    if (strength > 8) return
    const dz = pitch - base.pitch
    const response = (x) => {
      const n = clamp((Math.abs(x) - 0.058) / 0.942, 0, 1)
      return Math.sign(x) * n * (1 + 0.29 * n * (1 - n))
    }
    input.x = response((x - base.x) / 4.4)
    input.y = response(Math.atan2(Math.sin(dz), Math.cos(dz)) / 0.5)
  }
  button.onclick = async () => {
    if (input.mode !== 'idle') return reset()
    const api = window.DeviceMotionEvent
    if (!navigator.maxTouchPoints && matchMedia('(pointer:fine)').matches) return fallback('No motion signal')
    if (!api) return fallback('Motion unavailable')
    const request = ++token
    mode('wait', 'Hold still…', 'Keep your phone at a comfortable angle')
    try {
      if (api.requestPermission) {
        const result = await api.requestPermission()
        if (request !== token) return
        if (result !== 'granted') return fallback('Motion access denied')
      }
      addEventListener('devicemotion', read)
      watchdog = setInterval(() => {
        if (!document.hidden && last && performance.now() - last.time > 2500) fallback('Motion signal lost')
      }, 1000)
      deadline = setTimeout(() => fallback('No motion signal'), 2000)
    } catch {
      if (request !== token) return
      fallback('Motion access unavailable')
    }
  }
  document.addEventListener('visibilitychange', () => {
    if (last) last.time = performance.now()
    if (document.hidden) input.x = input.y = 0
  })
  addEventListener('pointermove', (e) => {
    if (input.mode !== 'mouse') return
    input.x = clamp((e.clientX / innerWidth) * 2 - 1)
    input.y = clamp((e.clientY / innerHeight) * 2 - 1)
  })
  return input
}
