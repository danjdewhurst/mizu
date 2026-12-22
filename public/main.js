import { Pond, clamp } from './pond.js'
import { renderer } from './render.js'
import { sensor } from './motion.js'
import { note, sound, ambience } from './audio.js'

const canvas = document.querySelector('canvas')
const pond = new Pond(note)
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
let dark = false,
  immersive = false
const indicator = document.querySelector('#indicator')
const input = sensor(() => pond.shake())
const pressed = new Set()

let quality = 1,
  animation,
  generation = 0
function resolution() {
  const w = canvas.clientWidth,
    h = canvas.clientHeight
  const dpr = Math.min(devicePixelRatio, 2.5, Math.sqrt(3200000 / (w * h)))
  const scale = Math.min(dpr, Math.max(1, dpr * quality))
  const width = Math.round(w * scale),
    height = Math.round(h * scale)
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
}
function resize() {
  const w = canvas.clientWidth,
    h = canvas.clientHeight
  if (!w || !h) return
  const scale = Math.sqrt(1440000 / (w * h))
  resolution()
  pond.resize(w * scale, h * scale)
}
resize()
addEventListener('resize', resize)
canvas.addEventListener('webglcontextlost', (e) => {
  e.preventDefault()
  ++generation
  cancelAnimationFrame(animation)
  canvas.classList.remove('ready')
})
canvas.addEventListener('webglcontextrestored', start)

function toggle(id, action) {
  const b = document.getElementById(id)
  b.onclick = () => {
    input.dismissHint()
    const on = b.getAttribute('aria-pressed') !== 'true'
    action(on)
    b.setAttribute('aria-pressed', String(on))
  }
}
toggle('sound', sound)
toggle('night', (on) => {
  dark = on
  pond.wave.pulse(pond.w * 0.5, pond.h * 0.5, 14, 8)
  note(0.24, 0.55, true)
})
const focusButton = document.querySelector('#focus')
function focus(active) {
  if (immersive && !active) input.restoreHint()
  immersive = active
  document.body.classList.toggle('immersive', active)
  focusButton.setAttribute('aria-pressed', String(active))
}
toggle('focus', (on) => {
  focus(on)
  if (on && document.fullscreenEnabled) document.documentElement.requestFullscreen().catch(() => {})
  if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {})
})
document.addEventListener('fullscreenchange', () => {
  // A pending fullscreen request can finish after the renderer fails.
  if (focusButton.hidden && document.fullscreenElement) {
    document.exitFullscreen().catch(() => {})
    return
  }
  focus(!!document.fullscreenElement)
})
addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && immersive) focus(false)
  if (!e.metaKey && !e.altKey && !e.ctrlKey && !e.repeat) {
    if (e.key.startsWith('Arrow') || ['KeyF', 'KeyR', 'Space'].includes(e.code)) input.dismissHint()
    if (e.code === 'KeyF') pond.feed(pond.w * 0.5, pond.h * 0.5)
    if (e.code === 'KeyR') pressed.add('r')
  }
  if (e.key.startsWith('Arrow')) pressed.add(e.key)
  if (
    e.code === 'Space' &&
    !e.repeat &&
    (e.target.tagName !== 'BUTTON' || (input.mode === 'mouse' && e.target.id === 'motion'))
  ) {
    e.preventDefault()
    pond.shake()
  }
})
// A trackpad pinch sends wheel events with ctrlKey but no Control key press. Block it so the
// view cannot zoom or pan. Ctrl+mouse wheel and keyboard zoom still change the page zoom.
let control = false
addEventListener('keydown', (e) => e.key === 'Control' && (control = true))
addEventListener('keyup', (e) => e.key === 'Control' && (control = false))
addEventListener('wheel', (e) => e.ctrlKey && !control && e.preventDefault(), { passive: false })
// Safari sends gesture events for a pinch.
for (const type of ['gesturestart', 'gesturechange']) addEventListener(type, (e) => e.preventDefault())
addEventListener('keyup', (e) => pressed.delete(e.code === 'KeyR' ? 'r' : e.key))
function releaseTouches() {
  control = false
  pressed.clear()
  touches.clear()
}
addEventListener('blur', releaseTouches)
document.addEventListener('visibilitychange', releaseTouches)

const touches = new Map()
const coords = (e) => [(e.clientX * pond.w) / canvas.clientWidth, (e.clientY * pond.h) / canvas.clientHeight]
canvas.onpointerdown = (e) => {
  if (e.button !== 0) return
  input.dismissHint()
  document.activeElement.blur()
  canvas.setPointerCapture(e.pointerId)
  const [x, y] = coords(e)
  touches.set(e.pointerId, { x, y, drag: false, start: performance.now(), rain: false })
  pond.wave.pulse(x, y, 2.2)
}
let lastNote = 0
canvas.onpointermove = (e) => {
  const p = touches.get(e.pointerId)
  if (!p || p.rain) return
  const [x, y] = coords(e)
  const dist = Math.hypot(p.x - x, p.y - y)
  if (dist < (p.drag ? 3 : 13)) return
  const count = Math.min(20, Math.ceil(dist / 11))
  for (let i = 1; i <= count; i++)
    pond.wave.pulse(p.x + ((x - p.x) * i) / count, p.y + ((y - p.y) * i) / count, 1.7, 4.6)
  if (pond.t > lastNote + 0.19) {
    note(x / pond.w, 0.35)
    lastNote = pond.t
  }
  Object.assign(p, { x, y, drag: true })
}
canvas.onpointerup = (e) => {
  const p = touches.get(e.pointerId)
  if (p && !p.drag && !p.rain && performance.now() - p.start < 460) pond.feed(...coords(e))
  touches.delete(e.pointerId)
}
canvas.onlostpointercapture = canvas.onpointercancel = (e) => touches.delete(e.pointerId)

async function start() {
  const run = ++generation
  try {
    const draw = await renderer(canvas, () => generation !== run)
    if (!draw || generation !== run) return
    let cost = 16,
      span = 0,
      calm = 0,
      patience = 1
    let last = performance.now(),
      audioTime = 0
    function frame(now) {
      if (run !== generation) return
      const elapsed = now - last
      // A longer gap comes from a hidden tab and says nothing about speed.
      if (elapsed > 0 && elapsed < 600) {
        cost += (Math.min(elapsed, 95) - cost) * 0.055
        span += elapsed
        if (span >= 2000) {
          span = 0
          if (cost > 23) {
            quality = Math.max(0.6, quality - 0.1)
            // Wait longer before each new attempt, or the quality swings up and down.
            patience = Math.min(32, patience * 2)
            calm = 0
          } else if (cost >= 17.4) calm = 0
          else if (++calm >= patience) {
            quality = Math.min(1, quality + 0.05)
            calm = 0
          }
          resolution()
        }
      }
      const dt = clamp(elapsed / 1000, 0, 0.055)
      last = now
      const x = clamp(input.x + pressed.has('ArrowRight') - pressed.has('ArrowLeft'))
      const y = clamp(input.y + pressed.has('ArrowDown') - pressed.has('ArrowUp'))
      let raining = pressed.has('r')
      for (const p of touches.values()) {
        if (!p.drag && now - p.start >= 460) {
          if (!p.rain) {
            pond.wave.pulse(p.x, p.y, 2.6, 5)
            note(p.x / pond.w, 0.42)
          }
          p.rain = raining = true
        }
      }
      const quiet = reduced.matches && !x && !y && !raining && !pond.food.length && !touches.size
      pond.step(quiet ? dt * 0.45 : dt, x, y, dark, raining)
      draw(pond, quality)
      if (input.mode === 'motion' || input.mode === 'mouse') {
        indicator.setAttribute('cx', 16 + pond.nx * 7)
        indicator.setAttribute('cy', 16 + pond.ny * 7)
      }
      if (now - audioTime > 120) {
        ambience(pond.nx, pond.ny, pond.rain, pond.night)
        audioTime = now
      }
      animation = requestAnimationFrame(frame)
    }
    frame(last)
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (run === generation) canvas.classList.add('ready')
      }),
    )
  } catch (e) {
    // The browser restores a lost context later and then starts the pond again.
    if (run !== generation || canvas.getContext('webgl2')?.isContextLost()) return
    focusButton.hidden = true
    focus(false)
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
    input.fail(e.message.includes('WebGL 2') ? e.message : 'The pond failed to load. Reload to try again.')
    console.error(e)
  }
}
start()
