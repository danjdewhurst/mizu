// Run with "node tests/measure.mjs public". Repeat with the original app directory to compare.
import fs from 'node:fs'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
const root = path.resolve(process.argv[2] || 'public')
let seed = 371
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296
const { Pond } = await import(pathToFileURL(path.join(root, 'pond.js')))
const bytes = fs.readdirSync(root, { recursive: true }).reduce((sum, file) => {
  const stat = fs.statSync(path.join(root, file))
  return sum + (stat.isFile() && !file.includes('LICENSE') ? stat.size : 0)
}, 0)
function quantile(a, q) {
  const sorted = [...a].sort((x, y) => x - y)
  const i = (a.length - 1) * q
  return sorted[Math.floor(i)] + (i % 1) * (sorted[Math.ceil(i)] - sorted[Math.floor(i)])
}
const cpu = [],
  frames = [],
  starts = [],
  bites = [],
  durations = []
let overlap = 0,
  missing = 0,
  foodMisses = 0,
  half = 0,
  frameCount = 0
for (let run = 0; run < 6; run++) {
  seed = 371 + run
  const w = run % 2 === 0 ? 815 : 1518,
    h = 1440000 / w
  const pond = new Pond(() => {})
  const began = performance.now()
  pond.resize(w, h)
  starts.push(performance.now() - began)
  for (let frame = 0; frame < 960; frame++) {
    const time = frame / 60
    const x = time >= 2 && time < 6 ? 1 : time >= 10 && time < 14 ? -0.82 : 0
    const y = time >= 2 && time < 6 ? -0.6 : time >= 10 && time < 14 ? 0.65 : 0
    if (frame === 360) pond.feed(w * 0.16, h * 0.73)
    if (frame === 840) pond.shake()
    const start = performance.now(),
      c = process.threadCpuUsage()
    pond.step(1 / 60, x, y, frame >= 480)
    const ms = performance.now() - start
    const delta = process.threadCpuUsage(c)
    if (run > 0) {
      frames.push(ms)
      cpu.push((delta.user + delta.system) / 1000)
    }
    if (frame >= 120 && !half && pond.nx >= 0.5) half = ((frame - 119) * 1000) / 60
    let collide = false
    for (let i = 0; i < pond.school.length; i++) {
      const a = pond.school[i]
      if (a.x < 0 || a.x > w || a.y < 0 || a.y > h) missing++
      for (const b of pond.school.slice(i + 1)) {
        if (Math.hypot(a.x - b.x, a.y - b.y) < 86) collide = true
      }
    }
    if (collide) overlap++
    frameCount++
  }
}
// Separate deterministic first-bite trials in portrait and landscape.
for (let i = 0; i < 12; i++) {
  seed = 541 + i
  const w = i % 2 === 0 ? 815 : 1518,
    h = 1440000 / w
  const pond = new Pond(() => {})
  pond.resize(w, h)
  pond.feed(w * [0.21, 0.5, 0.79][i % 3], h * [0.23, 0.77][(i >> 1) % 2])
  let frame = 0
  for (; frame < 360 && pond.food.length; frame++) {
    pond.step(1 / 60, 0, 0, false)
    if (pond.food.length < 6 && bites.length === i) bites.push((frame + 1) / 60)
  }
  if (bites.length === i) bites.push(6)
  durations.push(frame / 60)
  foodMisses += pond.food.length
}
console.log(
  JSON.stringify({
    bytes,
    meanCpuMs: cpu.reduce((sum, t) => sum + t, 0) / cpu.length,
    cpuP95Ms: quantile(cpu, 0.95),
    halfMs: half,
    setupMs: quantile(starts, 0.5),
    stepMs: quantile(frames, 0.5),
    p95Ms: quantile(frames, 0.95),
    overlapPercent: (100 * overlap) / frameCount,
    offscreenHeadFrames: missing,
    medianBiteSeconds: quantile(bites, 0.5),
    clearSeconds: quantile(durations, 0.5),
    uneatenAt6s: foodMisses,
  }),
)
