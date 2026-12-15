// One persistent graph. All instruments and ambience are synthesized on device.
let ctx, master, water, delay, shower, wind, pad, limit, sleep
let enabled = false,
  night = 0,
  lastTone = 0,
  nextGesture = 0,
  sector = -1,
  voices = 0
const scales = [
  [293.66, 329.63, 369.99, 440, 493.88, 587.33, 659.26, 739.99],
  [293.66, 349.23, 392, 440, 523.25, 587.33, 698.46, 783.99],
]

function setup() {
  ctx = new (window.AudioContext || window.webkitAudioContext)()
  master = ctx.createGain()
  master.gain.value = 0
  limit = ctx.createDynamicsCompressor()
  limit.threshold.value = -13
  limit.ratio.value = 8
  limit.attack.value = 0.003
  master.connect(limit).connect(ctx.destination)
  delay = ctx.createDelay()
  delay.delayTime.value = 0.395
  const echo = ctx.createGain()
  echo.gain.value = 0.27
  const damp = ctx.createBiquadFilter()
  damp.frequency.value = 2700
  delay.connect(damp).connect(echo)
  echo.connect(master)
  echo.connect(delay)

  const noise = ctx.createBuffer(2, ctx.sampleRate * 4, ctx.sampleRate)
  for (let k = 0; k < 2; k++) {
    const channel = noise.getChannelData(k)
    for (let i = 0; i < channel.length; i++) channel[i] = 2 * Math.random() - 1
  }
  const river = ctx.createBufferSource()
  river.buffer = noise
  river.loop = true
  water = ctx.createBiquadFilter()
  water.type = 'bandpass'
  water.frequency.value = 480
  water.Q.value = 0.66
  wind = ctx.createStereoPanner()
  const stream = ctx.createGain()
  stream.gain.value = 0.135
  river.connect(water).connect(stream).connect(wind).connect(master)
  const spray = ctx.createBiquadFilter()
  spray.type = 'bandpass'
  spray.frequency.value = 3300
  spray.Q.value = 0.43
  shower = ctx.createGain()
  shower.gain.value = 0
  river.connect(spray).connect(shower).connect(master)
  river.start()
  pad = ctx.createGain()
  pad.gain.value = 0
  pad.connect(master)
  for (const freq of [146.83, 147.08, 220.0, 293.48]) {
    const voice = ctx.createOscillator()
    voice.frequency.value = freq
    voice.connect(pad)
    voice.start()
  }
}
function chime(freq, time, gain, x, bend = 1) {
  const osc = ctx.createOscillator(),
    env = ctx.createGain()
  const pan = ctx.createStereoPanner()
  pan.pan.value = x * 1.6 - 0.8
  osc.frequency.setValueAtTime(freq * bend, time)
  osc.frequency.exponentialRampToValueAtTime(freq, time + 0.045)
  env.gain.setValueAtTime(0, time)
  env.gain.linearRampToValueAtTime(gain, time + 0.018)
  env.gain.exponentialRampToValueAtTime(0.0001, time + 2.35)
  osc.connect(env).connect(pan)
  pan.connect(master)
  pan.connect(delay)
  voices++
  osc.onended = () => {
    voices--
    pan.disconnect()
  }
  osc.start(time)
  osc.stop(time + 2.4)
}
export function note(x, gain = 1, flourish = false) {
  if (!enabled || voices >= 48) return
  x = Math.min(1, Math.max(0, x))
  const scale = scales[Number(night > 0.5)]
  for (let i = 0; i < (flourish ? 6 : 1); i++) {
    const freq = scale[flourish ? i : Math.round(x * (scale.length - 1))]
    const time = ctx.currentTime + i * 0.119
    chime(freq, time, 0.091 * gain, x, flourish ? 1 : 0.73)
    chime(freq * 2.003, time, 0.023 * gain, x)
    if (gain > 0.45) chime(freq * 3.008, time, 0.009 * gain, x)
  }
}
export function sound(on) {
  if (!ctx) setup()
  clearTimeout(sleep)
  enabled = on
  if (on) ctx.resume()
  master.gain.setTargetAtTime(on ? 0.9 : 0, ctx.currentTime, 0.045)
  if (on) {
    lastTone = ctx.currentTime + 3
    note(0.5, 0.5, true)
  } else sleep = setTimeout(() => ctx.suspend(), 280)
}
export function ambience(x, y, rain, dark) {
  if (!enabled) return
  night = dark
  const t = ctx.currentTime,
    magnitude = Math.min(1, Math.hypot(x, y))
  water.frequency.setTargetAtTime(390 + magnitude * 420, t, 0.16)
  wind.pan.setTargetAtTime(x * 0.76, t, 0.16)
  shower.gain.setTargetAtTime(0.115 * rain, t, 0.1)
  pad.gain.setTargetAtTime(0.003 + 0.007 * magnitude + 0.003 * dark, t, 0.4)
  // Sweep between pitches with the phone. The cooldown rejects boundary jitter.
  const pitch = Math.round(3.5 + 2.5 * x - 1 * y)
  if (magnitude > 0.18 && pitch !== sector && t > nextGesture) {
    note(pitch / 7, 0.39)
    sector = pitch
    nextGesture = t + 0.35
  }
  if (magnitude < 0.1 && t > lastTone) {
    sector = -1
    lastTone = t + 2.7 + Math.random() * 3
    note(Math.random(), 0.19)
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) ctx?.suspend()
  else if (enabled) ctx?.resume()
})
