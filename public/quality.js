const FLOOR = 0.6
const SMOOTH = 1000 / 60

// Watch the time between frames and choose how much detail the device can draw, from 0.6 to 1.
export function governor() {
  let cost = 16,
    span = 0,
    calm = 0,
    patience = 1,
    sinceRaise = Infinity,
    // The interval that counts as smooth here. A browser can cap the frame rate, for example to
    // save power. Less detail cannot help then.
    target = SMOOTH,
    before = 0
  const state = {
    quality: 1,
    frame(elapsed) {
      if (elapsed <= 0) return
      cost += (Math.min(elapsed, 95) - cost) * 0.055
      span += elapsed
      if (span < 2000) return
      span = 0
      sinceRaise++
      target = Math.max(SMOOTH, Math.min(target, cost))
      if (cost > target * 1.38) {
        calm = 0
        if (state.quality > FLOOR) {
          if (state.quality === 1) before = cost
          // A drop straight after a raise means the raise was too much. Wait longer next time.
          patience = sinceRaise <= 5 ? Math.min(32, patience * 2) : 1
          state.quality = Math.max(FLOOR, Math.round((state.quality - 0.1) * 100) / 100)
        } else if (cost < 45 && cost > before * 0.9) {
          // The lowest detail is no faster, so something else limits the frame rate.
          target = cost
          state.quality = 1
        }
        return
      }
      // A borderline window counts for less, but it does not start the wait again.
      calm += cost < target * 1.06 ? 1 : 0.25
      if (state.quality < 1 && calm >= patience) {
        state.quality = Math.min(1, Math.round((state.quality + 0.05) * 100) / 100)
        calm = sinceRaise = 0
      }
    },
  }
  return state
}
