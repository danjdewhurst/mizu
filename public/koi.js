// Read the mesh that blender/koi.py exports. The body comes first, then the fins.
export function readKoi(data) {
  const [magic, vertices, indices, parts] = new Uint32Array(data, 0, 4)
  // The shader has room for the body and seven fins.
  if (magic !== 0x31494f4b || parts !== 8) throw Error('The koi mesh is damaged')
  const pivots = new Float32Array(data, 16, parts * 6)
  const start = 16 + pivots.byteLength
  const bytes = new Uint8Array(data, start, vertices * 16)
  const index = new Uint16Array(data, start + bytes.length, indices)
  let solid = 0
  while (solid < indices && !bytes[index[solid] * 16 + 6]) solid += 3
  const pick = (from) => Float32Array.from({ length: parts * 3 }, (_, i) => pivots[Math.floor(i / 3) * 6 + from + (i % 3)])
  return { bytes, index, solid, hinge: pick(0), axle: pick(3) }
}
