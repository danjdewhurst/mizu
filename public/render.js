import * as glsl from './shaders.js'
import { readKoi } from './koi.js'
import { joints, shoal } from './pond.js'

const VARIETIES = ['kohaku', 'ogon', 'sanke', 'tancho']
// Relief of the koi height map as a fraction of the body length.
const RELIEF = 0.0022

// A restored graphics context needs every file again, perhaps offline, so keep them all.
const files = new Map()
function load(name, read) {
  if (!files.has(name)) {
    const file = read('art/' + name)
    files.set(name, file)
    // The next request starts a new download after a failure.
    file.catch(() => files.delete(name))
  }
  return files.get(name)
}
const picture = (name) =>
  load(name + '.webp', async (src) => {
    const image = new Image()
    image.src = src
    await image.decode()
    return image
  })
const model = (name) =>
  load(name, async (src) => {
    const response = await fetch(src)
    if (!response.ok) throw Error(`Failed to load ${src}`)
    return readKoi(await response.arrayBuffer())
  })

// A lost context can return during a download. The caller then starts a new renderer, and
// `stale` tells the old one to leave the shared context alone.
export async function renderer(canvas, stale) {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    preserveDrawingBuffer: false,
    powerPreference: 'high-performance',
  })
  if (!gl) throw Error('This pond needs WebGL 2. Enable graphics acceleration and reload.')
  const { TEXTURE_2D: T, ARRAY_BUFFER: B, ELEMENT_ARRAY_BUFFER: E, FRAMEBUFFER: F, RENDERBUFFER: R } = gl
  const precise = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
  const defines = { JOINTS: joints.toFixed(1), FOCUS: '155.', ...(precise ? {} : { COARSE: 1 }) }
  const prelude = Object.entries(defines).map(([key, value]) => `#define ${key} ${value}\n`).join('')

  // Start every program before the first question about a result. The browser can then compile
  // them side by side while the art downloads. Call the returned function to finish a program.
  function program(v, f, samplers) {
    const p = gl.createProgram()
    const shaders = [
      [gl.VERTEX_SHADER, v],
      [gl.FRAGMENT_SHADER, f],
    ].map(([stage, src]) => {
      const shader = gl.createShader(stage)
      gl.shaderSource(shader, src.replace('\n', '\n' + prelude))
      gl.compileShader(shader)
      gl.attachShader(p, shader)
      return shader
    })
    gl.linkProgram(p)
    return () => {
      if (!gl.getProgramParameter(p, gl.LINK_STATUS))
        throw Error([...shaders.map((shader) => gl.getShaderInfoLog(shader)), gl.getProgramInfoLog(p)].join('\n'))
      for (const shader of shaders) gl.deleteShader(shader)
      const uniforms = {}
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i--; ) {
        const name = gl.getActiveUniform(p, i).name.replace('[0]', '')
        uniforms[name] = gl.getUniformLocation(p, name)
      }
      gl.useProgram(p)
      for (const [name, unit] of Object.entries(samplers)) gl.uniform1i(uniforms[name], unit)
      return { p, ...uniforms }
    }
  }

  // Each texture keeps one unit for the whole session. Unit 0 holds the art of the current draw.
  const unit = { art: 0, relief: 1, beams: 2, mask: 3, sky: 4, swellMap: 5, heights: 6, spine: 7, dusk: 8, bedRelief: 9 }
  function texture(slot, { filter = gl.LINEAR, mips = false, wrap = gl.CLAMP_TO_EDGE } = {}) {
    const tex = gl.createTexture()
    gl.activeTexture(gl.TEXTURE0 + slot)
    gl.bindTexture(T, tex)
    gl.texParameteri(T, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : filter)
    gl.texParameteri(T, gl.TEXTURE_MAG_FILTER, filter)
    gl.texParameteri(T, gl.TEXTURE_WRAP_S, wrap)
    gl.texParameteri(T, gl.TEXTURE_WRAP_T, wrap)
    return tex
  }
  const anisotropy = gl.getExtension('EXT_texture_filter_anisotropic')
  function photo(slot, image, format = gl.RGBA8) {
    const tex = texture(slot, { mips: true })
    const plain = format === gl.R8 ? gl.RED : gl.RGBA
    // Colour times coverage keeps dark fringes out of the mipmaps.
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE)
    gl.texImage2D(T, 0, format, plain, gl.UNSIGNED_BYTE, image)
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false)
    gl.generateMipmap(T)
    if (anisotropy) gl.texParameterf(T, anisotropy.TEXTURE_MAX_ANISOTROPY_EXT, 4)
    return tex
  }

  const programs = [
    program(glsl.screen, glsl.swell, unit),
    program(glsl.beamVertex, glsl.beamFragment, unit),
    program(glsl.screen, glsl.bed, { ...unit, relief: unit.bedRelief }),
    program(glsl.koiVertex, glsl.koiFragment, unit),
    program(glsl.koiVertex, glsl.maskFragment, unit),
    program(glsl.screen, glsl.surface, { ...unit, scene: unit.art }),
    program(glsl.spriteVertex, glsl.lilyFragment, unit),
    program(glsl.spriteVertex, glsl.maskFragment, unit),
    program(glsl.pointVertex, glsl.pointFragment, unit),
    program(glsl.pointVertex, glsl.glowFragment, unit),
  ]
  const [mesh, bedArt, bedRelief, skyArt, koiRelief, lilyArt, bitArt, ...skins] = await Promise.all([
    model('koi.bin'),
    ...['bed', 'bed-light', 'sky', 'koi-detail', 'lilies', 'bits', ...VARIETIES.map((name) => 'koi-' + name)].map(picture),
  ])
  if (stale() || gl.isContextLost()) return
  const [swell, beam, bed, koi, koiMask, surface, lily, lilyMask, dots, glow] = programs.map((finish) => finish())
  for (const p of [koi, koiMask]) {
    gl.useProgram(p.p)
    gl.uniform3fv(p.hinge, mesh.hinge)
    gl.uniform3fv(p.axle, mesh.axle)
  }

  const art = {
    bed: photo(0, bedArt),
    lilies: photo(0, lilyArt),
    bits: photo(0, bitArt),
    koi: skins.map((image) => photo(0, image)),
  }
  photo(unit.sky, skyArt)
  photo(unit.relief, koiRelief, gl.R8)
  photo(unit.bedRelief, bedRelief)
  // Fetch the moonlit lilies on the first night. Until they fade in, a tint stands in for them.
  let dusk = 0,
    moonlit = false,
    nextTry = 0
  texture(unit.dusk)
  gl.texImage2D(T, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
  function loadDusk(t) {
    nextTry = Infinity
    picture('lilies-night').then(
      (image) => {
        if (stale() || gl.isContextLost()) return
        photo(unit.dusk, image)
        moonlit = true
      },
      () => (nextTry = t + 8),
    )
  }

  const heights = texture(unit.heights)
  const spine = texture(unit.spine, { filter: gl.NEAREST })
  gl.texStorage2D(T, 1, gl.RGBA32F, joints + 1, shoal)

  const fish = gl.createVertexArray()
  gl.bindVertexArray(fish)
  gl.bindBuffer(B, gl.createBuffer())
  gl.bufferData(B, mesh.bytes, gl.STATIC_DRAW)
  gl.bindBuffer(E, gl.createBuffer())
  gl.bufferData(E, mesh.index, gl.STATIC_DRAW)
  for (const [i, count, type, normalized, offset] of [
    [0, 3, gl.SHORT, true, 0],
    [1, 1, gl.UNSIGNED_BYTE, false, 6],
    [2, 1, gl.UNSIGNED_BYTE, true, 7],
    [3, 3, gl.BYTE, true, 8],
    [4, 2, gl.UNSIGNED_SHORT, true, 12],
    [5, 1, gl.UNSIGNED_BYTE, true, 11],
  ]) {
    gl.enableVertexAttribArray(i)
    gl.vertexAttribPointer(i, count, type, normalized, 16, offset)
  }

  // The beams need no vertex data. The shader reads each corner from its index.
  const net = gl.createVertexArray()
  gl.bindVertexArray(net)
  const netIndex = gl.createBuffer()
  gl.bindBuffer(E, netIndex)
  let grid = [0, 0]

  const loose = gl.createVertexArray()
  const buffer = gl.createBuffer()
  gl.bindVertexArray(loose)
  gl.bindBuffer(B, buffer)
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

  function framebuffer(tex) {
    const fb = gl.createFramebuffer()
    gl.bindFramebuffer(F, fb)
    if (tex) gl.framebufferTexture2D(F, gl.COLOR_ATTACHMENT0, T, tex, 0)
    return fb
  }
  const swellMap = texture(unit.swellMap),
    beams = texture(unit.beams, { mips: true }),
    mask = texture(unit.mask, { mips: true }),
    scene = texture(unit.art)
  const targets = {
    swell: framebuffer(swellMap),
    beams: framebuffer(beams),
    mask: framebuffer(mask),
    scene: framebuffer(scene),
    // Koi edges need antialiasing, so the scene renders to a multisampled buffer first.
    smooth: framebuffer(),
  }
  const colour = gl.createRenderbuffer(),
    depth = gl.createRenderbuffer()
  const maxSamples = gl.getParameter(gl.MAX_SAMPLES)

  let width, height, lastWave, lastQuality
  const sizes = {}
  function allocate(name, slot, tex, w, h, format, type = gl.UNSIGNED_BYTE) {
    if (sizes[name]?.[0] === w && sizes[name][1] === h) return
    sizes[name] = [w, h]
    gl.activeTexture(gl.TEXTURE0 + slot)
    gl.bindTexture(T, tex)
    const plain = { [gl.R8]: gl.RED, [gl.RG8]: gl.RG, [gl.R16F]: gl.RED }[format] ?? gl.RGBA
    gl.texImage2D(T, 0, format, w, h, 0, plain, type, null)
  }
  function resize(w, h, wave, quality) {
    width = canvas.width
    height = canvas.height
    lastWave = wave
    lastQuality = quality
    // A slow device gets coarser light as well as fewer pixels.
    const fine = quality > 0.75
    // Water softens the scene, so it needs fewer pixels than the lilies.
    const scale = Math.min(1, quality * Math.sqrt(2200000 / (width * height)))
    const sw = Math.round(width * scale),
      sh = Math.round(height * scale),
      samples = Math.min(fine ? 4 : 2, maxSamples)
    allocate('scene', unit.art, scene, sw, sh, gl.RGBA8)
    if (sizes.smooth !== `${sw} ${sh} ${samples}`) {
      sizes.smooth = `${sw} ${sh} ${samples}`
      gl.bindFramebuffer(F, targets.smooth)
      for (const [rb, format, point] of [
        [colour, gl.RGBA8, gl.COLOR_ATTACHMENT0],
        [depth, gl.DEPTH_COMPONENT16, gl.DEPTH_ATTACHMENT],
      ]) {
        gl.bindRenderbuffer(R, rb)
        gl.renderbufferStorageMultisample(R, samples, format, sw, sh)
        gl.framebufferRenderbuffer(F, point, R, rb)
      }
    }
    const swells = fine ? 2 : 1.4,
      ray = fine ? 1.6 : 2.4
    allocate('heights', unit.heights, heights, wave.w, wave.h, gl.R16F, gl.FLOAT)
    allocate(
      'swell',
      unit.swellMap,
      swellMap,
      Math.round(wave.w * swells),
      Math.round(wave.h * swells),
      precise ? gl.RGBA16F : gl.RGBA8,
      precise ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE,
    )
    allocate('beams', unit.beams, beams, Math.round(w / ray), Math.round(h / ray), gl.R8)
    allocate('mask', unit.mask, mask, Math.round(w / 3), Math.round(h / 3), gl.RGBA8)
    const gx = Math.round(w / ray / 2.25),
      gy = Math.round(h / ray / 2.25)
    if (grid[0] === gx && grid[1] === gy) return
    grid = [gx, gy]
    const index = new Uint32Array(gx * gy * 6)
    let k = 0
    // Narrow columns let the graphics card reuse the corners it has just computed.
    for (let from = 0; from < gx; from += 14) {
      for (let y = 0; y < gy; y++) {
        for (let x = from; x < Math.min(gx, from + 14); x++) {
          const a = y * (gx + 1) + x,
            b = a + gx + 1
          index[k++] = a
          index[k++] = a + 1
          index[k++] = b
          index[k++] = b
          index[k++] = a + 1
          index[k++] = b + 1
        }
      }
    }
    gl.bindVertexArray(net)
    gl.bufferData(E, index, gl.STATIC_DRAW)
  }

  function upload(data, stride) {
    gl.bindVertexArray(loose)
    gl.bindBuffer(B, buffer)
    gl.bufferData(B, data.view(), gl.STREAM_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride * 4, 0)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, stride === 6 ? 4 : 2, gl.FLOAT, false, stride * 4, 8)
    if (stride === 5) {
      gl.enableVertexAttribArray(2)
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16)
    } else gl.disableVertexAttribArray(2)
  }
  function paint(tex) {
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(T, tex)
  }
  function mipmaps(slot) {
    gl.activeTexture(gl.TEXTURE0 + slot)
    gl.generateMipmap(T)
  }

  return function draw(state, quality) {
    const { w, h, t, nx, ny, night, wave, school, spines, leaves, points, trails } = state
    if (canvas.width !== width || canvas.height !== height || lastWave !== wave || lastQuality !== quality)
      resize(w, h, wave, quality)
    function use(program) {
      gl.useProgram(program.p)
      gl.uniform2f(program.size, w, h)
      gl.uniform2f(program.tilt, nx, ny)
      gl.uniform1f(program.time, t)
      gl.uniform1f(program.night, night)
      gl.uniform1f(program.rain, state.rain)
    }
    function begin(name) {
      gl.bindFramebuffer(F, name ? targets[name] : null)
      gl.viewport(0, 0, ...(name ? sizes[name === 'smooth' ? 'scene' : name] : [width, height]))
    }
    function full() {
      gl.bindVertexArray(loose)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    function drawKoi(program, f, solid, fins) {
      gl.uniform1i(program.id, f.id)
      gl.uniform4f(program.body, f.len, f.roll, f.phase, f.effort)
      gl.uniform4f(program.pose, f.sunk, f.stroke, f.fold, f.pitch)
      paint(art.koi[f.skin])
      if (solid) gl.drawElements(gl.TRIANGLES, mesh.solid, gl.UNSIGNED_SHORT, 0)
      if (fins) {
        gl.enable(gl.BLEND)
        gl.depthMask(false)
        gl.drawElements(gl.TRIANGLES, mesh.index.length - mesh.solid, gl.UNSIGNED_SHORT, mesh.solid * 2)
        gl.depthMask(true)
        gl.disable(gl.BLEND)
      }
    }

    gl.activeTexture(gl.TEXTURE0 + unit.heights)
    gl.texSubImage2D(T, 0, 0, 0, wave.w, wave.h, gl.RED, gl.FLOAT, wave.now)
    gl.activeTexture(gl.TEXTURE0 + unit.spine)
    gl.texSubImage2D(T, 0, 0, 0, joints + 1, shoal, gl.RGBA, gl.FLOAT, spines)

    gl.disable(gl.BLEND)
    begin('swell')
    use(swell)
    gl.uniform2f(swell.cells, wave.w, wave.h)
    full()

    begin('beams')
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    use(beam)
    gl.uniform2i(beam.grid, ...grid)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE)
    gl.bindVertexArray(net)
    gl.drawElements(gl.TRIANGLES, grid[0] * grid[1] * 6, gl.UNSIGNED_INT, 0)
    mipmaps(unit.beams)

    begin('mask')
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.blendEquation(gl.MAX)
    use(lilyMask)
    gl.uniform2f(lilyMask.channel, 1, 0)
    paint(art.lilies)
    upload(leaves, 5)
    gl.drawArrays(gl.TRIANGLES, 0, leaves.length / 5)
    use(koiMask)
    gl.uniform2f(koiMask.channel, 0, 1)
    gl.bindVertexArray(fish)
    for (const f of school) {
      drawKoi(koiMask, f, true, true)
      gl.enable(gl.BLEND)
    }
    gl.blendEquation(gl.FUNC_ADD)
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.disable(gl.BLEND)
    mipmaps(unit.mask)

    begin('smooth')
    gl.clear(gl.DEPTH_BUFFER_BIT)
    use(bed)
    paint(art.bed)
    full()
    gl.enable(gl.DEPTH_TEST)
    use(koi)
    gl.bindVertexArray(fish)
    for (const f of school) {
      gl.uniform1f(koi.metal, f.skin === 1 ? 1 : 0.16)
      gl.uniform1f(koi.raise, RELIEF * 1.8 * f.len)
      drawKoi(koi, f, true, true)
    }
    gl.disable(gl.DEPTH_TEST)
    gl.enable(gl.BLEND)
    if (trails.length) {
      use(glow)
      gl.uniform1f(glow.scale, sizes.scene[0] / w)
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE)
      upload(trails, 6)
      gl.drawArrays(gl.POINTS, 0, trails.length / 6)
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, targets.smooth)
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, targets.scene)
    gl.blitFramebuffer(0, 0, ...sizes.scene, 0, 0, ...sizes.scene, gl.COLOR_BUFFER_BIT, gl.NEAREST)
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.DEPTH_ATTACHMENT])

    begin()
    gl.disable(gl.BLEND)
    use(surface)
    paint(scene)
    full()
    gl.enable(gl.BLEND)
    use(lily)
    gl.uniform1f(lily.ready, dusk)
    paint(art.lilies)
    upload(leaves, 5)
    gl.drawArrays(gl.TRIANGLES, 0, leaves.length / 5)
    use(dots)
    gl.uniform1f(dots.scale, width / w)
    paint(art.bits)
    upload(points, 6)
    gl.drawArrays(gl.POINTS, 0, points.length / 6)
    if (moonlit) dusk = Math.min(1, dusk + 0.04)
    else if (night > 0.01 && t > nextTry) loadDusk(t)
  }
}
