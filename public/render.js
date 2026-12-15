// World units use a top-left origin. The pond bed and articulated koi share
// an underwater framebuffer. The surface refracts it before we draw floaters.
const screen = `#version 300 es
out vec2 uv;
void main(){
  vec2 xy=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=vec4(xy*2.-1.,0.,1.);
  uv=vec2(xy.x,1.-xy.y);
}`
const common = `#version 300 es
precision highp float;
uniform vec2 size, tilt;
uniform float time, night;
uniform sampler2D art, waves;
in vec2 uv;
out vec4 color;
`
const bed =
  common +
  `
void main(){
  vec2 p=(uv-.5)*size;
  // Let portrait phones retain the sun and the shaded canopy.
  vec2 cover=max(size,vec2(size.y*1.6,size.x/1.6));
  vec2 wide=p/cover+.5;
  vec2 tall=vec2(uv.y,1.-uv.x);
  vec2 q=size.y>size.x*1.13?tall:mix(uv,wide,.52);
  q=.048+.904*q+tilt*.036;
  vec3 c=texture(art,q).rgb;
  color=vec4(c*vec3(1.16,1.23,1.14),1.);
}`
const lightMap =
  common +
  `
// Distance to the boundary between the nearest two light cells.
float caustic(vec2 p,float t){
  vec2 cell=floor(p);
  vec2 f=fract(p);
  vec2 nearest=vec2(9.);
  for(int i=-1;i<=1;i++){
    for(int j=-1;j<=1;j++){
      vec2 offset=vec2(i,j);
      vec3 hash=fract(vec3(mod(offset+cell,8.).xyx)*vec3(.1031,.1030,.0973));
      hash+=dot(hash,hash.yzx+33.33);
      vec2 seed=fract((hash.xx+hash.yz)*hash.zy);
      vec2 r=offset+.5+.37*sin(seed*6.283+t)-f;
      float d=dot(r,r);
      nearest=vec2(min(d,nearest.x),min(max(d,nearest.x),nearest.y));
    }
  }
  float d=nearest.y-nearest.x;
  return (.52*exp(-d*9.)+.48*exp(-d*44.))*(.13+nearest.x);
}
// Bake two seamless fields once, then advect them at different depths.
void main(){
  color=vec4(caustic(uv*8.,0.),caustic(uv*8.,2.75),0.,1.);
}`
const surface =
  common +
  `
uniform sampler2D lightTex, canopy;
uniform float rain;
// Reuse the maple silhouettes at opposite corners of the pond artwork.
// The reflection sways independently and bends more than the pond bed.
float branches(vec2 n,vec2 s,float t){
  if(uv.y>=.36 && uv.y<=.55) return 0.;
  vec2 wind=vec2(sin(t*.63+uv.y*5.),cos(t*.48+uv.x*4.));
  vec2 drift=wind*10.+s*2.4+100.*n/(1.+length(n));
  vec2 v=uv+drift/size-tilt*.035;
  vec2 top=vec2(.13,.025)+v*size/vec2(2260.,1410.);
  vec2 bottom=vec2(.97,.96)-(1.-v)*size/vec2(2050.,1280.);
  vec2 q=uv.y<.36?top:bottom;
  float mask=uv.y<.36?(1.-smoothstep(.18,.36,uv.y))*(1.-smoothstep(.45,.7,top.x))
                     :smoothstep(.55,.84,uv.y)*smoothstep(.5,.75,bottom.x);
  // Fade before a strong tilt or wave stretches the outermost texel.
  vec2 margin=min(q,1.-q);
  mask*=smoothstep(0.,.025,min(margin.x,margin.y));
  if(mask==0.) return 0.;
  float leaves=textureLod(canopy,q,.6).g;
  float sky=textureLod(canopy,q,5.).g;
  return mask*smoothstep(.005,.065,sky-leaves);
}
void main(){
  vec2 p=uv*size;
  float t=time*.46;
  vec2 n=(texture(waves,uv).rg*255.-128.)/127.;
  vec2 s=vec2(sin(dot(p,vec2(.036,.024))+t),cos(dot(p,vec2(.021,-.031))-t*1.3));
  s+=.44*vec2(cos(p.y*.086+t*2.),sin(p.x*.061+t));
  vec2 bent=p+(n/(1.+.68*length(n)))*22.+s*.94;
  vec2 q=bent/size;
  vec3 c=texture(art,vec2(q.x,1.-q.y)).rgb;
  vec2 a=bent*.008+tilt*.16;
  a+=.155*sin(a.yx*3.+t*.4)+.076*cos(a.xy*5.-t*.54)+.047*s+.022*sin(p.yx*.123+s);
  vec2 field=a*.125;
  float layer1=texture(lightTex,field+vec2(.014,.006)*t).r;
  float layer2=texture(lightTex,field.yx*1.23-vec2(.011,.018)*t).g;
  float ca=layer1+.68*layer2+layer1*layer2*3.5;
  float light=clamp(.56+.28*sin(a.x*2.4-a.y*1.3)+.24*cos(a.y*3.4+a.x*1.3),0.,1.);
  float bank=smoothstep(.24,.57,length(uv-vec2(.55,.54)));
  float caust=ca*light*(.19+.58*bank)*(1.-.84*smoothstep(.25,.7,c.r));
  float shade=branches(n,s,t)*(1.-rain*.55);
  float sunlit=1.-rain*.58;
  // Keep steep drag waves from turning into a solid white streak.
  float slope=length(n);
  float edge=slope/(1.+1.8*slope);
  float sparkle=pow(clamp(abs(dot(n,vec2(.64,.77)))*3.4+.245*s.x+.13*s.y,0.,1.),5.);
  sparkle*=.72/(1.+1.6*slope);
  vec3 lit=c*vec3(1.03,1.,.93)+vec3(.012,.064,.04)*light;
  vec2 ray=uv-vec2(.17,-.036)+tilt*.02;
  float phi=atan(ray.x,ray.y);
  float shaft=.57+.1*cos(phi*48.+.5*s.x)+.07*cos(phi*91.+t*.4);
  vec3 sun=exp(-4.6*length(ray))*vec3(.94,.46,.085)*shaft*sunlit;
  lit*=mix(vec3(.83,.83,.92),vec3(1.,.99,1.),smoothstep(.16,.65,c.r));
  lit+=sun*(.32+.68*c);
  lit*=1.-.56*(1.-smoothstep(.0,.22,uv.y))*(1.-smoothstep(.17,.5,uv.x));
  lit+=caust*(vec3(.5,.76,.43)+c*.24)*sunlit;
  lit+=vec3(1.,.95,.76)*sparkle*.79+edge*vec3(.17,.27,.28);
  lit*=1.+dot(n,vec2(-.36,-.42))/(1.+slope);
  lit=mix(lit,lit*vec3(.59,.74,.91)+vec3(.016,.032,.052),rain);
  lit=mix(lit,vec3(.008,.073,.067),shade*.53);
  if(night<.002){
    color=vec4(lit*(1.07-.62*dot(uv-.5,uv-.5)),1.);
    return;
  }
  vec3 moon=c*vec3(.22,.37,.61)+vec3(.006,.012,.056);
  float pearl=pow(max(c.r,c.g),3.);
  moon+=pearl*(vec3(.60,.56,.51)*c+vec3(.106,.052,.08));
  moon+=vec3(.065,.84,1.)*(caust*.55+edge*1.22+sparkle*.51);
  moon+=vec3(.31,.29,.48)*sparkle;
  // The reflected moon breaks up across crests and shifts with the viewer.
  vec2 center=vec2(size.y>size.x?.53:.52,.18)-tilt*vec2(.09,.068);
  float radius=clamp(size.y*.075,61.,90.);
  vec2 r=((uv-center)*size+n*157.+s*vec2(3.2,1.9))/radius;
  r.x+=.024*sin(p.y*.39+t*1.66)+.019*sin(p.y*.137-t*2.3);
  float dist=length(r);
  float disc=1.-smoothstep(.86,1.09,dist+.033*s.x+.054*sin(uv.y*275.+s.y));
  float halo=exp(-dist*.85)*.82+exp(-abs(dist-1.)*4.)*.16;
  float trail=exp(-abs(r.x)*1.12)*exp(-abs(r.y)*.26);
  float fleck=smoothstep(.36,.87,sin(p.y*.43+t+s.x)*s.y);
  vec3 reflection=vec3(.24,.58,1.)*halo + vec3(.3,.76,.96)*trail*fleck*.32;
  moon+=reflection*(1.-rain*.55);
  vec3 ivory=vec3(.91,.977,1.)*(.96+.04*s.y);
  moon=mix(moon,ivory,disc*(.63-rain*.35));
  moon=mix(moon,vec3(.006,.025,.064),shade*.43);
  vec2 v=uv-.5;
  color=vec4(mix(lit,moon,night)*(1.07-.62*dot(v,v)),1.);
}`
const objectVertex = `#version 300 es
uniform vec2 size;
layout(location=0) in vec2 pos;
layout(location=1) in vec2 tex;
layout(location=2) in float shade;
uniform float shadow;
out vec2 uv;
out float z;
void main(){
  vec2 offset=(20.+(1.-shade)*70.)*vec2(.66,1.)*shadow;
  gl_Position=vec4(((pos+offset)/size-.5)*vec2(2,-2),0,1);
  uv=tex;z=mix(shade,-.46,shadow);
}`
const objectFrag =
  common +
  `
in float z;
uniform float plant;
void main(){
  vec4 a=z<0.?textureLod(art,uv,4.75):texture(art,uv);
  if(z<0.){
    color=vec4(.002,.038,.041,-z*a.a);
  }else{
    vec3 c=a.rgb*mix(vec3(1.03,.99,.91),vec3(.32,.58,.81),plant*night);
    if(plant<.5) c=mix(vec3(.015,.23,.23),c,z);
    else c+=night*vec3(.54,.23,.36)*max(0.,a.r-a.g)*2.;
    float veil=smoothstep(.16,.38,abs(fract(uv.x*4.)-.5))*.34+smoothstep(.5,.81,uv.y)*.22;
    color=vec4(c,a.a*(plant>.5?1.:.996-veil));
  }
}`
const pointVertex = `#version 300 es
layout(location=0) in vec2 pos;
layout(location=1) in vec4 props;
uniform vec2 size;
uniform float scale;
out vec3 info;
void main(){
  gl_Position=vec4((pos/size-.5)*vec2(2,-2),0,1);
  gl_PointSize=props.x*scale;
  info=props.yzw;
}`
const pointFrag =
  common.replace('in vec2 uv;', 'in vec3 info;') +
  `
void main(){
  vec2 v=gl_PointCoord*2.-1.;
  float d=length(v);
  float k=info.x;
  if(k<.5){
    float a=info.y;
    vec2 p=mat2(cos(a),sin(a),-sin(a),cos(a))*v;
    p.y+=.12*p.x*p.x;
    float w=abs(p.y)*2.+p.x*p.x+.12*p.x;
    vec3 c=mix(vec3(1.,.53,.61),vec3(1.,.92,.86),smoothstep(-.35,.4,p.y));
    c+=.22*exp(-abs(p.y)*22.);
    color=vec4(mix(c,c*vec3(.72,.74,1.),night),(1.-smoothstep(.82,1.,w))*info.z);
  }else if(k<1.5){
    color=vec4(mix(vec3(.42,.155,.03),vec3(1.,.86,.42),1.-smoothstep(.0,1.,length(v+.27))),
       (1.-smoothstep(.73,.95,d))*info.z);
  }else if(k>3.5){
    vec3 c=mix(vec3(.06,.75,1.),vec3(.72,1.,.97),exp(-d*11.));
    color=vec4(c,(exp(-d*4.5)+.47*exp(-d*d*91.))*info.z);
  }else if(k>2.5){
    float rim=exp(-abs(d-.76)*11.);
    float gloss=exp(-length(v+vec2(.37,.46))*6.);
    color=vec4(mix(vec3(.88,.99,.94),vec3(.26,.95,1.),night),(.62*rim+gloss*2.6)*info.z);
  }else{
    float m=exp(-d*5.)+.8*exp(-d*d*180.);
    vec3 c=mix(vec3(1.,.95,.69),vec3(.36,1.,.98),info.y*night);
    color=vec4(c,m*info.z);
  }
}`

export async function renderer(canvas) {
  const gl = canvas.getContext('webgl2', {
    alpha: true,
    antialias: false,
    depth: false,
    preserveDrawingBuffer: false,
  })
  if (!gl) throw Error('This pond needs WebGL 2. Enable graphics acceleration and reload.')
  const { TEXTURE_2D: T, ARRAY_BUFFER: B, FRAMEBUFFER: F } = gl
  function program(v, f) {
    const p = gl.createProgram()
    for (const [stage, src] of [
      [gl.VERTEX_SHADER, v],
      [gl.FRAGMENT_SHADER, f],
    ]) {
      const shader = gl.createShader(stage)
      gl.shaderSource(shader, src)
      gl.compileShader(shader)
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
      gl.attachShader(p, shader)
      gl.deleteShader(shader)
    }
    gl.linkProgram(p)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p))
    const uniforms = {}
    for (const key of [
      'size',
      'tilt',
      'time',
      'night',
      'waves',
      'lightTex',
      'canopy',
      'rain',
      'shadow',
      'plant',
      'scale',
    ]) {
      uniforms[key] = gl.getUniformLocation(p, key)
    }
    return { p, ...uniforms }
  }
  function texture(image) {
    const tex = gl.createTexture()
    gl.bindTexture(T, tex)
    gl.texParameteri(T, gl.TEXTURE_MIN_FILTER, image ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR)
    gl.texParameteri(T, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    for (const param of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(T, param, gl.CLAMP_TO_EDGE)
    if (image) {
      gl.texImage2D(T, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image)
      gl.generateMipmap(T)
    }
    return tex
  }
  const images = Promise.all(
    ['pond', 'koi', 'pads'].map(async (name) => {
      const img = new Image()
      img.src = 'art/' + name + '.webp'
      await img.decode()
      return texture(img)
    }),
  )
  const floor = program(screen, bed),
    water = program(screen, surface)
  const mesh = program(objectVertex, objectFrag),
    dots = program(pointVertex, pointFrag)
  const [pond, koi, pads] = await images
  const scene = texture(),
    field = texture(),
    fb = gl.createFramebuffer()
  const bake = program(screen, lightMap)
  const highlights = texture()
  gl.texImage2D(T, 0, gl.RG8, 512, 512, 0, gl.RG, gl.UNSIGNED_BYTE, null)
  for (const param of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(T, param, gl.REPEAT)
  gl.bindFramebuffer(F, fb)
  gl.framebufferTexture2D(F, gl.COLOR_ATTACHMENT0, T, highlights, 0)
  gl.viewport(0, 0, 512, 512)
  gl.useProgram(bake.p)
  gl.drawArrays(gl.TRIANGLES, 0, 3)
  gl.activeTexture(gl.TEXTURE2)
  gl.bindTexture(T, highlights)
  gl.activeTexture(gl.TEXTURE3)
  gl.bindTexture(T, pond)
  gl.activeTexture(gl.TEXTURE0)
  gl.deleteProgram(bake.p)
  const buffer = gl.createBuffer()
  gl.bindBuffer(B, buffer)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
  let width, height, lastWave
  function batch(data, stride) {
    gl.bufferData(B, data.view(), gl.STREAM_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride * 4, 0)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, stride === 6 ? 4 : 2, gl.FLOAT, false, stride * 4, 8)
    if (stride === 5) {
      gl.enableVertexAttribArray(2)
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16)
    } else gl.disableVertexAttribArray(2)
    gl.drawArrays(stride === 5 ? gl.TRIANGLES : gl.POINTS, 0, data.length / stride)
  }
  return function draw(state) {
    const { w, h, t, nx, ny, night, wave, fish, leaves, points } = state
    function use(program, tex) {
      gl.useProgram(program.p)
      gl.uniform2f(program.size, w, h)
      gl.uniform2f(program.tilt, nx, ny)
      gl.uniform1f(program.time, t)
      gl.uniform1f(program.night, night)
      gl.bindTexture(T, tex)
    }
    if (canvas.width !== width || canvas.height !== height || lastWave !== wave) {
      lastWave = wave
      width = canvas.width
      height = canvas.height
      gl.viewport(0, 0, width, height)
      gl.bindTexture(T, scene)
      gl.texImage2D(T, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
      gl.bindFramebuffer(F, fb)
      gl.framebufferTexture2D(F, gl.COLOR_ATTACHMENT0, T, scene, 0)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(T, field)
      gl.texImage2D(T, 0, gl.RG8, wave.w, wave.h, 0, gl.RG, gl.UNSIGNED_BYTE, null)
      gl.activeTexture(gl.TEXTURE0)
    }
    gl.bindFramebuffer(F, fb)
    gl.disable(gl.BLEND)
    use(floor, pond)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.enable(gl.BLEND)
    use(mesh, koi)
    gl.uniform1f(mesh.plant, 0)
    gl.uniform1f(mesh.shadow, 1)
    batch(fish, 5)
    gl.uniform1f(mesh.shadow, 0)
    gl.drawArrays(gl.TRIANGLES, 0, fish.length / 5)
    gl.bindFramebuffer(F, null)
    gl.disable(gl.BLEND)
    use(water, scene)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(T, field)
    gl.texSubImage2D(T, 0, 0, 0, wave.w, wave.h, gl.RG, gl.UNSIGNED_BYTE, wave.normals)
    gl.uniform1i(water.waves, 1)
    gl.uniform1i(water.lightTex, 2)
    gl.uniform1i(water.canopy, 3)
    gl.uniform1f(water.rain, state.rain)
    gl.activeTexture(gl.TEXTURE0)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.enable(gl.BLEND)
    use(mesh, pads)
    gl.uniform1f(mesh.plant, 1)
    batch(leaves, 5)
    use(dots, null)
    gl.uniform1f(dots.scale, width / w)
    batch(points, 6)
  }
}
