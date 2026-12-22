// Pond units use a top-left origin. Eight units are about one centimetre. Heights point up
// from the water surface, so everything below it has a negative height.
//
// Frame order: swell -> caustics, silhouettes -> underwater scene -> water surface -> lilies.
const head = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform vec2 size, tilt;
uniform float time, night, rain;
`
export const screen = `#version 300 es
out vec2 uv;
void main(){
  vec2 xy=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=vec4(xy*2.-1.,0.,1.);
  uv=vec2(xy.x,1.-xy.y);
}`

// Textures from files keep their top row first. Rendered textures keep it last.
const target = `
vec2 flip(vec2 v){return vec2(v.x,1.-v.y);}
`
// Colour files hold colour times coverage, so mipmaps cannot bleed past an edge. Undo that
// before the light goes on.
const cutout = `
vec4 whole(vec4 c){return vec4(min(c.rgb/max(c.a,.004),1.),c.a);}
`
const water = `
// The sun stands at the upper left. Its rays bend towards the vertical under water.
const vec3 sunRay=vec3(-.311,-.342,.887);
const vec2 shadowDrift=vec2(.351,.386);
const vec3 absorb=vec3(.00175,.00108,.0018);
const float KOI_DEPTH=100.;
vec3 sunlight(){return mix(vec3(1.3,1.16,.95)*(1.-.82*rain),vec3(.17,.27,.45)*(1.-.6*rain),night);}
vec3 skylight(){return mix(vec3(.25,.31,.35)*(1.-.15*rain),vec3(.024,.046,.088),night);}
// Fine algae scatter green light back to the viewer.
vec3 murk(float depth,vec3 light){
  vec3 tint=mix(vec3(.015,.035,.021),vec3(.03,.072,.082),night);
  return tint*light*(1.-exp(-depth*.0042));
}
vec3 sink(vec3 c,float depth,vec3 light){return c*exp(-absorb*depth*2.1)+murk(depth,light);}
`
// WebGL 2 filters half floats everywhere, but some devices cannot render to them.
const swellRead = `
vec2 slopeAt(sampler2D map,vec2 q){
  vec4 s=textureLod(map,flip(q),0.);
#ifdef COARSE
  return (s.rg-.5)*1.6;
#else
  return s.rg;
#endif
}
`

// Slopes of the surface: the simulated ripples plus a light breeze.
export const swell =
  head +
  `
uniform sampler2D heights;
uniform vec2 cells;
in vec2 uv;
out vec4 color;
float hash(vec2 p){p=fract(p*vec2(.1031,.1030));p+=dot(p,p.yx+33.33);return fract((p.x+p.y)*p.x);}
float value(vec2 p){
  vec2 i=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
}
// A cubic filter hides the simulation grid. Straight interpolation leaves creases.
float rise(vec2 q){
  q=q*cells-.5;
  vec2 i=floor(q),f=q-i,g=1.-f;
  vec2 a=(g*g*g+(4.-3.*f*f*(2.-f)))/6.,b=1.-a;
  vec2 lo=(i-.5+(4.-3.*f*f*(2.-f))/6./a)/cells,hi=(i+1.5+f*f*f/6./b)/cells;
  return mix(mix(textureLod(heights,hi,0.).r,textureLod(heights,vec2(lo.x,hi.y),0.).r,a.x),
             mix(textureLod(heights,vec2(hi.x,lo.y),0.).r,textureLod(heights,lo,0.).r,a.x),a.y);
}
void main(){
  vec2 p=uv*size,one=1./cells;
  // Heights use the simulation grid, one cell is about four units wide.
  vec2 g=vec2(rise(uv+vec2(one.x,0))-rise(uv-vec2(one.x,0)),
              rise(uv+vec2(0,one.y))-rise(uv-vec2(0,one.y)))*.62;
  g/=1.+1.9*length(g);
  // Gusts wander across the pond and leave calm patches between them.
  float gust=value(p*.0031+vec2(time*.07,-time*.045));
  gust=.3+1.05*smoothstep(.2,.85,gust);
  vec2 warp=9.*vec2(value(p*.011+time*.05),value(p*.011+31.-time*.06));
  vec2 s=vec2(0);
  float k=.021;
  for(int i=0;i<17;i++){
    float f=float(i);
    // The golden angle keeps the wave directions apart. Most follow the breeze.
    float a=.72+1.25*sin(f*2.39996+.6);
    vec2 d=vec2(cos(a),sin(a));
    float w=19.*sqrt(k);
    float strength=(i<6?.0125:.0165*gust)*exp(-max(0.,k-.11)*7.);
    s+=d*cos(dot(p+warp*(.3+k*6.),d)*k+time*w+f*1.7)*strength;
    k*=1.165;
  }
  s*=1.+rain*.35;
#ifdef COARSE
  color=vec4((g+s)/1.6+.5,0,1);
#else
  color=vec4(g+s,0,1);
#endif
}`

// Bend a fine grid of sunbeams through the surface and add up where they land.
// Light gets brighter where neighbouring beams move closer together.
export const beamVertex =
  head +
  target +
  swellRead +
  `
uniform sampler2D swellMap;
uniform ivec2 grid;
out float power;
void main(){
  vec2 cell=vec2(gl_VertexID%(grid.x+1),gl_VertexID/(grid.x+1))/vec2(grid);
  vec2 from=((cell-.5)*1.05+.5)*size;
  vec2 s=slopeAt(swellMap,from/size);
  vec2 sx=slopeAt(swellMap,(from+vec2(5,0))/size)-slopeAt(swellMap,(from-vec2(5,0))/size);
  vec2 sy=slopeAt(swellMap,(from+vec2(0,5))/size)-slopeAt(swellMap,(from-vec2(0,5))/size);
  float area=abs(determinant(mat2(1.,0.,0.,1.)+mat2(sx,sy)*FOCUS/10.));
  // A soft limit keeps sharp folds from flickering between grid points.
  power=1.12/(.12+area);
  power=min(power,4.);
  vec2 to=from+s*FOCUS;
  gl_Position=vec4(to/size*2.-1.,0,1);
  gl_Position.y*=-1.;
}`
export const beamFragment =
  head +
  `
in float power;
out vec4 color;
void main(){color=vec4(power*.2,0,0,1);}`

// Silhouettes of the lilies (red) and koi (green) cast soft shadows under water.
export const maskFragment =
  head +
  `
uniform sampler2D art;
uniform vec2 channel;
in vec2 uv;
out vec4 color;
void main(){
  color=vec4(channel*texture(art,uv).a,0,1);
}`

export const bed =
  head +
  target +
  water +
  `
uniform sampler2D art, relief, beams, mask, sky;
in vec2 uv;
out vec4 color;
void main(){
  vec2 p=uv*size,c=p-.5*size;
  // A portrait screen mirrors the bed across its diagonal. The baked sun stays at the upper left.
  bool tall=size.y>size.x;
  float cover=tall?max(size.y/1.6,size.x):max(size.x/1.6,size.y);
  vec2 frame=vec2(1.6,1.)*cover/.9;
  vec2 q=(tall?c.yx:c)/frame+.5;
  vec2 lean=(tall?tilt.yx:tilt)/frame;
  float deep=95.+400.*textureLod(relief,q,3.).b;
  // The deep floor moves more than the surface as the viewer tilts the pond.
  q-=lean*deep*.13;
  vec3 stone=texture(art,q).rgb;
  stone*=stone/1.9;
  vec2 sunMap=texture(relief,q).gb;
  float lit=sunMap.x*sunMap.x*2.4;
  deep=95.+400.*sunMap.y;
  vec2 shade=vec2(textureLod(mask,flip((p-shadowDrift*deep)/size),2.8).r,
                  textureLod(mask,flip((p-shadowDrift*max(deep-KOI_DEPTH,50.))/size),2.).g);
  float shaded=(1.-.93*shade.x)*(1.-.88*shade.y);
  float hush=1.-.62*textureLod(mask,flip(uv),4.6).r-.45*textureLod(mask,flip(uv-vec2(12,14)/size),3.).g;
  float leaves=textureLod(sky,(p-.5*size)/1750.+.5+.006*vec2(sin(time*.6),cos(time*.47)),2.6).g;
  float dapple=mix(.2,1.,smoothstep(.2,.43,leaves));
  float focus=textureLod(beams,flip(uv),.7).r*5.;
  focus=mix(1.,focus,(1.-.7*rain)*smoothstep(60.,220.,deep));
  vec3 beam=sunlight()*dapple*shaded;
  vec3 light=skylight()*hush+beam*lit*focus*1.18;
  vec3 col=sink(stone*light,deep,skylight()*hush+beam*.55);
  color=vec4(sqrt(col/1.5),1.);
}`

export const koiVertex =
  head +
  target +
  water +
  `
layout(location=0) in vec3 pos;
layout(location=1) in float part;
layout(location=2) in float flex;
layout(location=3) in vec3 normal;
layout(location=4) in vec2 tex;
layout(location=5) in float air;
uniform highp sampler2D spine;
uniform int id;
uniform vec4 body;  // length, roll, phase, effort
uniform vec4 pose;  // depth, stroke, fold, pitch
uniform vec3 hinge[8];
uniform vec3 axle[8];
out vec2 uv;
out vec3 place, facing;
out float open, fin;
vec3 spin(vec3 v,vec3 k,float a){return v*cos(a)+cross(k,v)*sin(a)+k*dot(k,v)*(1.-cos(a));}
void main(){
  int j=int(part+.5);
  vec3 p=pos,n=normal;
  float beat=body.z,effort=body.w;
  if(j>=1&&j<=4){
    float pair=j<3?1.:.55;
    float side=(j&1)==1?1.:-1.;
    // The tip of each paddle follows its root a little later.
    float a=pair*(pose.y*sin(beat*.62+side*.35-flex*1.15)*(.45+.75*flex)+.1);
    p=hinge[j]+spin(p-hinge[j],axle[j],a);
    n=spin(n,axle[j],a);
    float back=-side*pose.z*pair;
    p=hinge[j]+spin(p-hinge[j],vec3(0,0,1),back);
    n=spin(n,vec3(0,0,1),back);
  }else if(j>=5){
    float reach=j==7?.05:.022;
    float sway=sin(beat-p.x*6.4-flex*1.5+p.z*7.)*(.35+.65*effort)+.45*sin(beat*.37+p.z*9.);
    p.y+=reach*flex*sway;
  }
  float r=cos(body.y),q=sin(body.y);
  p.yz=mat2(r,q,-q,r)*p.yz;
  n.yz=mat2(r,q,-q,r)*n.yz;
  float along=clamp(p.x,0.,1.)*JOINTS;
  int k=min(int(along),int(JOINTS)-1);
  vec3 s=mix(texelFetch(spine,ivec2(k,id),0).xyz,texelFetch(spine,ivec2(k+1,id),0).xyz,along-float(k));
  vec2 ahead=vec2(cos(s.z),sin(s.z)),right=vec2(-ahead.y,ahead.x);
  vec2 xy=s.xy+body.x*(right*p.y-ahead*(p.x-clamp(p.x,0.,1.)));
  float height=body.x*(p.z-pose.w*(p.x-.32))-pose.x;
  xy+=tilt*height*-.13;
  place=vec3(xy,height);
  facing=vec3(right*n.y-ahead*n.x,n.z);
  uv=tex;
  open=air;
  fin=j==0?0.:1.;
  gl_Position=vec4(xy/size*2.-1.,-height/500.,1.);
  gl_Position.y*=-1.;
}`

export const koiFragment =
  head +
  target +
  water +
  cutout +
  `
uniform sampler2D art, relief, beams, mask;
uniform float metal, raise;
in vec2 uv;
in vec3 place, facing;
in float open, fin;
out vec4 color;
void main(){
  vec4 skin=whole(texture(art,uv));
  skin.rgb=pow(skin.rgb,vec3(2.2));
  vec3 n=normalize(facing);
  vec3 dx=dFdx(place),dy=dFdy(place);
  if(fin>.5&&n.z<0.) n=-n;
  // Raise the scales from the height map.
  vec2 ux=dFdx(uv),uy=dFdy(uv);
  float h=textureGrad(relief,uv,ux,uy).r;
  vec2 rise=vec2(textureGrad(relief,uv+ux,ux,uy).r,textureGrad(relief,uv+uy,ux,uy).r)-h;
  rise*=raise;
  vec3 r1=cross(dy,n),r2=cross(n,dx);
  float det=dot(dx,r1);
  n=normalize(abs(det)*n-sign(det)*(rise.x*r1+rise.y*r2)+n*1e-5);
  float depth=max(-place.z,2.);
  vec2 q=place.xy/size;
  float shade=textureLod(mask,flip(q-shadowDrift*depth/size),2.).r;
  float hush=1.-.6*textureLod(mask,flip(q),4.).r;
  float focus=mix(1.,textureLod(beams,flip(q),1.2).r*5.,.55*(1.-.7*rain));
  vec3 beam=sunlight()*(1.-.92*shade)*focus;
  float d=dot(n,sunRay);
  float direct=max(0.,(d+.1)/1.1);
  direct*=mix(1.,direct,.35);
  // Fins let light through. Flesh glows a little past the edge of the light.
  direct=mix(direct,.3+.42*abs(d),fin);
  vec3 ambient=skylight()*hush*mix(.2,1.,smoothstep(-.35,1.,n.z))*mix(.35,1.,open);
  ambient+=vec3(.05,.075,.045)*beam*(.6-.4*n.z);
  vec3 flesh=skin.rgb*mix(vec3(.81,.77,.72),vec3(.62),fin);
  vec3 col=flesh*(ambient+beam*direct*mix(.55,1.,open));
  // Guanine plates under the scales return a soft, tinted gleam.
  vec3 halfway=normalize(sunRay+vec3(0,0,1));
  float nh=max(0.,dot(n,halfway));
  vec3 gleam=mix(vec3(.05),skin.rgb,.35+.65*metal);
  col+=gleam*(beam*(pow(nh,26.)*(.3+.85*metal)+pow(nh,140.)*.55)+skylight()*pow(max(n.z,0.),6.)*(.06+.3*metal))*(1.-.75*fin);
  col+=flesh*night*vec3(.02,.032,.045);
  col=sink(col,depth,skylight()*hush+beam*.4);
  color=vec4(sqrt(col/1.5),skin.a*mix(1.,.8,fin));
}`

export const surface =
  head +
  target +
  water +
  swellRead +
  `
uniform sampler2D swellMap, scene, sky, mask;
in vec2 uv;
out vec4 color;
vec3 film(vec3 x){return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
float grain(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
void main(){
  vec2 p=uv*size;
  vec2 s=slopeAt(swellMap,uv);
  // Shallow things shift less than the floor when the surface bends the view.
  float deep=mix(300.,KOI_DEPTH,smoothstep(0.,.6,textureLod(mask,flip(uv),2.5).g));
  vec2 bent=uv+s*deep*.36/size;
  bent=1.-abs(1.-abs(bent));
  vec3 below=texture(scene,flip(bent)).rgb;
  below*=below*1.5;

  // Follow the mirrored view up to the trees and the sky.
  vec2 view=(p-.5*size)/1180.-tilt*.09;
  vec2 up=view-2.*s;
  vec2 wind=.004*vec2(sin(time*.63+uv.y*5.),cos(time*.48+uv.x*4.));
  vec2 at=.5+up*.52;
  vec3 air=texture(sky,clamp(at+wind,.002,.998),1.1).rgb;
  float gap=smoothstep(.16,.42,air.g);
  air*=air*2.5;
  air=mix(air,vec3(.52,.57,.6)*(.25+.75*gap),rain*.8);
  vec3 sun=vec3(0);
  vec2 off=up-vec2(-.444,-.488);
  float away=length(off);
  sun=vec3(1.,.9,.72)*(95.*exp(-away*away*2600.)+1.9*exp(-away*9.)+.5*exp(-away*3.))*mix(.12,1.,gap)*(1.-rain);
  vec3 day=air*1.35+sun;
  // The moon is a real disc in the reflected sky, so every ripple breaks it up.
  vec2 lune=(up-vec2(.17,size.y>size.x?-.36:-.22))/.052;
  float shard=length(lune);
  // Fine ripples only fray the edge. Longer waves carry the whole disc.
  vec2 calm=slopeAt(swellMap,uv+vec2(9,4)/size)+slopeAt(swellMap,uv-vec2(9,4)/size)+slopeAt(swellMap,uv+vec2(-4,9)/size)+slopeAt(swellMap,uv+vec2(4,-9)/size);
  lune+=(2.*s-calm*.5*.24-(s-calm*.25)*.3)/.052;
  float disc=length(lune);
  float maria=.62+.38*smoothstep(-.5,.75,sin(lune.x*3.1+1.)*sin(lune.y*2.7+.4)+.45*sin(lune.x*6.+lune.y*4.)-.2*lune.y);
  float moon=((1.-smoothstep(.82,1.1,disc))*.95+(1.-smoothstep(.2,1.3,shard))*.2)*maria;
  vec3 dark=air*vec3(.035,.06,.115)+vec3(.62,.8,1.)*(8.5*moon+1.*exp(-disc*.95)+.14*exp(-disc*.22))*mix(.3,1.,gap)*(1.-.75*rain);
  float glance=1.+dot(up-view,up-view)*2.;
  float mirror=(.036+.34*pow(clamp(length(view-s)*.92,0.,1.),4.))*glance;
  mirror=min(mirror,1.);
  vec3 above=mix(day,dark,night);
  float bank=textureLod(mask,flip(uv),3.2).r;
  vec3 col=below*(1.-mirror)+above*mirror*(1.-.5*bank);
  col*=1.-.3*bank;
  vec2 v=uv-.5;
  col*=1.06-.5*dot(v,v);
  col=film(col*mix(1.18,1.75,night));
  col=pow(col,vec3(1./2.2));
  col=mix(col,col*col*(3.-2.*col),.3);
  color=vec4(col+(grain(gl_FragCoord.xy)-.5)/255.,1.);
}`

export const spriteVertex = `#version 300 es
uniform vec2 size;
layout(location=0) in vec2 pos;
layout(location=1) in vec2 tex;
layout(location=2) in float shade;
out vec2 uv;
out float z;
void main(){
  gl_Position=vec4((pos/size-.5)*vec2(2,-2),0,1);
  uv=tex;z=shade;
}`
export const lilyFragment =
  head +
  cutout +
  `
uniform sampler2D art, dusk;
uniform float ready;
in vec2 uv;
in float z;
out vec4 color;
void main(){
  if(z<0.){
    color=vec4(.004,.014,.012,-z*textureLod(art,uv,3.5).a);
    return;
  }
  vec4 day=whole(texture(art,uv));
  vec3 moon=mix(day.rgb*day.rgb*vec3(.3,.42,.62),whole(texture(dusk,uv)).rgb,ready);
  vec3 c=mix(day.rgb,day.rgb*vec3(.72,.78,.82),rain);
  color=vec4(mix(c,moon,night),day.a);
}`

export const pointVertex = `#version 300 es
layout(location=0) in vec2 pos;
layout(location=1) in vec4 props;
uniform vec2 size;
uniform float scale;
out vec4 info;
void main(){
  gl_Position=vec4((pos/size-.5)*vec2(2,-2),0,1);
  gl_PointSize=props.x*scale;
  info=vec4(props.yzw,gl_PointSize);
}`
export const pointFragment =
  head +
  cutout +
  `
uniform sampler2D art;
in vec4 info;
out vec4 color;
vec4 bit(vec2 v,float lod){
  v=clamp(v*.5+.5,.01,.99);
  return whole(textureLod(art,(v+vec2(mod(info.x,4.),floor(info.x/4.)))*vec2(.25,.5),lod));
}
void main(){
  vec2 v=gl_PointCoord*2.-1.;
  float d=length(v),k=info.x;
  if(k<7.5){
    // A rendered petal, leaf or pellet with its soft shadow on the water.
    float a=info.y;
    mat2 turn=mat2(cos(a),sin(a),-sin(a),cos(a));
    float lod=log2(max(1.,173./info.w));
    vec4 c=bit(turn*v*1.35,lod);
    float s=bit(turn*(v-vec2(.13,.16))*1.35,lod+1.6).a*.42*step(length(v),1.2);
    vec3 rgb=mix(c.rgb,c.rgb*vec3(.42,.5,.68),night);
    float o=c.a+s*(1.-c.a);
    color=vec4(rgb*c.a/max(o,.001)+vec3(.004,.014,.012)*(1.-c.a/max(o,.001)),o*info.z);
  }else if(k<10.5){
    // A bubble: a dark lens with a bright rim and one small highlight.
    float rim=smoothstep(.55,.86,d)*(1.-smoothstep(.86,.98,d));
    float gloss=exp(-dot(v+vec2(.34,.4),v+vec2(.34,.4))*34.);
    float back=exp(-dot(v-vec2(.38,.42),v-vec2(.38,.42))*12.)*.3*(1.-smoothstep(.8,.95,d));
    vec3 c=mix(vec3(.82,.91,.9),vec3(.45,.62,.85),night);
    color=vec4(c,min(1.,rim*.42+gloss*1.1+back)*info.z);
  }else{
    // Fireflies at night and lit dust by day.
    float m=exp(-d*d*mix(9.,5.,night))*(1.-smoothstep(.7,1.,d));
    vec3 c=mix(vec3(1.,.96,.84),vec3(.86,1.,.42),night);
    color=vec4(mix(c,vec3(1),exp(-d*d*60.)*.7),min(1.,m*.8+exp(-d*d*70.))*info.z);
  }
}`
// Plankton glows behind the koi at night. It lies under the surface.
export const glowFragment =
  head +
  `
in vec4 info;
out vec4 color;
void main(){
  float d=length(gl_PointCoord*2.-1.);
  vec3 c=mix(vec3(.03,.42,.6),vec3(.4,.95,1.),exp(-d*9.));
  color=vec4(c,(exp(-d*4.8)*.6+exp(-d*d*120.))*(1.-smoothstep(.75,1.,d))*info.z);
}`
