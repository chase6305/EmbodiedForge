// The recording stores MuJoCo w,x,y,z quaternions. Matrices below use
// column vectors in a right-handed world with +Z up, exactly as in MuJoCo.
const RAD = Math.PI / 180;
const add3 = (a, b) => [a[0]+b[0],a[1]+b[1],a[2]+b[2]];
const sub3 = (a, b) => [a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const mul3 = (a, t) => [a[0]*t,a[1]*t,a[2]*t];
const dot3 = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm3 = v => mul3(v, 1/(Math.hypot(...v)||1));
const cross3 = (a, b) => [
  a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]
];
const limit = (x, lo, hi) => Math.max(lo,Math.min(hi,x));

function matmul(a, b) {
  const m = new Float64Array(16);
  for (let i = 0; i < 16; i += 4) {
    for (let j = 0; j < 4; j++) {
      m[i+j] = a[j]*b[i]+a[4+j]*b[i+1]+a[8+j]*b[i+2]+a[12+j]*b[i+3];
    }
  }
  return m;
}

function rigid(position, quat) {
  const [w,x,y,z] = quat;
  const s = 2/(w*w+x*x+y*y+z*z);
  return [
    1-s*(y*y+z*z), s*(x*y+w*z), s*(x*z-w*y), 0,
    s*(x*y-w*z), 1-s*(x*x+z*z), s*(y*z+w*x), 0,
    s*(x*z+w*y), s*(y*z-w*x), 1-s*(x*x+y*y), 0,
    ...position, 1
  ];
}

const ZERO = [0,0,0];
const IDENTITY = rigid(ZERO,[1,0,0,0]);
const point = (m, [x,y,z], w=1) => [
  m[0]*x + m[4]*y + m[8]*z + m[12]*w,
  m[1]*x + m[5]*y + m[9]*z + m[13]*w,
  m[2]*x + m[6]*y + m[10]*z + m[14]*w
];

function fk(scene, q, shapes) {
  const transforms = [IDENTITY, rigid(q.slice(0,3),q.slice(3,7))];
  scene.links.forEach(([parent, pos, quat, axis], i) => {
    const a = q[7+i]*0.5;
    const turn = rigid(ZERO,[Math.cos(a),...mul3(axis,Math.sin(a))]);
    transforms.push(matmul(transforms[parent],matmul(rigid(pos,quat),turn)));
  });
  transforms.push(rigid(q.slice(36,39),q.slice(39,43)));
  const hands = scene.pads.map(([body, offset], side) => {
    const frame = transforms[body];
    // Middle pads come first in each hand. Wrist angles use MuJoCo's
    // geom_pos, i.e. the midpoint, even if contact moves along a capsule.
    if (shapes) {
      const [a,b] = shapes[side*shapes.length/2];
      offset = mul3(add3(a,b),.5);
    }
    const wrist = point(frame,ZERO), tip = point(frame,offset);
    const [x,y,z] = sub3(tip,wrist);
    // The contact pad has a lateral offset from the rigid fingers.
    // Use the wrist body's +X for the finger axis, matching audit_g1_hands.
    const axis=point(frame,[Math.hypot(x,y,z),0,0]);
    const finger=Math.asin(limit(frame[2],-1,1))/RAD;
    const pitch=q[27+7*side], yaw=q[28+7*side];
    const bend=Math.acos(limit(Math.cos(pitch)*Math.cos(yaw),-1,1))/RAD;
    return {wrist,tip,axis,finger,bend,elevation:Math.atan2(z,Math.hypot(x,y))/RAD};
  });
  return {transforms,hands,ball:q.slice(36,39)};
}

function lookAt(eye, target) {
  const z = norm3(sub3(eye,target)), x = norm3(cross3([0,0,1],z)), y = cross3(z,x);
  return [
    x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -dot3(x,eye),-dot3(y,eye),-dot3(z,eye),1
  ];
}

function perspective(fov, aspect, near=.034, far=46) {
  const a = 1/Math.tan(fov*RAD/2), d = near-far;
  return [a/aspect,0,0,0, 0,a,0,0, 0,0,(far+near)/d,-1, 0,0,2*far*near/d,0];
}

function project(view, p, width, height) {
  const w = view[3]*p[0]+view[7]*p[1]+view[11]*p[2]+view[15];
  if (w <= .035) return null;
  const [x,y,z] = point(view,p);
  if (z < -w || z > w) return null;
  return [(1+x/w)*width/2, (1-y/w)*height/2, w];
}

// Material IDs 0..1 are reserved for the robot. Code 0..63 packs the
// robot material and body. Other geometry is drawn in world or ball space.
const MATERIALS = ["silver","black","leather","cord","wood","lane","stripe",
  "wall","rib","led","pad","dark","steel","edge","orange","board"];
const materialCode = name => 64 + MATERIALS.indexOf(name);

function putVertex(buffer, index, p, n, code) {
  buffer.pos.set(p,index*4);
  const start = index*16 + 12;
  for (let j=0;j<3;j++) buffer.bytes[start+j] = Math.round(n[j]*127);
  buffer.bytes[start+3] = code;
}

function allocate(count) {
  const data = new ArrayBuffer(count*16);
  return {data,pos:new Float32Array(data),bytes:new Int8Array(data)};
}

class Surface {
  constructor() {this.vertices=[];this.tri=[];}
  quad(a,b,c,d) {this.tri.push(a,b,c,c,d,a);}
  box(frame,half,code) {
    for (let axis=0;axis<3;axis++) {
      const j=(axis+1)%3, k=(axis+2)%3;
      for (const s of [-1,1]) {
        const base = this.vertices.length, normal = [0,0,0];
        normal[axis]=s;
        const n = point(frame,normal,0);
        for (const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
          const loc=[0,0,0];
          loc[axis]=half[axis]*s; loc[j]=half[j]*u; loc[k]=half[k]*s*v;
          this.vertices.push([point(frame,loc),n,code]);
        }
        this.quad(base,base+1,base+2,base+3);
      }
    }
  }
  rod(frame,[radius,half],code) {
    const base=this.vertices.length, steps=16;
    for (let i=0;i<steps;i++) {
      const theta=i*Math.PI*2/steps, n=[Math.cos(theta),Math.sin(theta),0];
      for (const s of [-1,1]) {
        const p=[radius*n[0],radius*n[1],s*(half+radius*.15)];
        this.vertices.push([point(frame,p),point(frame,n,0),code]);
      }
      const j=base+2*i, k=base+2*((i+1)%steps);
      this.quad(j,k,k+1,j+1);
    }
  }
  sphere(radius, detailed) {
    // Use a finer silhouette when inspecting fingertip contact at close range.
    const base=this.vertices.length, steps=detailed?256:80, rows=detailed?128:50;
    for (let i=0;i<=rows;i++) {
      const a=Math.PI*i/rows;
      for (let j=0;j<steps;j++) {
        const b=2*Math.PI*j/steps;
        const n=[Math.cos(b)*Math.sin(a),Math.sin(b)*Math.sin(a),Math.cos(a)];
        this.vertices.push([mul3(n,radius),n,materialCode("leather")]);
        if (i===rows) continue;
        const k=base+i*steps+j,l=base+i*steps+(j+1)%steps;
        this.quad(k,k+steps,l+steps,l);
      }
    }
  }
  build(gl) {
    const data=allocate(this.vertices.length);
    this.vertices.forEach(([p,n,c],i)=>putVertex(data,i,p,n,c));
    return buffers(gl,data.data,new Uint32Array(this.tri));
  }
}

function buffers(gl, vertices, indices, dynamic=false) {
  const vao=gl.createVertexArray(), vbo=gl.createBuffer(), ebo=gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
  gl.bufferData(gl.ARRAY_BUFFER,vertices,dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
  for (const [attr,count,type,norm,offset] of [
    [0,3,gl.FLOAT,false,0], [1,3,gl.BYTE,true,12], [2,1,gl.UNSIGNED_BYTE,false,15]
  ]) {
    gl.enableVertexAttribArray(attr);
    gl.vertexAttribPointer(attr,count,type,norm,16,offset);
  }
  gl.bindVertexArray(null);
  return {
    draw(first=0,count=indices.length) {
      gl.bindVertexArray(vao);
      gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,first*4);
    },
    update() {
      gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
      gl.bufferSubData(gl.ARRAY_BUFFER,0,new Uint8Array(vertices));
    }
  };
}

function wovenNet(gl,scene) {
  const sides=8, edges=scene.netEdges, data=allocate(edges.length*2*sides);
  const material=materialCode("cord"), indices=[];
  const unit=Array.from({length:sides},(_,j)=>[
    Math.cos(Math.PI*2*j/sides), Math.sin(Math.PI*2*j/sides)
  ]);
  edges.forEach((edge,i)=>{
    for (let j=0;j<sides;j++) {
      const a=2*(i*sides+j), b=2*(i*sides+(j+1)%sides);
      indices.push(a,b,b+1,b+1,a+1,a);
    }
  });
  const net=buffers(gl,data.data,new Uint32Array(indices),true);
  return {
    draw:net.draw,
    set(nodes) {
      edges.forEach(([a,b],i)=>{
        const p=nodes[a], q=nodes[b], z=norm3(sub3(q,p));
        const x=norm3(cross3(Math.abs(z[0])<.85 ? [1,0,0] : [0,1,0],z)), y=cross3(z,x);
        unit.forEach(([c,s],j)=>{
          const n=add3(mul3(x,c),mul3(y,s)), r=mul3(n,scene.netRadius);
          const k=2*(i*sides+j);
          putVertex(data,k,add3(p,r),n,material);
          putVertex(data,k+1,add3(q,r),n,material);
        });
      });
      net.update();
    }
  };
}

const VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float code;
uniform mat4 bones[32];
uniform mat4 camera;
uniform mat4 light;
out vec3 world;
out vec3 N;
out vec3 local;
out vec3 uvLight;
flat out int material;
void main() {
  int c = int(code);
  material = c < 64 ? c / 32 : c-64;
  int bone = c < 64 ? c % 32 : (material==2 ? 31 : 0);
  mat4 joint = bones[bone];
  vec4 pos = joint*vec4(position,1.);
  gl_Position = camera*pos;
  local = position;
  world = pos.xyz;
  N = mat3(joint)*normal;
  uvLight = (light*pos).xyz*.5+.5;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec3 world;
in vec3 N;
in vec3 local;
in vec3 uvLight;
flat in int material;
uniform vec3 eye;
uniform vec3 sun;
uniform sampler2DShadow depthMap;
uniform bool translucent;
out vec4 color;

float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973));
  q += dot(q,q.yzx+33.33);
  return fract((q.x+q.y)*q.z);
}
float shadow(vec3 n) {
  vec3 p = uvLight;
  if (any(lessThan(p,vec3(.002)))||any(greaterThan(p,vec3(.998)))) return 1.;
  p.z -= .00013+.0006*(1.-max(0.,dot(n,sun)));
  vec2 d = .65/vec2(textureSize(depthMap,0));
  return .25*(texture(depthMap,p+vec3(d,0.))+texture(depthMap,p-vec3(d,0.))
             +texture(depthMap,p+vec3(d.x,-d.y,0.))+texture(depthMap,p+vec3(-d.x,d.y,0.)));
}
float timber(vec2 uv) {
  float row=floor(uv.y*7.5);
  vec2 p=vec2(uv.x*.54+hash(vec2(row,.12)),uv.y*7.5);
  vec2 d=abs(fract(p)-.5);
  float variation=hash(floor(p));
  float grain=sin(uv.y*460.+10.*sin(uv.x*2.+row)+2.*sin(uv.y*97.+variation));
  float edges=smoothstep(.479,.5,max(d.x,d.y));
  return .95+variation*.094-.055*edges+.014*grain*(1.-smoothstep(.002,.011,fwidth(uv.y)));
}
vec3 leather() {
  vec3 q=normalize(local);
  float channel=min(min(abs(q.x),abs(q.z)),abs(abs(q.y)-.46-.31*q.x*q.x));
  float aa=max(fwidth(channel)*.72,.002);
  float mask=smoothstep(.025-aa,.025+aa,channel);
  float grain=hash(floor(q.xy*115.+q.z*61.));
  float bevel=.87+.13*smoothstep(.020,.047,channel);
  vec3 hide=mix(vec3(.081,.041,.023),vec3(1.03,.339,.057)*bevel*(.95+.1*grain),mask);
  float d=length(q-normalize(vec3(.51,-.35,.78)));
  float edge=max(fwidth(d),.003);
  return mix(hide,vec3(1.,.95,.82),1.-smoothstep(.058-edge,.058+edge,d));
}
void main() {
  vec3 n=normalize(N), v=normalize(eye-world);
  int id=material;
  vec3 albedo=vec3(.68,.753,.815);
  float shine=.29, exponent=65., alpha=1.;
  if(id==1) {albedo=vec3(.086,.121,.162); shine=.23;exponent=58.;}
  if(id==2) {albedo=leather();shine=.075;exponent=18.;}
  if(id==3) {albedo=vec3(.88,.93,.97); shine=.04;}
  if(id==4||id==5) {
    albedo=(id==4?vec3(.705,.559,.407):vec3(.14,.31,.395))*timber(world.xy);
    shine=.095;exponent=23.;
  }
  if(id==6) {albedo=vec3(.966,.925,.817);shine=.05;}
  if(id==7||id==8||id==10) {
    albedo=(id==8?vec3(.184,.272,.367):id==7?vec3(.162,.247,.327):vec3(.205,.312,.418));
    albedo*=1.-.22*smoothstep(2.,8.,world.z);
    shine=.026;
  }
  if(id==9){color=vec4(.18,.62,.76,1.);return;}
  if(id==11){albedo=vec3(.067,.101,.143);shine=.07;}
  if(id==12){albedo=vec3(.25,.29,.34);}
  if(id==13){albedo=vec3(.909,.95,1.);}
  if(id==14){albedo=vec3(1.15,.254,.047);shine=.17;}
  if(id==15){albedo=vec3(.55,.8,.93);alpha=.17;shine=.17;}
  float lit=shadow(n);
  float cosine=max(0.,dot(n,sun));
  float side=max(0.,dot(n,normalize(vec3(-.2,.97,.45))));
  float spec=pow(max(0.,dot(n,normalize(v+sun))),exponent);
  float edge=pow(1.-clamp(dot(n,v),0.,1.),3.);
  vec3 light=vec3(.56,.605,.674)+n.z*.115
             +vec3(.46,.423,.36)*lit*cosine+vec3(.13,.141,.163)*side;
  vec3 c=albedo*light+shine*(spec*lit+.25*pow(side,10.));
  if(id<2) {
    vec3 softbox=reflect(-v,n);
    float band=pow(max(0.,dot(softbox,normalize(vec3(-.6,.28,.88)))),8.);
    c+=vec3(.7,.847,1.)*(.14*edge+.087*band);
    c*=.87+.13*smoothstep(.01,.32,world.z);
  }
  if(id==2) {
    c+=vec3(.04,.018,.002);
    if(translucent) {
      alpha=.16+.73*edge;
      c+=vec3(.9,.65,.35)*edge;
    }
  }
  if(id==3) c=max(c,vec3(.62,.667,.701));
  if(id==4||id==5) c+=.048*vec3(.79,.9,1.)*edge;
  float fog=smoothstep(7.,26.,length(eye-world))*.61;
  c=mix(c,vec3(.117,.19,.28),fog);
  color=vec4(c,alpha);
}`;

function program(gl,fragment) {
  const out=gl.createProgram();
  for (const [kind,source] of [[gl.VERTEX_SHADER,VERTEX],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader=gl.createShader(kind);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(out,shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(out);
  if (!gl.getProgramParameter(out,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(out));
  const uniform=name=>gl.getUniformLocation(out,name);
  return {out,camera:uniform("camera"),light:uniform("light"),bones:uniform("bones[0]"),
    sun:uniform("sun"),eye:uniform("eye"),depthMap:uniform("depthMap"),
    translucent:uniform("translucent")};
}

function shadowMap(gl,res) {
  const texture=gl.createTexture(),buffer=gl.createFramebuffer();
  gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,res,res);
  for (const [key,value] of [
    [gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],
    [gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE],[gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL]
  ]) gl.texParameteri(gl.TEXTURE_2D,key,value);
  gl.bindFramebuffer(gl.FRAMEBUFFER,buffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,texture,0);
  gl.drawBuffers([gl.NONE]);
  gl.readBuffer(gl.NONE);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
    throw Error("当前浏览器无法创建阴影贴图");
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.bindTexture(gl.TEXTURE_2D,null);
  return {texture,buffer,res};
}

function renderer(gl, scene, data) {
  const robot=buffers(gl,data.slice(0,scene.vertices*16),new Uint32Array(data,scene.vertices*16));
  const court=new Surface(), glass=new Surface(), ball=new Surface();
  for (const [type,material,pos,q,size] of scene.court) {
    const code=materialCode(material);
    if (type==="plane") court.box(rigid(add3(pos,[0,0,-.05]),q),[size[0],size[1],.05],code);
    else if (type==="rod") court.rod(rigid(pos,q),size,code);
    else (material==="board" ? glass : court).box(rigid(pos,q),size,code);
  }
  ball.sphere(scene.ballRadius, !!scene.grip);
  const world=court.build(gl), board=glass.build(gl), sphere=ball.build(gl);
  const net=scene.net ? wovenNet(gl,scene) : null;
  const bones=new Float32Array(16*32), surface=program(gl,FRAGMENT);
  const depth=program(gl,"#version 300 es\nprecision highp float; void main(){}");
  const shadow=shadowMap(gl,Math.min(2048,gl.getParameter(gl.MAX_TEXTURE_SIZE)));
  const sun=norm3([.42,-.43,.92]);
  const center=[-1.1,0,1.35], lightEye=add3(center,mul3(sun,9));
  const light=new Float32Array(matmul(
    [1/5.6,0,0,0, 0,1/5.6,0,0, 0,0,-1/8,0, 0,0,-9/8,1],
    lookAt(lightEye,center)));
  const full=scene.triangles*3, fast=scene.simpleTriangles*3;
  let lastPose=null,lastFast=false;
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  function objects(reduced,includeBall=true) {
    if (reduced) robot.draw(full,fast);
    else robot.draw(0,full);
    if (includeBall) sphere.draw();
    if (net) net.draw();
  }
  return (frame,camera,eye,reduced,pane,clear,translucent=false) => {
    // Only the moving objects cast shadows. Camera edits do not change the
    // light projection, so an orbit around a frozen pose needs no depth pass.
    if (lastPose!==frame || lastFast!==reduced) {
      frame.transforms.forEach((m,i)=>bones.set(m,i*16));
      if (net) net.set(frame.nodes);
      gl.bindTexture(gl.TEXTURE_2D,null);
      gl.bindFramebuffer(gl.FRAMEBUFFER,shadow.buffer);
      gl.viewport(0,0,shadow.res,shadow.res);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.useProgram(depth.out);
      gl.uniformMatrix4fv(depth.bones,false,bones);
      gl.uniformMatrix4fv(depth.camera,false,light);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1.2,1.0);
      objects(reduced);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      lastPose=frame;
      lastFast=reduced;
    }
    gl.viewport(...pane);
    // A pair of synchronized views shares the canvas, mesh and shadow map.
    // Clear once before the first view. Their depth regions do not overlap.
    if (clear) {
      gl.clearColor(.12,.205,.305,1);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    }
    gl.useProgram(surface.out);
    gl.uniformMatrix4fv(surface.bones,false,bones);
    gl.uniformMatrix4fv(surface.camera,false,new Float32Array(camera));
    gl.uniformMatrix4fv(surface.light,false,light);
    gl.uniform3fv(surface.eye,eye);
    gl.uniform3fv(surface.sun,sun);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D,shadow.texture);
    gl.uniform1i(surface.depthMap,0);
    gl.uniform1i(surface.translucent,translucent?1:0);
    world.draw();
    objects(reduced,!translucent);
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    gl.enable(gl.CULL_FACE);
    board.draw();
    if (translucent) sphere.draw();
    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  };
}
