const $ = id => document.getElementById(id);
const D = JSON.parse($("record").textContent);
$("record").remove();
const LAST = D.frames-1, MS = D.dt*1000, CHANNELS=48, PI=Math.PI;
const COLORS = ["#f8b963","#68ecca"];
const views = Array.from(document.querySelectorAll("[data-view]"));
const initial = new URLSearchParams(location.hash.slice(1) || D.initialView || "");
const indexOf = (raw, n, fallback) => {
  const i=Number(raw);
  return raw!==null && Number.isInteger(i) && i>=0 && i<n ? i : fallback;
};
const S = {
  take:indexOf(initial.get("take"),D.tracks.length,0),
  compare:indexOf(initial.get("compare"),D.tracks.length,null),
  spot:indexOf(initial.get("spot"),D.tracks[0].shots.length,D.tracks[0].shots.length>5 && LAST===D.handSteps ? 5 : 0),
  tick:indexOf(initial.get("tick"),D.frames,null),
  view:views.some(b=>b.dataset.view===initial.get("view")) ? initial.get("view") : (D.grip?"hands":"follow"),
  metric:initial.get("loads") || (initial.get("view")==="ball"?"spin":initial.get("view")==="profile"?"hold":"hands"),
  tipSide:indexOf(initial.get("tipSide"),2,1),
  tipPart:indexOf(initial.get("tipPart"),5,1),
  palm:initial.get("probe")==="palm",
  get feet(){return this.metric==="feet";},
  get wrist(){return this.metric==="wrist";},
  get hold(){return this.metric==="hold";},
  get spin(){return this.metric==="spin";},
  yaw:0, pitch:0, zoom:1, pan:[0,0,0], playing:false
};
if (S.compare===S.take) S.compare=null;
const active = () => D.tracks[S.take];
const shot = () => active().shots[S.spot];
const millis = k => Math.round(k*MS);
const seconds = k => (k*D.dt).toFixed(3);
const getRow = (k=S.tick,track=active()) => {
  const p=(D.frames*S.spot+k)*CHANNELS;
  return track.frames.subarray(p,p+CHANNELS);
};

async function inflate(text) {
  const bytes=typeof Uint8Array.fromBase64==="function" ? Uint8Array.fromBase64(text)
    : Uint8Array.from(atob(text), c=>c.charCodeAt(0));
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

async function readTrack(track) {
  const data=await inflate(track.data);
  track.data=null;
  const count=track.shots.length*D.frames*CHANNELS;
  track.frames=new Float32Array(data,0,count);
  if (D.grip) {
    for (const [i, item] of track.shots.entries()) {
      // Each row has 43 positions, then left and right total normal forces.
      item.onsets=[43,44].map(channel=>{
        for (let k=0;k<D.handSteps;k++) {
          if (track.frames[(D.frames*i+k)*CHANNELS+channel]>1e-6) return k;
        }
        return null;
      });
    }
    if (track.shapes && track.shapes.length!==D.grip.shapes.length)
      throw Error("指尖碰撞体数量与轨迹不一致");
    track.pressure=new Float32Array(await inflate(track.loads));
    track.loads=null;
    if (track.pressure.length!==track.shots.length*D.handSteps*2*D.grip.count)
      throw Error("手部接触记录长度不一致");
    if (track.meshGaps) {
      track.gaps=new Float32Array(await inflate(track.meshGaps));
      track.meshGaps=null;
      if (!Number.isInteger(track.gapSteps) || track.gapSteps<1 ||
          track.gapSteps>D.frames || track.gaps.length!==track.shots.length*track.gapSteps*2 ||
          !track.gaps.every(Number.isFinite)) throw Error("手模间隙记录错误");
    }
    if (track.tipGaps) {
      track.tipData=new Float32Array(await inflate(track.tipGaps));
      track.tipGaps=null;
      if (!track.gaps || track.tipCount!==5 || track.gapSteps>D.handSteps ||
          track.tipData.length!==track.gaps.length*track.tipCount*3 ||
          !track.tipData.every((v,i)=>i%3===2?v===0||v===1:Number.isFinite(v)))
        throw Error("指尖间距记录错误");
    }
    if (track.palmGaps) {
      track.palms=new Float32Array(await inflate(track.palmGaps));
      track.palmGaps=null;
      if (!track.tipData || track.palms.length!==track.gaps.length*8 ||
          !track.palms.every(Number.isFinite) || !(track.palmCutMm>0))
        throw Error("掌面间距记录错误");
    }
    if (track.tipMotion) {
      track.motion=new Float32Array(await inflate(track.tipMotion));
      track.tipMotion=null;
      if (!track.tipData || track.motion.length!==track.gaps.length*track.tipCount*4 ||
          !track.motion.every((v,i)=>Number.isFinite(v) && (i%4!==3 || (v>=0&&v<=1.00001))))
        throw Error("指尖滑速记录错误");
    }
    if (track.housing) {
      const n=D.grip.shapes.length/2-D.grip.count;
      track.housing=new Float32Array(await inflate(track.housing));
      if (track.housing.length!==track.shots.length*D.handSteps*2*n)
        throw Error("腕壳接触记录长度不一致");
    }
  }
  if (!D.net) return;
  const nodes=track.nodes=new Int16Array(data,4*count), stride=3*D.netSize;
  if (nodes.length!==track.shots.length*D.frames*stride) throw Error("网结记录长度不一致");
  for (let i=0;i<track.shots.length;i++) {
    const base=i*D.frames*stride, end=base+D.frames*stride;
    for (let j=base+stride;j<end;j++) nodes[j]+=nodes[j-stride];
  }
}

function poseAt(k,track=active()) {
  const q=getRow(k,track), frame=fk(D,q,track.shapes);
  if (D.net) {
    const list=track.nodes;
    const p=(S.spot*D.frames+k)*D.netSize*3;
    frame.nodes=Array.from({length:D.netSize},(_,i)=>[
      list[p+i*3]/D.netScale, list[p+i*3+1]/D.netScale, list[p+i*3+2]/D.netScale+D.rimZ
    ]);
  }
  return frame;
}

// Track the two wrists with one shared camera path per spot. Bound the
// union of the takes, so switching takes never moves the viewpoint.
const handViews=new Map();
function handCamera() {
  const step=20;
  if (!handViews.has(S.spot)) {
    const samples=[];
    for (let k=0;k<LAST+step;k+=step) {
      const tips=[];
      let low=Infinity, high=-Infinity;
      for (const track of D.tracks) {
        const base=(S.spot*D.frames+Math.min(k,LAST))*CHANNELS;
        const pose=fk(D,track.frames.subarray(base,base+CHANNELS),track.shapes);
        for (const {wrist,tip} of pose.hands) {
          tips.push(wrist,tip);
          low=Math.min(low,wrist[2],tip[2]);
          high=Math.max(high,wrist[2],tip[2]);
        }
        if (k<=track.shots[S.spot].right+step) {
          high=Math.max(high,pose.ball[2]+D.ballRadius);
        }
      }
      const [x,y]=mul3(tips.reduce(add3,ZERO),1/tips.length);
      samples.push([x,y,(low+high)*.5,Math.max(.37,(high-low)*.5+.20)]);
    }
    // Smooth the camera only. Joint and force samples stay at the exact tick.
    for (let pass=0;pass<2;pass++) {
      const smoothed=samples.map((p,i)=>p.map((v,j)=>
        .25*((samples[i-1]||p)[j]+2*v+(samples[i+1]||p)[j])));
      samples.splice(0,samples.length,...smoothed);
    }
    handViews.set(S.spot,samples);
  }
  const path=handViews.get(S.spot), t=S.tick/step, i=Math.floor(t);
  const [x,y,z,r]=path[i].map((v,j)=>v+((path[i+1]||path[i])[j]-v)*(t-i));
  return D.grip?[[x,y,z],-110,7,r*.86]:[[x,y,z],-31,12,r];
}

// Camera centers are specified in the stance frame. The selected view,
// time, orbit and zoom are preserved when switching between recordings.
function getCamera(width,height,pose) {
  const item=shot(), yawDeg=item.angle-item.yawError, angle=yawDeg*RAD, c=Math.cos(angle), s=Math.sin(angle);
  const at=(x,y,z)=>[item.origin[0]+x*c-y*s,item.origin[1]+x*s+y*c,z];
  const aspect=width/height, fov=33;
  const presets = {
    follow:[at(.165,0,1.185),-35,7,.70],
    front: [at(.15,0,.925),0,4,1.05],
    left:  [at(.18,0,.91),90,4,1.04],
    right: [at(.18,0,.91),-90,4,1.04],
    profile: [at(.166,0,1.206),-81,3,.51],
    hands: S.view==="hands"?handCamera():null,
    wide:  [at(item.distance*.5,0,2.015),-84,8,2.40],
    net:   [[0,0,D.rimZ-.125],148-yawDeg,12,.60],
    ball:  [pose.ball,-85,6,.244]
  };
  const [focus,az,el,r]=presets[S.view==="section"?"follow":S.view];
  const yaw=angle+(az+S.yaw)*RAD, pitch=limit(el+S.pitch,-82,86)*RAD;
  const forward=[Math.cos(yaw)*Math.cos(pitch),Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)];
  const fit={wide:1.17,hands:.97};
  const span=r*Math.max(1,(fit[S.view]||.73)/aspect)/S.zoom;
  const distance=span/Math.tan(.5*fov*RAD);
  const target=add3(focus,S.pan),eye=add3(target,mul3(forward,distance));
  const axes=lookAt(eye,target);
  return {eye,matrix:matmul(perspective(fov,aspect),axes),span,
    right:[axes[0],axes[4],axes[8]], up:[axes[1],axes[5],axes[9]]};
}

function size(canvas,dpr) {
  const w=canvas.clientWidth, h=canvas.clientHeight;
  if (canvas.width!==Math.round(w*dpr) || canvas.height!==Math.round(h*dpr)) {
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
  }
  return [w,h];
}

function context2d(canvas,dpr) {
  const [w,h]=size(canvas,dpr), ctx=canvas.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  ctx.lineCap="round";
  return [ctx,w,h];
}

function dot(ctx,p,r,color,fill) {
  if (!p) return;
  ctx.beginPath();
  ctx.arc(p[0],p[1],r,0,2*PI);
  ctx.lineWidth=1.8;
  if (fill) {ctx.fillStyle=fill;ctx.fill();}
  ctx.strokeStyle=color;
  ctx.stroke();
}

function line(ctx,points,width,color) {
  ctx.strokeStyle=color;ctx.lineWidth=width;
  ctx.beginPath();
  let pen=false;
  for (const pt of points) {
    if (!pt) {pen=false;continue;}
    if (pen) ctx.lineTo(pt[0],pt[1]);
    else ctx.moveTo(pt[0],pt[1]);
    pen=true;
  }
  ctx.stroke();
}

// A projection of the same measured links when WebGL2 is unavailable.
// The visible label distinguishes this view from the robot surface.
function skeleton(ctx,projected,frame,h) {
  const scale=h/(2*Math.tan(16.5*RAD));
  const r=(p,radius)=>p ? Math.max(.7,scale*radius/p[2]) : 1;
  const rod=(p,q,d,color)=>{
    const a=projected(p), b=projected(q);
    if (a&&b) line(ctx,[a,b],r(a,d)+r(b,d),color);
  };
  for (let i=-7;i<=7;i++) {
    rod([i,-8,0],[i,8,0],.005,"#2d4a63");
    rod([-8,i,0],[8,i,0],.005,"#2d4a63");
  }
  for (const [kind,mat,p,q,half] of D.court) {
    if (kind!=="rod"||mat!=="orange") continue;
    const m=rigid(p,q);
    rod(point(m,[0,0,-half[1]]),point(m,[0,0,half[1]]),half[0],"#ff7845");
  }
  if (D.net) for (const [a,b] of D.netEdges)
    rod(frame.nodes[a],frame.nodes[b],D.netRadius,"#a7bacb");
  const centers=frame.transforms.map(m=>point(m,ZERO));
  D.links.forEach(([p],i)=>rod(centers[p],centers[i+2],.025,"#adcbe4"));
  for (const pt of centers.slice(1,-1)) {
    const p=projected(pt);
    dot(ctx,p,r(p,.032),"#91b0cb","#394f65");
  }
  frame.hands.forEach((v,i)=>rod(v.wrist,v.tip,.016,COLORS[i]));
  const ball=projected(frame.ball);
  dot(ctx,ball,r(ball,D.ballRadius),"#ffc193","#ed7729");
}

function patchLoad(track,side,patch) {
  if (S.tick>=D.handSteps) return 0;
  const row=(S.spot*D.handSteps+S.tick)*2+side;
  if (patch<D.grip.count) return track.pressure[row*D.grip.count+patch];
  const n=D.grip.shapes.length/2-D.grip.count;
  return track.housing?.[row*n+patch-D.grip.count]??0;
}

// The line from the nearest centreline point to the ball is the contact
// normal. Mark the midpoint between the two surfaces, as in MuJoCo.
function showPatches(ctx,h,track,pose,proj) {
  const count=D.grip.shapes.length/2, pending=[];
  let selected=null, arrow=null;
  (track.shapes??D.grip.shapes).forEach(([a,b,r,region],index)=>{
    const side=Math.floor(index/count), j=index%count;
    const load=patchLoad(track,side,j);
    const transform=pose.transforms[D.pads[side][0]];
    const p=point(transform,a), q=point(transform,b);
    if ($("shapes").checked) {
      const A=proj(p), B=proj(q);
      if (A&&B) {
        const radius=r*h/(Math.tan(16.5*RAD)*(A[2]+B[2]));
        const tint=region<0?(load>1e-6?"#ff5a6a":"#BBC3D3"):COLORS[side];
        const alpha=load>.000001?"9e":"42";
        if (Math.hypot(...sub3(p,q))<1e-9) dot(ctx,A,Math.max(1,radius),tint+"ae",tint+alpha);
        else {
          line(ctx,[A,B],Math.max(1,2*radius),tint+alpha);
          line(ctx,[A,B],1.15,tint+"c9");
        }
      }
    }
    if (!$("tips").checked) return;
    const focus=track.tipData && !(track.palms && S.palm) && S.metric==="hands" &&
        S.tick<track.gapSteps && side===S.tipSide && j===S.tipPart;
    if (!focus && load<=1e-6) return;
    const v=sub3(q,p), along=dot3(v,v);
    const foot=add3(p,mul3(v,along?limit(dot3(sub3(pose.ball,p),v)/along,0,1):0));
    if (focus) selected=proj(foot);
    if (load<=1e-6) return;
    const ray=sub3(pose.ball,foot);
    const contact=add3(foot,mul3(norm3(ray),(Math.hypot(...ray)+r-D.ballRadius)/2));
    const mark=proj(contact);
    if (mark && selected && side===S.tipSide && j===S.tipPart && load>.1 &&
        track.motion && $("tipVector").checked) {
      // The vector is measured at the solver contact point, in world space.
      // Project its direction at a fixed pixel length for both cameras.
      const velocity=tipSeries(track).vectors[S.tick];
      if (Math.hypot(...velocity)>.01) {
        const end=proj(add3(contact,mul3(norm3(velocity),.01)));
        if (end) {
          const x=end[0]-mark[0],y=end[1]-mark[1],n=Math.hypot(x,y);
          if (n>.2) arrow=[mark,x/n,y/n];
        }
      }
    }
    if (mark) pending.push([mark,region<0?"#ff5a6a":COLORS[side],load]);
  });
  for (const [p,tint,load] of pending.sort((a,b)=>b[0][2]-a[0][2])) {
    const radius=Math.min(9,3+Math.sqrt(load));
    dot(ctx,p,radius+1,"#05121f",tint);
    dot(ctx,p,1.5,"white","white");
  }
  if ($("tips").checked && track.palms && S.palm && S.metric==="hands" && S.tick<track.gapSteps) {
    // Distances come from the nearest point on the cut palm mesh. Draw
    // the actual separation in world space, including at very small gaps.
    const off=((S.spot*track.gapSteps+S.tick)*2+S.tipSide)*8;
    const contact=Array.from(track.palms.subarray(off+5,off+8));
    const ball=add3(pose.ball,mul3(norm3(sub3(contact,pose.ball)),D.ballRadius));
    selected=proj(contact);
    const end=proj(ball);
    if (selected && end) {
      line(ctx,[selected,end],4,"#041221bf");
      line(ctx,[selected,end],1.8,"#eee3ff");
      dot(ctx,end,3.5,"#05121f","#fff");
    }
  }
  if (selected) {
    dot(ctx,selected,12,"#031827b0");
    dot(ctx,selected,10.5,"#ffffff");
  }
  if (arrow) {
    const [[x,y],u,v]=arrow;
    const at=(len,offset=0)=>[x+u*len-v*offset,y+v*len+u*offset];
    const path=[at(14),at(46),at(37,-5),at(46),at(37,5)];
    line(ctx,path,5.3,"#031827c0");
    line(ctx,path,2.4,"#ffcf89");
  }
}

function fingerTotals(track) {
  const totals=new Float64Array(2*(D.grip.regions.length+1));
  const count=D.grip.shapes.length/2;
  (track.shapes??D.grip.shapes).forEach(([a,b,r,region],j)=>{
    if (region<0 && !track.housing) return;
    const side=Math.floor(j/count);
    const group=region<0?D.grip.regions.length:region;
    totals[2*group+side]+=patchLoad(track,side,j%count);
  });
  return totals;
}

function supportCount(forces,side) {
  // The G1 hand table starts with middle, index, ring. Omit the other regions.
  return [0,2,4].filter(i=>forces[i+side]>.1).length;
}

// These signed distances use the same normal, one directed from the
// nearest point on the pad axis to the ball centre. Unloaded occlusions have
// a separate validity flag so the plot can break the line.
function tipSeries(track) {
  const side=S.tipSide, j=S.tipPart, n=track.gapSteps;
  const key=[S.spot,side,j].join("/");
  if (track.series?.key===key) return track.series;
  const force=[], mesh=[], collider=[], vectors=[], speed=[], path=[0], friction=[];
  let peak=null, shallow=null, last=null, fast=null;
  for (let k=0;k<n;k++) {
    const src=((S.spot*D.handSteps+k)*2+side)*D.grip.count+j;
    const pos=(((S.spot*n+k)*2+side)*track.tipCount+j)*3;
    force.push(track.pressure[src]);
    mesh.push(track.tipData[pos+2]?track.tipData[pos]:null);
    collider.push(track.tipData[pos+1]);
    if (track.motion) {
      const off=pos/3*4;
      vectors.push(track.motion.subarray(off,off+3));
      speed.push(Math.hypot(...vectors[k]));
      friction.push(track.motion[off+3]);
      path.push(path[k]+(force[k]>.1?speed[k]*D.dt:0));
      if (force[k]>.1 && (fast===null || speed[k]>speed[fast])) fast=k;
    }
    if (force[k]>1e-6) {
      if (peak===null || force[k]>force[peak]) peak=k;
      if (shallow===null || mesh[k]>mesh[shallow]) shallow=k;
      last=k;
    }
  }
  return track.series={key,force,mesh,collider,peak,shallow,last,vectors,speed,path,friction,fast};
}

function palmSeries(track) {
  const side=S.tipSide, n=track.gapSteps, key=S.spot*2+side;
  if (track.palmSeries?.key===key) return track.palmSeries;
  const force=[], mesh=[], collider=[], housing=[], little=[], thumb=[];
  let peak=null, shallow=0, last=null, limitTick=0;
  for (let k=0;k<n;k++) {
    const src=((S.spot*D.handSteps+k)*2+side)*D.grip.count;
    const offset=((S.spot*n+k)*2+side)*8;
    let total=0;
    for (let j=0;j<D.grip.count;j++) total+=track.pressure[src+j];
    force.push(total);
    for (const [i,row] of [mesh,collider,housing,little,thumb].entries())
      row.push(track.palms[offset+i]);
    if (total>1e-6) {
      if (peak===null || total>force[peak]) peak=k;
      last=k;
    }
    if (mesh[k]<mesh[shallow]) shallow=k;
    if (housing[k]<housing[limitTick]) limitTick=k;
  }
  return track.palmSeries={key,force,mesh,collider,housing,little,thumb,peak,last,shallow,limitTick};
}

function probeSeries(track) {
  return track.palms && S.palm?palmSeries(track):tipSeries(track);
}

function tipMeter(track) {
  const palm=!!track.palms && S.palm;
  const data=probeSeries(track), k=S.tick, end=track.gapSteps-1;
  if (track!==tipMeter.track || palm!==tipMeter.palm) {
    tipMeter.track=track; tipMeter.palm=palm;
    $("probeMode").disabled=!track.palms;
    $("probeMode").value=palm?"palm":"tip";
    $("tipPart").hidden=$("tipHint").hidden=palm;
    $("palmParts").hidden=$("palmHint").hidden=!palm;
    $("tipPeak").title=palm?"整手各部位法向力之和最大的一帧":"指尖法向力最大的一帧";
    $("tipWeak").textContent=palm?"最近掌面":"最浅接触";
    $("tipWeak").title=palm?"可见掌面距球最近的一帧":"指尖承力时，手模径向间距最大的一帧";
    $("tipLast").title=palm?"这只手最后一次承力":"指尖最后一次承力";
    $("forceTitle").textContent=palm?"整手法向力":"法向力";
    $("surfaceTitle").textContent=palm?"可见掌面":"手模";
    $("surfaceTitle").title=palm?"手腕坐标系沿指向保留至 "+track.palmCutMm+" mm":"指尖沿球心连线测量";
    $("colliderTitle").textContent=palm?"掌部碰撞体":"指端碰撞体";
    $("tipChart").setAttribute("aria-label",palm?"整手法向力和掌面间距曲线，点击或拖动逐帧定位":"指尖法向力与径向间距曲线，点击或拖动逐帧定位");
  }
  const signed=mm=>k>end?"—":mm===null?"遮挡":(mm>0?"+":"")+mm.toFixed(3)+" mm";
  const tint=COLORS[S.tipSide];
  $("tipForceLabel").style.color=tint;
  $("tipForce").textContent=k>end?"—":data.force[k].toFixed(3)+" N";
  $("tipMesh").textContent=signed(data.mesh[k]);
  $("tipBall").textContent=signed(data.collider[k]);
  $("tipSlip").hidden=palm || !track.motion;
  if (palm) {
    $("palmHousing").textContent=signed(data.housing[k]);
    $("palmLittle").textContent=signed(data.little[k]);
    $("palmThumb").textContent=signed(data.thumb[k]);
  } else if (track.motion) {
    const loaded=k<=end && data.force[k]>.1;
    $("tipFast").disabled=data.fast===null;
    $("tipSpeed").textContent=loaded?data.speed[k].toFixed(1)+" mm/s":"—";
    $("tipFriction").textContent=loaded?(data.friction[k]*100).toFixed(1)+"%":"—";
    $("tipPath").textContent=data.path[Math.min(end+1,k)].toFixed(2)+" mm";
  }
  for (const id of ["tipPeak","tipLast","tipWeak"]) $(id).disabled=data.last===null;
  const [ctx,w,h]=context2d($("tipChart"),Math.min(2,devicePixelRatio||1));
  if (w<60 || h<10) return;
  const peak=Math.max(1,Math.ceil(data.force[data.peak]??0));
  const x=i=>38+(w-43)*i/end, zero=h*(palm ? .932 : .73), base=h*.42;
  ctx.font="10px monospace";
  ctx.fillStyle="#9fb4c9";
  ctx.fillText(peak+" N",0,11);
  ctx.fillText(palm?"75 mm":"+2 mm",0,palm?h*.61:zero-8);
  ctx.fillText(palm?"0 mm":"−2 mm",0,h-2);
  ctx.fillText("0",22,base);
  for (const y of [base,zero]) line(ctx,[[38,y],[w-5,y]],1,"#466078");
  for (const ms of [0,150,300,450,600]) {
    if (ms>millis(end)) continue;
    const t=x(ms/MS);
    line(ctx,[[t,1],[t,h-1]],1,"#23394a");
    ctx.fillText(ms+" ms",Math.min(t+3,w-40),11);
  }
  const plot=(series,scale,color)=>{
    const pts=series.map((v,i)=>v===null?null:[x(i),scale(v)]);
    line(ctx,pts,1.55,color);
    if (pts[k]) dot(ctx,pts[k],2,"#0d1b29",color);
  };
  if (k<=end) line(ctx,[[x(k),1],[x(k),h-1]],1.3,"#ffffffb3");
  plot(data.force,f=>base-(base-3)*f/peak,tint);
  const scale=mm=>palm?zero-limit(mm,-5,75)*h*.0058:zero-limit(mm,-2,2)*h*.113;
  plot(data.mesh,scale,"#cec1ff");
  ctx.setLineDash([4,3]);
  plot(data.collider,scale,"#92cffa");
  ctx.setLineDash([]);
}

function bindProbe() {
  const order=[4,1,0,2,3];
  for (const j of order) $("tipPart").add(new Option(D.grip.regions[j],String(j)));
  for (const id of ["tipSide","tipPart"]) {
    $(id).value=String(S[id]);
    $(id).onchange=e=>{
      S[id]=Number(e.target.value);
      $("tips").checked=true;
      invalidate();
    };
  }
  for (const [id,key] of [["tipPeak","peak"],["tipWeak","shallow"],["tipLast","last"]]) {
    $(id).onclick=()=>{
      const tick=probeSeries(active())[key];
      if (tick!==null) seek(tick);
    };
  }
  $("probeMode").onchange=e=>{
    S.palm=e.target.value==="palm";
    if (S.palm && S.view==="section") setView("hands");
    $("tips").checked=true;
    invalidate();
  };
  $("palmLimit").onclick=()=>seek(palmSeries(active()).limitTick);
  $("tipVector").checked=initial.get("tipVector")==="1";
  $("tipVector").onchange=()=>{
    if ($("tipVector").checked) $("tips").checked=true;
    invalidate();
  };
  $("tipFast").onclick=()=>{
    const k=tipSeries(active()).fast;
    if (k===null) return;
    $("tipVector").checked=$("tips").checked=true;
    seek(k);
  };
  const chart=$("tipChart");
  function locate(e) {
    const b=chart.getBoundingClientRect();
    seek(limit((e.clientX-b.left-38)/(b.width-43),0,1)*(active().gapSteps-1));
  }
  chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);locate(e);};
  chart.onpointermove=e=>{if (chart.hasPointerCapture(e.pointerId)) locate(e);};
}

function forceTable(track) {
  const table=$("contactTable");
  table.hidden=S.metric!=="hands";
  $("tipProbe").hidden=table.hidden || !track.tipData;
  if (!$("tipProbe").hidden) tipMeter(track);
  const gapBox=$("meshGaps");
  gapBox.hidden=table.hidden || !track.gaps;
  if (!gapBox.hidden) {
    for (const [side,id] of ["leftGap","rightGap"].entries()) {
      const row=(S.spot*track.gapSteps+S.tick)*2+side;
      const mm=track.gaps[row];
      $(id).textContent=S.tick>=track.gapSteps?"—":
        (mm>0?"间隙 ":"重叠 ")+Math.abs(mm).toFixed(3)+" mm";
    }
  }
  if (table.hidden) return;
  const totals=fingerTotals(track);
  if (!gapBox.hidden) {
    $("supportLabel").textContent=track.tipData?"三指尖 > 0.1 N":"三指承力 > 0.1 N";
    for (const [side,id] of ["lSupport","rSupport"].entries()) {
      const count=track.tipData?[0,1,2].filter(j=>patchLoad(track,side,j)>.1).length:supportCount(totals,side);
      $(id).textContent=S.tick>=D.handSteps?"—":count+" / 3";
    }
  }
  Array.from(table.children).forEach(cell=>{
    const x=totals[Number(cell.dataset.channel)];
    cell.querySelector("span").textContent=S.tick>=D.handSteps?"—":x.toFixed(2);
    cell.querySelector("i").style.width=Math.min(100,100*x/65)+"%";
  });
}

function annotations(ctx,w,h,track,frame,cam,wire) {
  const proj=p=>project(cam.matrix,p,w,h);
  if (wire) skeleton(ctx,proj,frame,h);
  if (wire && S.view==="ball") {
    const ball=frame.transforms.at(-1);
    const visible=direction=>{
      const v=point(ball,mul3(direction,D.ballRadius),0);
      const p=add3(frame.ball,v);
      return dot3(sub3(cam.eye,p),v)>0?proj(p):null;
    };
    for (const dim of [0,2]) {
      const ring=Array.from({length:97},(_,k)=>{
        const t=2*PI*k/96;
        return visible(dim===0?[0,Math.sin(t),Math.cos(t)]:[Math.cos(t),Math.sin(t),0]);
      });
      line(ctx,ring,2.5,"#602d13");
    }
    dot(ctx,visible(norm3([.51,-.35,.78])),4,"white","#ffffee");
  }
  if ($("trail").checked) {
    const past=[],future=[];
    for (let i=Math.max(0,track.shots[S.spot].right);i<=LAST;i+=4) {
      const pt=proj(getRow(i,track).subarray(36,39));
      (i<=S.tick?past:future).push(pt);
    }
    ctx.setLineDash([3,6]);
    line(ctx,future,1.65,"#fff1d7aa");
    ctx.setLineDash([]);
    line(ctx,past,2.6,"#ffb754eb");
  }
  if (S.wrist) {
    const hand=frame.hands[1], pivot=proj(hand.wrist);
    for (const [i,point] of [hand.tip,hand.axis].entries()) {
      const end=proj(point);
      if (!end || !pivot) continue;
      line(ctx,[pivot,end],4.8,"#071520a8");
      line(ctx,[pivot,end],2.4,COLORS[i]);
      dot(ctx,end,4,COLORS[i],"#071520ba");
    }
  }
  if (D.grip) return showPatches(ctx,h,track,frame,proj);
  if (!$("tips").checked) return;
  frame.hands.forEach((hand,i)=>{
    const p=proj(hand.tip);
    if (!p || p[0]<0 || p[0]>w || p[1]<0 || p[1]>h) return;
    const wrist=proj(hand.wrist);
    if (!S.wrist || i===0) {
      ctx.setLineDash([4,4]);line(ctx,[p,wrist],1.4,COLORS[i]);ctx.setLineDash([]);
    }
    const dir=p[0]>w*.5?1:-1, lift=i===0?1:-1;
    const x=limit(p[0]+dir*58,44,w-44), y=limit(p[1]+lift*36,20,h-20);
    line(ctx,[p,[x,y]],1.6,COLORS[i]);
    if (!S.wrist || i===0) dot(ctx,p,6,COLORS[i],"#0c1b2aaa");
    const txt=(i?"右":"左")+" "+(S.tick>=D.handSteps?"—":getRow(S.tick,track)[43+i].toFixed(1)+" N");
    ctx.font="600 12px system-ui,sans-serif";ctx.textAlign="center";
    const width=ctx.measureText(txt).width+16;
    ctx.fillStyle="#091522ee";ctx.beginPath();
    ctx.roundRect(x-width/2,y-12,width,24,6);ctx.fill();
    ctx.fillStyle=COLORS[i];ctx.fillText(txt,x,y+4);
  });
}

function phase() {
  const item=shot(), k=S.tick;
  if (item.onsets && k<item.left) {
    const row=getRow(k), l=row[43]>1e-6, r=row[44]>1e-6;
    if (!l && !r) return item.onsets.every(t=>t===null||k<t)?"自由下落":"双手未承力";
    if (!l || !r) return l?"左手承力":"右手承力";
  }
  if (k<item.left) return "双手持球";
  if (k<item.right) return "辅助手已离球";
  if (k===item.right) return "右手离球";
  if (item.impact!==null && k===item.impact) return "回弹触碰身体";
  if (item.bounce!==null && k===item.bounce) return "首次落地";
  if (item.lateTick!=null && k===D.handSteps) return "计分截止";
  if (k===item.lateTick) return "超时后穿过篮圈";
  if (k>=D.handSteps) return "回稳观察";
  const [first,last]=item.net;
  if (first!==null && k>=first && k<=last) return "篮球触网";
  if (last!==null && k>last) return "触网结束";
  if (k<=item.right+Math.round(.55/D.dt)) return "离手后随挥";
  return "收臂";
}

// Compute this small window only for selected shots. Use exactly the
// same float32 poses for the chart, the crossing and both 3D markers.
function wristTrace() {
  const stats=active().peaks[S.spot];
  if (!stats.trace) {
    const release=shot().right;
    const start=Math.max(0,release-Math.round(.1/D.dt));
    const end=Math.min(LAST,release+Math.round(.25/D.dt));
    const angles=[];
    let dip=null;
    for (let k=start;k<=end;k++) {
      const right=fk(D,getRow(k),active().shapes).hands[1];
      angles.push([right.elevation,right.finger]);
      if (dip===null && k>=release && right.finger<0) dip=k;
    }
    stats.trace={start,end,dip,angles};
  }
  return stats.trace;
}
// q[k] * conjugate(q[k-1]) gives the change in the fixed world frame.
// Resolve q and -q to the same short rotation before taking its logarithm.
function ballRate(track,k) {
  if (!k) return 0;
  const p=getRow(k-1,track), q=getRow(k,track);
  const a=p.subarray(40,43),b=q.subarray(40,43);
  const v=add3(sub3(mul3(b,p[39]),mul3(a,q[39])),cross3(a,b));
  const w=p[39]*q[39]+dot3(a,b), n=Math.hypot(...v);
  if (n<1e-12) return 0;
  const theta=track.shots[S.spot].angle*RAD;
  const rate=(w<0?-2:2)*Math.atan2(n,Math.abs(w))/(n*D.dt);
  return rate*(v[0]*Math.sin(theta)-v[1]*Math.cos(theta));
}

function handRate(last,now) {
  let squared=0;
  for (let j=0;j<12;j++) if (j%4!==3) squared+=(now[j]-last[j])**2;
  return 2*Math.asin(Math.min(1,Math.sqrt(squared/8)))/D.dt;
}

function spinTrace() {
  const stats=active().peaks[S.spot];
  if (stats.spin) return stats.spin;
  const {start,end}=wristTrace(), angles=[], turns=new Float64Array(D.frames);
  const hand=D.pads[1][0];
  let prior=fk(D,getRow(Math.max(0,start-1))).transforms[hand];
  for (let k=start;k<=LAST;k++) {
    const rate=ballRate(active(),k);
    if (k>shot().right) turns[k]=turns[k-1]+rate*D.dt/(2*PI);
    if (k>end) continue;
    const current=fk(D,getRow(k)).transforms[hand];
    angles.push([handRate(prior,current),rate]);
    prior=current;
  }
  return stats.spin={start,end,angles,turns};
}

// Derive the height datum from the head collision sphere, independently
// in each pose. Its center moves as the trunk and waist rotate.
function posture(pose) {
  const [body,offset,radius]=D.crown;
  const crown=point(pose.transforms[body],offset)[2]+radius;
  const [left,right]=pose.hands;
  const v=sub3(right.wrist,point(pose.transforms[D.elbows[1]],ZERO));
  const arm=Math.atan2(v[2],Math.hypot(v[0],v[1]))/RAD;
  const margins=pose.hands.map(a=>100*(a.wrist[2]-crown));
  const held=margins.every(h=>h>0) && left.finger>=65 && right.finger<=-10 && arm>=45;
  return {arm,margins,held};
}

function holdTrace() {
  const stats=active().peaks[S.spot];
  if (stats.hold) return stats.hold;
  const start=wristTrace().start, end=Math.min(LAST,shot().right+Math.round(.70/D.dt));
  const angles=[];
  let entry=null, first=null, last=null;
  for (let k=start;k<=end;k++) {
    const {held,margins}=posture(fk(D,getRow(k)));
    angles.push(margins);
    if (!held || k<shot().right) {entry=null;continue;}
    if (entry===null) entry=k;
    if (first===null || k-entry>last-first) {first=entry;last=k;}
  }
  return stats.hold={start,end,angles,first,last,span:first===null?0:millis(last-first)};
}

const motionTrace=()=>S.hold?holdTrace():S.spin?spinTrace():wristTrace();
function motionChart() {
  const {start,end,angles,first,last}=motionTrace();
  const [ctx,w,h]=context2d($("forces"),Math.min(2,devicePixelRatio||1));
  const x=k=>5+(w-10)*(k-start)/(end-start);
  const lo=Math.min(S.spin?-2:S.hold?-5:-20,...angles.flat()), hi=Math.max(S.spin?24:S.hold?12:80,...angles.flat());
  const y=a=>h-22-(h-30)*(a-lo)/(hi-lo);
  if (S.hold && first!==null) {
    ctx.fillStyle="#68ecca29";ctx.fillRect(x(first),4,Math.max(x(last)-x(first),1),h-23);
  }
  for (const a of [0,S.spin?20:S.hold?10:45]) line(ctx,[[5,y(a)],[w-5,y(a)]],1,a?"#334759":"#8699ab");
  ctx.setLineDash([3,3]);
  line(ctx,[[x(shot().right),4],[x(shot().right),h-19]],1,"#b8c7d3");
  ctx.setLineDash([]);
  ctx.font="11px ui-monospace,monospace";ctx.fillStyle="#b9ccdf";
  ctx.textAlign="left";ctx.fillText(millis(start-shot().right)+" ms",4,h-4);
  if (!S.hold) {ctx.textAlign="center";ctx.fillText("离球",x(shot().right),h-4);}
  ctx.textAlign="right";ctx.fillText("+"+millis(end-shot().right)+" ms",w-4,h-4);
  ctx.fillText(S.spin?"0":S.hold?"头顶":"0°",w-4,y(0)-4);
  for (const i of [0,1]) {
    line(ctx,angles.map((row,k)=>[x(start+k),y(row[i])]),1.9,COLORS[i]);
  }
  if (S.tick>=start && S.tick<=end) {
    line(ctx,[[x(S.tick),3],[x(S.tick),h-17]],1.1,"#f9fcff");
    angles[S.tick-start].forEach((a,i)=>dot(ctx,[x(S.tick),y(a)],3,COLORS[i],"#102942"));
  }
}
const chartEnd = () => S.feet ? LAST-1 : Math.min(LAST-1,shot().right+Math.round(.055/D.dt));
const forceIndex = () => S.feet ? 46 : 43;
function chart() {
  const [ctx,w,h]=context2d($("forces"),Math.min(2,devicePixelRatio||1)), end=chartEnd();
  const col=forceIndex(), stats=active().peaks[S.spot];
  const x=k=>5+(w-10)*k/end, max=S.feet?stats.feet:stats.hands, y=f=>h-21-f*(h-30)/max;
  for (const f of [0,.5*max,max]) line(ctx,[[5,y(f)],[w-5,y(f)]],1,"#2b4156");
  ctx.font="11px ui-monospace,monospace";ctx.fillStyle="#a0b7cb";
  ctx.textAlign="left";ctx.fillText("0",4,h-4);
  ctx.textAlign="right";ctx.fillText(millis(end)+" ms",w-4,h-4);
  for (const i of [1,0]) {
    const points=[];
    for (let k=0;k<=end;k++) points.push([x(k),y(getRow(k)[col+i])]);
    line(ctx,points,1.85,COLORS[i]);
    const release=S.feet?stats.minimum[i]:i===0?shot().left:shot().right;
    ctx.setLineDash([2,4]);
    line(ctx,[[x(release),5],[x(release),y(0)]],1.2,COLORS[i]);
    ctx.setLineDash([]);
  }
  if (S.tick<=end) {
    line(ctx,[[x(S.tick),3],[x(S.tick),h-17]],1.1,"#f9fcff");
    for (const i of [0,1]) dot(ctx,[x(S.tick),y(getRow()[col+i])],3,COLORS[i],"#102942");
  }
}

let drawSurface=null, frame=null, pairFrame=null, cam=null, queued=0, lastKey="", anchor=0;
const pointers=new Map();

function caption(track,pose) {
  const item=track.shots[S.spot];
  const score=item.swish?"空心":item.made?"命中":item.lateTick!=null?"超时进球":"未中";
  if (S.feet) {
    if (S.tick===LAST) return track.label+"　"+score;
    const row=getRow(S.tick,track);
    return track.label+"　左 "+row[46].toFixed(1)+"　右 "+row[47].toFixed(1)+" N";
  }
  if (S.spin) return track.label+"　后旋 "+ballRate(track,S.tick).toFixed(1)+" rad/s";
  if (S.hold) return track.label+"　左腕 "+(pose.hands[0].wrist[2]*100).toFixed(1)+" cm";
  if (S.wrist) return track.label+"　指轴 "+pose.hands[1].finger.toFixed(1)+"°";
  if (D.grip && S.view==="ball" && S.tick<=item.right+20) {
    const values=fingerTotals(track);
    if (track.gaps && S.tick*D.dt<.33) {
      return track.label+"　左 "+supportCount(values,0)+"/3　右 "+supportCount(values,1)+"/3";
    }
    return track.label+"　中指 "+values[1].toFixed(1)+"　食指 "+values[3].toFixed(1)+" N";
  }
  return track.label+"　"+(S.view==="hands"||S.tick<=item.right+150
    ? (D.grip?"中指尖 ":"接触中心 ")+pose.hands[1].elevation.toFixed(1)+"°" : score);
}

function draw() {
  queued=0;
  if (!active().frames) return;
  const other=D.tracks[S.compare];
  const key=[S.take,S.spot,S.tick,S.compare].join("/");
  if (lastKey!==key) {
    frame=poseAt(S.tick);
    pairFrame=other?poseAt(S.tick,other):null;
    lastKey=key;
  }
  const reduced=S.playing || pointers.size>0;
  const ratio=Math.min(reduced?1.25:2,devicePixelRatio||1);
  const stage=$("stage"), [width,height]=size(stage,ratio);
  if (!width||!height) return;
  const across=other && width>height*1.16;
  const stack=other && !across;
  const w=across?width/2:width, h=stack?height/2:height;
  cam=getCamera(w,h,frame);
  $("surface").classList.toggle("across",!!across);
  $("surface").classList.toggle("stack",!!stack);
  const cutting=S.view==="section" && S.tick<active().gapSteps;
  $("surface").classList.toggle("cutting",cutting);
  let cuts,span;
  if (cutting) {
    cuts=[fingerSection(active(),frame)];
    if (other) cuts.push(fingerSection(other,pairFrame));
    span=Math.max(...cuts.map(c=>Math.abs(c.gap)+Math.max(5.4,2.58*c.r)));
  }
  const marks=$("marks");
  marks.hidden=!cutting && !!drawSurface && !S.wrist && !$("trail").checked && !$("tips").checked && !$("shapes").checked;
  if (D.grip) forceTable(active());
  const ctx=marks.hidden?null:context2d(marks,ratio)[0];
  function pane(track,pose,x,y,clear) {
    if (cutting) {
      ctx.save();ctx.translate(x,y);
      ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
      drawSection(ctx,w,h,track,cuts[track===other?1:0],span);
      ctx.restore();
      return;
    }
    const lens=S.view==="ball" && other===track?getCamera(w,h,pose):cam;
    if (drawSurface) {
      const x0=Math.round(x*ratio), y0=Math.round(y*ratio), y1=Math.round((y+h)*ratio);
      const viewport=[x0,stage.height-y1,Math.round((x+w)*ratio)-x0,y1-y0];
      drawSurface(pose,lens.matrix,lens.eye,reduced,viewport,clear,$("glass").checked);
    }
    if (ctx) {
      ctx.save();ctx.translate(x,y);
      ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
      annotations(ctx,w,h,track,pose,lens,!drawSurface);
      ctx.restore();
    }
  }
  pane(active(),frame,0,0,true);
  if (other) {
    pane(other,pairFrame,across?w:0,stack?h:0,false);
    $("which").textContent=caption(active(),frame);
    $("peer").textContent=caption(other,pairFrame);
  } else $("which").textContent=S.spin||S.hold?caption(active(),frame):active().label;
  const measures=getRow();
  if (S.spin) {
    const {turns}=spinTrace(), hand=D.pads[1][0];
    const rate=S.tick?handRate(fk(D,getRow(S.tick-1)).transforms[hand],frame.transforms[hand]):0;
    $("lf").textContent=rate.toFixed(1);
    $("rf").textContent=ballRate(active(),S.tick).toFixed(1);
    $("spinTurns").textContent=S.tick<shot().right?"—":turns[S.tick].toFixed(3)+" 圈";
  } else if (S.hold) {
    const {margins,arm}=posture(frame);
    $("lf").textContent=margins[0].toFixed(1);
    $("rf").textContent=margins[1].toFixed(1);
    $("guideAngle").textContent=frame.hands[0].finger.toFixed(1)+"°";
    $("armAngle").textContent=arm.toFixed(1)+"°";
  } else if (S.wrist) {
    $("lf").textContent=frame.hands[1].elevation.toFixed(1);
    $("rf").textContent=frame.hands[1].finger.toFixed(1);
  } else {
    for (const [key,i] of [["lf",forceIndex()],["rf",forceIndex()+1]]) {
      $(key).textContent=S.tick>=(S.feet?LAST:D.handSteps)?"—":measures[i].toFixed(1);
    }
  }
  $("gap").textContent=S.tick===LAST?"—":measures[45].toFixed(1)+" mm";
  $("elev").textContent=frame.hands[1].elevation.toFixed(1)+"°";
  $("finger").textContent=frame.hands[1].finger.toFixed(1)+"°";
  $("bend").textContent=frame.hands[1].bend.toFixed(1)+"°";
  $("heights").textContent=frame.hands.map(a=>a.wrist[2].toFixed(2)).join(" / ")+" m";
  $("ballZ").textContent=frame.ball[2].toFixed(3)+" m";
  const sensor=shot().sensor;
  if (sensor) {
    const count=ticks=>ticks.filter(k=>k<=S.tick).length;
    let note=sensor.rate+" Hz · 延迟 "+millis(sensor.latency)+" ms　已收 "+count(sensor.received)+" 包 · 缺 "+count(sensor.missing)+" 包";
    if (sensor.fallback!==null && S.tick>=sensor.fallback) {
      note+=" · "+millis(sensor.fallback)+" ms 起切至纯关节";
    } else if (sensor.cut!==null && S.tick>=sensor.cut) {
      note+=" · 已断流，等待下一包";
    }
    $("sensor").textContent=note;
  }
  $("phase").textContent=phase()+" · "+millis(S.tick)+" ms"+(drawSurface?"":" · 骨架模式");
  $("clock").textContent=seconds(S.tick);
  $("fill").style.width=(100*S.tick/LAST)+"%";
  $("seek").value=String(S.tick);
  $("seek").setAttribute("aria-valuetext",millis(S.tick)+" 毫秒");
  for (const btn of $("events").children) {
    btn.setAttribute("aria-pressed",String(Number(btn.dataset.frame)===S.tick));
  }
  if (S.wrist || S.spin || S.hold) motionChart(); else chart();
}

function invalidate() {
  if (!queued) queued=requestAnimationFrame(draw);
}

function sync() {
  const info=shot();
  const paired=S.compare!==null;
  $("surface").classList.toggle("pair",paired);
  $("pairLegend").hidden=$("peerHud").hidden=!paired;
  $("compare").value=paired?String(S.compare):"";
  for (const opt of $("compare").options) opt.disabled=opt.value===String(S.take);
  $("hud").textContent=info.name;
  $("which").textContent=active().label;
  $("result").textContent=info.swish?"空心命中":info.made?"命中":info.lateTick!=null?"超时进球 · 不计分":"未命中";
  $("result").classList.toggle("notmade",!info.made);
  $("spot").value=String(S.spot);
  $("bearing").textContent=info.distance.toFixed(2)+" m　"+Number(info.angle.toFixed(2))+"°";
  $("trial").hidden=info.seed===undefined;
  $("sensor").hidden=!info.sensor;
  if (info.seed!==undefined) {
    const link=document.createElement("a");
    link.href=info.tape; link.download=info.tape; link.textContent="传感器记录 ↓";
    const correction=info.jitterPhase!=null?"　高噪声修正 · 相位 "+info.jitterPhase:"";
    const roll=info.fallbackRoll?"　断流后独立限腕":"";
    $("trial").replaceChildren(
      "偏航 "+info.yawError.toFixed(2)+"°　控制延迟 "+info.delay+" ms　"+(info.stable?"已回稳":"未回稳")+correction+roll,
      document.createElement("br"),link,"种子 "+info.seed);
  }
  $("apex").textContent="最高点 "+info.apex.toFixed(2)+" m";
  $("lead").textContent="左手提前 "+millis(info.right-info.left)+" ms";
  $("spinDetails").hidden=!S.spin;
  $("holdDetails").hidden=!S.hold;
  if (S.hold) {
    const {first,last,span}=holdTrace();
    $("lead").textContent="定型 "+span+" ms";
    $("held").textContent=first===null?"无":millis(first-info.right)+" – "+millis(last-info.right)+" ms";
  }
  if (S.spin) {
    $("lead").textContent="离球 "+millis(info.right)+" ms";
    $("spinRelease").textContent=info.backspin.toFixed(2)+" rad/s";
    const reason={hold:"持球偏差",tracking:"跟踪状态",forecast:"负载或落点",range:"距离",
      travel:"关节行程",grip:"指端接触",dynamics:"持球响应"};
    $("spinGate").textContent=info.jitterPhase!=null?"高噪声修正":!info.spinGate?"基础动作":info.spinGate==="active"?"后旋已启用":
      "回退 · "+(reason[info.spinGate]||info.spinGate);
  }
  if (S.feet) {
    const load=getRow(info.lightest)[46+info.lightFoot];
    $("lead").textContent="最低 "+load.toFixed(1)+" N";
  }
  const axis=wristTrace().dip;
  const after=k=>k===null?"—":"离球后 "+millis(k-info.right)+" ms";
  $("dip").textContent=after(info.dip);
  $("axisDip").textContent=after(axis);
  $("showHands").setAttribute("aria-pressed",String(!S.feet&&!S.wrist&&!S.spin&&!S.hold));
  $("showFeet").setAttribute("aria-pressed",String(S.feet));
  $("showWrist").setAttribute("aria-pressed",String(S.wrist));
  $("showSpin").setAttribute("aria-pressed",String(S.spin));
  $("showHold").setAttribute("aria-pressed",String(S.hold));
  const labels={
    spin:["右手角速度","篮球后旋","rad/s","右手角速度与篮球后旋"],
    wrist:[D.grip?"中指尖":"接触中心","手指轴线","°",D.grip?"右手指轴与中指尖仰角":"右手指轴与接触中心仰角"],
    hold:["左腕高出头顶","右腕高出头顶","cm","双腕相对头顶高度"],
    feet:["左脚 · 支撑","右脚 · 支撑","N","双脚地面反力"],
    hands:["左手 · 辅助","右手 · 投篮","N","双手对球的法向力"]
  };
  const [left,right,unit,description]=Object.hasOwn(labels,S.metric)?labels[S.metric]:labels.hands;
  $("leftTitle").textContent=left;
  $("rightTitle").textContent=right;
  document.querySelectorAll(".readout .unit").forEach(node=>node.textContent=unit);
  $("forces").setAttribute("aria-label",description+"曲线，点击定位");
  Array.from($("takes").children).forEach((btn,i)=>{
    btn.setAttribute("aria-pressed",String(i===S.take));
  });
  const events=[
    ["左手离球",info.left],["右手离球",info.right],
    ["随挥 +250",info.right+Math.round(.25/D.dt)],
    ["随挥 +550",info.right+Math.round(.55/D.dt)],
    ["最近间距",info.closest],["首次触网",info.net[0]],
    [D.grip?"中指尖向下":"接触中心向下",info.dip],[(info.lightFoot?"右脚":"左脚")+"最轻",info.lightest],
    ["指轴向下",axis],["随挥 +120",info.right+Math.round(.12/D.dt)],
  ];
  if (D.grip) {
    const first=info.onsets.map((k,i)=>[i?"右手初触":"左手初触",k])
      .filter(([,k])=>k>0).sort((a,b)=>a[1]-b[1]);
    const free=info.onsets.every(k=>k>0);
    events.unshift([free?"自由下落":"起始托球",0],...first,["举球",Math.round(.39/D.dt)]);
    if (info.pushTick!=null) events.unshift(["双指推球",info.pushTick]);
    if (info.supportTick!=null) events.unshift(["三指托球",info.supportTick]);
  }
  if (S.spin) events.push(["离球 +20",info.right+Math.round(.02/D.dt)],["球到最高点",info.apexTick]);
  if (S.hold) events.push(["开始定型",holdTrace().first],["定型结束",holdTrace().last]);
  if (LAST>D.handSteps) events.push(["接近篮圈",info.nearRim],["首次落地",info.bounce],["回弹触身",info.impact]);
  if (info.lateTick!=null) events.push(["计分截止",D.handSteps],["超时进球",info.lateTick]);
  if (info.sensor) {
    if (info.sensor.cut!==null && info.sensor.cut<=LAST) events.push(["相机断流",info.sensor.cut]);
    events.push(["切至纯关节",info.sensor.fallback]);
  }
  $("ticks").replaceChildren();
  $("events").replaceChildren();
  for (const [label,k] of events) {
    if (k===null) continue;
    const mark=document.createElement("i");
    mark.style.left=(100*k/LAST)+"%";
    $("ticks").append(mark);
    const button=document.createElement("button");
    button.textContent=label;
    button.dataset.frame=String(k);
    const time=document.createElement("time");
    time.textContent=String(millis(k));
    button.append(time);
    button.onclick=()=>{
      seek(k);
      if (label==="三指托球" || label==="双指推球") {
        S.metric="hands"; sync(); setView("ball");
        if (label==="三指托球") {
          S.zoom=1.23; S.yaw=-34; S.pitch=4; S.pan=[0,0,-.025];
        } else {
          S.zoom=1.32; S.yaw=-37; S.pitch=-3; S.pan=[0,0,-.096];
        }
      }
      else if (label.endsWith("初触") || label==="自由下落") {
        S.metric="hands"; sync();
        if (!["hands","ball"].includes(S.view)) setView("ball");
      }
      else if (label.endsWith("最轻")) { S.metric="feet"; sync(); setView("right"); }
      else if (label.endsWith("向下") || label==="随挥 +120") { S.metric="wrist"; sync(); setView("hands"); }
      else if (label.includes("定型")) setView("profile");
      else if (label==="离球 +20" || label==="球到最高点") setView("ball");
      else if (["首次触网","接近篮圈","计分截止","超时进球"].includes(label)) setView("net");
      else if (label==="首次落地" || label==="回弹触身") setView("wide");
      else if (S.view==="net") setView("follow");
    };
    $("events").append(button);
  }
  invalidate();
}

function setView(view) {
  S.view=view;
  S.yaw=S.pitch=0;
  S.pan=[0,0,0];
  S.zoom=1;
  for (const b of views) b.setAttribute("aria-pressed",String(b.dataset.view===S.view));
  invalidate();
}

let playFrame=0;
function playing(enable) {
  S.playing=enable;
  $("play").setAttribute("aria-label",enable?"暂停":"播放");
  $("playIcon").setAttribute("d",enable?"M5 4h5v16H5zM14 4h5v16h-5z":"M6 4v16l14-8z");
  cancelAnimationFrame(playFrame);
  if (enable) {
    if (S.tick===LAST) S.tick=0;
    anchor=performance.now()-S.tick*MS/Number($("rate").value);
    playFrame=requestAnimationFrame(advance);
  }
  invalidate();
}

function advance(now) {
  if (!S.playing) return;
  const elapsed=(now-anchor)*Number($("rate").value);
  S.tick=limit(Math.round(elapsed/MS),0,LAST);
  if (S.tick===LAST) {
    if ($("loop").checked) anchor=now;
    else {playing(false);return;}
  }
  if (queued) cancelAnimationFrame(queued);
  draw();
  playFrame=requestAnimationFrame(advance);
}

function seek(tick) {
  if (S.playing) playing(false);
  S.tick=limit(Math.round(tick),0,LAST);
  invalidate();
}

function orbit() {
  const stage=$("stage");
  stage.addEventListener("contextmenu",e=>e.preventDefault());
  stage.addEventListener("pointerdown",e=>{
    if (S.view==="section") return;
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,[e.clientX,e.clientY]);
  });
  stage.addEventListener("pointermove",e=>{
    const id=e.pointerId;
    if (!pointers.has(id)||!cam) return;
    const [x,y]=pointers.get(id);
    const dx=e.clientX-x, dy=e.clientY-y;
    if (pointers.size>1) {
      const other=Array.from(pointers).find(([p])=>p!==id)[1];
      const d0=Math.hypot(other[0]-x,other[1]-y);
      const d1=Math.hypot(other[0]-e.clientX,other[1]-e.clientY);
      if (d0>1 && d1>1) S.zoom=limit(S.zoom*d1/d0,.33,7);
    } else if (e.buttons===2 || e.buttons===4 || e.shiftKey) {
      const step=2*cam.span/stage.clientHeight*($("surface").classList.contains("stack")?2:1);
      S.pan=add3(S.pan,add3(mul3(cam.right,-dx*step),mul3(cam.up,dy*step)));
    } else {
      S.yaw-=dx*.44;
      S.pitch=limit(S.pitch+dy*.36,-95,85);
    }
    pointers.set(id,[e.clientX,e.clientY]);
    invalidate();
  });
  stage.addEventListener("lostpointercapture",e=>{pointers.delete(e.pointerId);invalidate();});
  stage.addEventListener("wheel",e=>{
    if (S.view==="section") return;
    e.preventDefault();
    const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?stage.clientHeight:1);
    S.zoom=limit(S.zoom*Math.exp(-delta*.0014),.33,7);
    invalidate();
  },{passive:false});
  stage.addEventListener("dblclick",()=>setView(S.view));
}

function bind() {
  if (D.schema!==2) throw Error("回放记录版本不兼容");
  if (S.tick===null) S.tick=D.grip?0:shot().right;
  if (sectionHands) {
    $("sectionView").hidden=false;
    if (S.view==="section") {S.metric="hands";S.palm=false;}
  } else if (S.view==="section") S.view=D.grip?"hands":"follow";
  if (D.grip) {
    $("tipLabel").textContent="受力点";
    $("elev").previousElementSibling.textContent="右手中指尖仰角";
    $("dip").previousElementSibling.textContent="中指尖低于腕部";
    $("shapeSwitch").hidden=false;
    $("rate").value=".25";
    $("handHelp").textContent="两只手均为刚性手模。每 2 毫秒记录一次法向力，表中单位为牛顿，横条满格为 65 N。橙点表示左手受力，绿点表示右手受力。半透明球只改变显示。碰撞体叠层显示球体和胶囊体，灰色腕壳不计入托球。腕部仰角以固定中指尖为参考。";
    const rows=[4,1,0,2,3,5];
    if (D.tracks.some(t=>t.tipData)) {
      bindProbe();
      if (sectionHands) $("handHelp").textContent+="指尖剖面显示球面、浅紫色原始网格和蓝色虚线碰撞体。中央竖线经过指尖碰撞体到球心的最近点。比较两版时比例相同。胶囊的轴线在剖面内。正值为间隙，负值为重叠。超过测量窗口后画面自动切回整球。";
      $("handHelp").textContent+="白圈标出所选指端碰撞体轴线上离球心最近的点，球形指端则标出其中心。逐指读数只取指端，下方表格合计整根手指。手模和碰撞体都沿白圈到篮球球心的方向测距。双向测量被其他表面遮挡时曲线断开。最浅接触定位到指尖有受力时手模径向距离最大的一帧。箭头只表示投影方向，速度看读数。滑程从起点累计到当前时刻，按接触点切向相对速度积分。摩擦占用表示切向力占摩擦上限的比例。";
    }
    if (D.tracks.some(t=>t.gaps)) {
      $("handHelp").textContent+="承力计数只统计食指、中指、无名指中法向力超过 0.1 N 的手指。三指托球按钮定位到举球期间双手这六根手指中最小受力最大的时刻。间隙和重叠按完整手模三角面到篮球表面的最短距离计算，显示至出手动作结束。重叠是仿真几何量，不代表实测形变。";
    }
    if (D.tracks.every(t=>t.housing)) {
      rows.push(D.grip.regions.length);
      $("handHelp").textContent+="红点为腕壳碰撞，表内单列显示。并排模式下读数对应选中的版本。";
    }
    for (const i of rows) {
      for (const hand of ["左","右"]) {
        const cell=document.createElement("div");
        cell.dataset.channel=String(2*i+Number(hand==="右"));
        const label=D.grip.regions[i]??"腕壳";
        cell.setAttribute("aria-label",hand+"手"+label);
        cell.append(label,document.createElement("span"),document.createElement("i"));
        if (i===D.grip.regions.length) {
          for (const el of cell.children) el.style.color="#ff7882";
        }
        $("contactTable").append(cell);
      }
    }
  }
  $("seek").max=String(LAST);
  $("seek").oninput=e=>seek(Number(e.target.value));
  $("duration").textContent=seconds(LAST);
  $("netInfo").textContent=D.net
    ? "球网由仿真中的 "+D.netSize+" 个网结和 "+D.netEdges.length+" 段网绳重建。位置按每轴 0.05 毫米取整。"
    : "此记录的场地没有球网。";
  $("rate").onchange=()=>{if (S.playing) playing(true);};
  $("back").onclick=()=>seek(S.tick-1);
  $("next").onclick=()=>seek(S.tick+1);
  $("play").onclick=()=>playing(!S.playing);
  $("start").onclick=()=>seek(0);
  for (const name of ["Hands","Feet","Wrist","Hold","Spin"]) {
    $("show"+name).onclick=()=>{
      if (name!=="Hands" && S.view==="section") setView("hands");
      S.metric=name.toLowerCase();sync();
    };
  }
  $("forces").onclick=e=>{
    const c=$("forces").getBoundingClientRect();
    const {start,end}=S.wrist||S.spin||S.hold?motionTrace():{start:0,end:chartEnd()};
    seek(start+limit((e.clientX-c.left-5)/(c.width-10),0,1)*(end-start));
  };
  $("reset").onclick=()=>setView(S.view);
  $("glass").onchange=$("shapes").onchange=$("tips").onchange=$("trail").onchange=invalidate;
  $("choose").hidden=D.tracks.length<2;
  $("compare").onchange=e=>{
    S.compare=e.target.value===""?null:Number(e.target.value);
    sync();
  };
  $("stamp").onclick=()=>{
    playing(false);
    const params=new URLSearchParams();
    for (const key of ["take","compare","spot","tick","view","yaw","pitch","zoom","pan"]) {
      if (S[key]!==null) params.set(key,S[key]);
    }
    params.set("loads",S.metric);
    if (active().tipData) for (const id of ["tipSide","tipPart"]) params.set(id,S[id]);
    if (active().palms && S.palm) params.set("probe","palm");
    if (active().motion) params.set("tipVector",$("tipVector").checked?"1":"0");
    for (const key of ["tips","trail","shapes","glass"]) params.set(key,$(key).checked?"1":"0");
    params.set("rate",$("rate").value);
    location.replace("#"+params);
    $("stamp").textContent="已记入地址栏 ✓";
    setTimeout(()=>{$("stamp").textContent="定位到此帧 ↗";},2200);
  };
  for (const b of views) b.onclick=()=>{
    if (b.dataset.view==="section") {
      S.metric="hands";S.palm=false;
      if (S.tick>=active().gapSteps) seek(tipSeries(active()).last??shot().pushTick??0);
      sync();
    }
    if (b.dataset.view==="ball") { S.metric="spin"; sync(); }
    if (b.dataset.view==="profile") { S.metric="hold"; sync(); }
    setView(b.dataset.view);
  };
  D.tracks.forEach((track,i)=>{
    const btn=document.createElement("button");
    btn.textContent=track.label;
    btn.onclick=()=>{
      if (i===S.compare) S.compare=S.take;
      S.take=i;sync();
    };
    $("takes").append(btn);
    $("compare").add(new Option(track.label,String(i)));
    track.peaks=track.shots.map((item,j)=>{
      let hands=1, feet=1;
      const minimum=[0,0], lo=[Infinity,Infinity];
      for (let k=0;k<LAST;k++) {
        const offset=(D.frames*j+k)*CHANNELS;
        hands=Math.max(hands,track.frames[offset+43],track.frames[offset+44]);
        for (let side=0;side<2;side++) {
          const f=track.frames[offset+46+side];
          if (f<lo[side]) {lo[side]=f;minimum[side]=k;}
          feet=Math.max(feet,f);
        }
      }
      return {hands,feet,minimum};
    });
  });
  active().shots.forEach((item,i)=>{
    const scenario=item.condition?" · "+item.condition:"";
    $("spot").add(new Option(String(i+1).padStart(2,"0")+"  "+item.name+scenario,String(i)));
  });
  $("spot").onchange=e=>{S.spot=Number(e.target.value);sync();};
  const count=active().shots.length;
  $("priorSpot").onclick=()=>{S.spot=(S.spot+count-1)%count;sync();};
  $("nextSpot").onclick=()=>{S.spot=(S.spot+1)%count;sync();};
  document.addEventListener("keydown",e=>{
    if (e.altKey||e.ctrlKey||e.metaKey||$("info").open||e.target.matches("select,input")) return;
    const step=e.shiftKey?10:1;
    switch (e.code) {
      case "Space": playing(!S.playing); break;
      case "ArrowLeft": seek(S.tick-step); break;
      case "ArrowRight": seek(S.tick+step); break;
      case "Home": seek(0); break;
      case "End": seek(LAST); break;
      default:return;
    }
    e.preventDefault();
  });
  document.addEventListener("visibilitychange",()=>{if (document.hidden) playing(false);});
  $("credits").onclick=()=>{playing(false);$("info").showModal();};
  $("close").onclick=()=>$("info").close();
  $("notice").textContent=[
    "G1 XML SHA-256\n"+D.g1,
    ...D.tracks.map(t=>t.label+" · "+(t.file||"replays.npz")+" SHA-256\n"+t.sha256),
    ...Object.entries(D.assets).map(([k,v])=>k+"\n\n"+v)
  ].join("\n\n");
  orbit();
  sync();
  setView(S.view);
  const bounded=(raw,min,max,fallback)=>{
    const v=Number(raw);
    return raw!==null&&Number.isFinite(v)&&v>=min&&v<=max?v:fallback;
  };
  S.yaw=bounded(initial.get("yaw"),-1e5,1e5,0);
  S.pitch=bounded(initial.get("pitch"),-95,85,0);
  S.zoom=bounded(initial.get("zoom"),.33,7,1);
  const pan=(initial.get("pan")||"").split(",");
  if (pan.length===3) S.pan=pan.map(x=>bounded(x,-100,100,0));
  for (const key of ["tips","trail","shapes","glass"]) $(key).checked=initial.has(key)?initial.get(key)==="1":!!D.grip&&key==="tips";
  const rate=initial.get("rate");
  if (Array.from($("rate").options).some(o=>o.value===rate)) $("rate").value=rate;
  new ResizeObserver(invalidate).observe($("stage"));
}

async function boot() {
  if (typeof DecompressionStream!=="function")
    throw Error("请使用支持本地 gzip 解压的新版浏览器。");
  const gl=$("stage").getContext("webgl2",{alpha:false,antialias:true,powerPreference:"low-power"});
  const canCut=D.grip && D.tracks.every(track=>track.tipGaps);
  const [geometry]=await Promise.all([
    gl || canCut ? inflate(D.mesh) : null, ...D.tracks.map(readTrack)
  ]);
  D.mesh=null;
  if (canCut) sectionHands=sectionMeshes(D,geometry);
  if (gl) {
    drawSurface=renderer(gl,D,geometry);
    $("glassSwitch").hidden=false;
    $("stage").addEventListener("webglcontextlost",e=>{
      $("glassSwitch").hidden=true;
      e.preventDefault();playing(false);drawSurface=null;invalidate();
    });
    $("stage").addEventListener("webglcontextrestored",()=>{
      $("glassSwitch").hidden=false;
      drawSurface=renderer(gl,D,geometry);invalidate();
    });
  }
  bind();
  draw();
  $("loading").hidden=true;
  document.documentElement.dataset.ready=gl?"surface":"skeleton";
}

boot().catch(err=>{
  $("loading").textContent="未能打开三维回放。"+err.message;
  console.error(err);
});
