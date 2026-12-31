const $ = id => document.getElementById(id);
const D=JSON.parse($("record").textContent);
$("record").remove();
const COLORS=["#ffb96c","#65e4c5"], order=[1,0,2], baseRadius=D.ballRadius;
const S={tipSide:1,tipPart:1,tick:0,update:1,playing:false,pair:false,key:"remaining"};
const current=()=>D.cases[S.key], active=()=>D.tracks[D.onset?S.tipSide:S.update];
const tipSeries=track=>track.tips[S.tipPart];
const millis=k=>+(1000*D.dt*(k+current().start)/current().factor).toFixed(4);
const finger=()=> (S.tipSide?"右":"左")+D.grip.regions[S.tipPart];
const selected=()=>D.onset?
  [{...active(),step:Math.max(0,S.tick-1),label:S.tick?"上一步":"初始"},active()]:
  [D.tracks[0],active()];
const signed=v=>v===null?"遮挡":(v>0?"+":"")+v.toFixed(3)+" mm";
const forceText=f=>f>0&&f<.0005?"<0.001 N":f.toFixed(3)+" N";
let renderScene, pending=0, pointer, rotation, stepFrame=0;

async function unpack(text) {
  const bytes=typeof Uint8Array.fromBase64==="function" ? Uint8Array.fromBase64(text)
    : Uint8Array.from(atob(text),c=>c.charCodeAt(0));
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

function dot(ctx,p,r,color,fill) {
  if (!p) return;
  ctx.beginPath();
  ctx.arc(p[0],p[1],r,0,2*Math.PI);
  ctx.lineWidth=1.7;
  if (fill) {ctx.fillStyle=fill;ctx.fill();}
  ctx.strokeStyle=color;
  ctx.stroke();
}

function size(canvas,scale) {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const width=Math.round(w*scale),height=Math.round(h*scale);
  if(canvas.width!==width||canvas.height!==height){
    canvas.width=width;canvas.height=height;
  }
  return [w,h];
}

function pen(id,ratio) {
  const n=$(id),[w,h]=size(n,ratio);
  const ctx=n.getContext("2d");
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  return [ctx,w,h];
}

function posed(track,k) {
  const q=track.q.subarray(k*43,(k+1)*43);
  const pose=fk(D,q,D.grip.shapes);
  // Only the ball vertices use this scale. The wrist frames are rigid.
  const m=pose.transforms[31], ratio=D.ballRadius/baseRadius;
  for(const j of [0,1,2,4,5,6,8,9,10])m[j]*=ratio;
  return pose;
}

function capsule(pose,part) {
  const idx=part+S.tipSide*D.grip.shapes.length/2;
  const [a,b,r]=D.grip.shapes[idx];
  const m=pose.transforms[D.pads[S.tipSide][0]];
  const p=point(m,a), q=point(m,b),v=sub3(q,p),length=dot3(v,v);
  const nearest=add3(p,mul3(v,length?limit(dot3(sub3(pose.ball,p),v)/length,0,1):0));
  return {p,q,r,nearest};
}

function resetCamera(pair=false) {
  S.pair=pair;
  const pose=posed(active(),current().focus);
  const dir=norm3(sub3(capsule(pose,S.tipPart).nearest,pose.ball));
  if(pair)$("glass").checked=true;
  rotation=pair ? {yaw:.14,pitch:.85,zoom:1.08} :
    {yaw:Math.atan2(dir[1],dir[0]),pitch:limit(Math.asin(dir[2])+.19,-1.1,1.1),zoom:1};
  invalidate();
}

function tangentView(){
  // Match the tangent view of the movie at the first contact. Use a
  // common world-space target so the two free-fall poses stay aligned.
  S.pair=false;
  const pose=posed(active(),D.onset?0:S.tick);
  const {nearest,r}=capsule(pose,S.tipPart);
  const normal=norm3(sub3(pose.ball,nearest));
  const horizon=norm3(cross3(normal,Math.abs(normal[2])>.999?[1,0,0]:[0,0,1]));
  const tilt=(S.tipSide?-45:191.25)*RAD;
  const axis=add3(mul3(horizon,-Math.cos(tilt)),mul3(cross3(horizon,normal),-Math.sin(tilt)));
  rotation={yaw:Math.atan2(axis[1],axis[0]),pitch:limit(Math.asin(axis[2]),-1.52,1.52),zoom:1.61,
    tangent:true,target:D.onset?add3(nearest,mul3(normal,r)):null};
  $("glass").checked=false;
  invalidate();
}

function camera(poses,w,h) {
  const {yaw,pitch,zoom}=rotation;
  const c=Math.cos(pitch);
  const centers=poses.map(p=>S.pair?p.ball:capsule(p,S.tipPart).nearest);
  const at=rotation.target??mul3(add3(...centers),.5);
  const distance=(S.pair ? .69 : .267)*Math.max(1.0,1.28*h/w)/zoom;
  const eye=add3(at,mul3([Math.cos(yaw)*c,Math.sin(yaw)*c,Math.sin(pitch)],distance));
  const matrix=matmul(perspective(35,w/h,.012),lookAt(eye,at));
  return {eye,matrix};
}

// Draw the perspective silhouette of both spherical ends. This overlay is
// a locator, while the physical gap below uses the native collision normal.
function outline(ctx,pose,lens,w,h,color) {
  const {p,q,r,nearest}=capsule(pose,S.tipPart);
  const proj=x=>project(lens.matrix,x,w,h);
  const center=proj(nearest);
  if(!center)return;
  // Never paint a locator onto the opaque front face of the ball.
  const ray=sub3(nearest,lens.eye);
  const t=limit(dot3(sub3(pose.ball,lens.eye),ray)/dot3(ray,ray),0,1);
  const dist=Math.hypot(...sub3(add3(lens.eye,mul3(ray,t)),pose.ball));
  if(!$("glass").checked&&dist<D.ballRadius-r){
    ctx.fillStyle="#061524df";ctx.fillRect(10,h-35,194,25);
    ctx.font="13px system-ui";ctx.fillStyle="#f4daab";
    ctx.fillText("球挡住指尖，可切换半透明球",19,h-17);
    return;
  }
  if($("shape").checked) {
    const axis=sub3(q,p);
    const ring=base=>{
      const delta=sub3(lens.eye,base), d=Math.hypot(...delta);
      const n=norm3(delta),u=norm3(cross3(n,Math.abs(n[2])<.9?[0,0,1]:[1,0,0])),v=cross3(n,u);
      const offset=mul3(n,r*r/d), radius=r*Math.sqrt(Math.max(0,1-(r/d)**2));
      const out=[];
      for(let j=0;j<=64;j++){
        const a=j*Math.PI/32;
        const tangent=add3(mul3(u,radius*Math.cos(a)),mul3(v,radius*Math.sin(a)));
        const pt=proj(add3(add3(base,offset),tangent));
        if(pt)out.push(pt);
      }
      return out;
    };
    const points=ring(p);
    if(dot3(axis,axis)>0)points.push(...ring(q));
    // The convex hull of both projected end caps is the capsule outline.
    const half=list=>{
      const edge=[];
      for(const c of list){
        while(edge.length>=2){
          const a=edge.at(-2),b=edge.at(-1);
          if((b[0]-a[0])*(c[1]-a[1])>(c[0]-a[0])*(b[1]-a[1]))break;
          edge.pop();
        }
        edge.push(c);
      }
      edge.pop();
      return edge;
    };
    points.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
    const hull=[...half(points),...half(points.reverse())];
    ctx.beginPath();
    for(const pt of hull)ctx.lineTo(pt[0],pt[1]);
    ctx.closePath();ctx.lineWidth=1.6;ctx.strokeStyle="#8dd9ff";ctx.stroke();
    ctx.fillStyle="#78c5ff35";ctx.fill();
  }
  const scale=h/(2*center[2]*Math.tan(17.5*RAD));
  const radius=limit(r*scale+6,9,Math.max(11,h*.14));
  dot(ctx,center,radius,"#04101d");
  ctx.setLineDash([4,3]);dot(ctx,center,radius,color);ctx.setLineDash([]);
}

function panes(canvas,ratio,callback) {
  const [ctx,width,height]=pen(canvas,ratio);
  const stack=matchMedia("(max-width:590px)").matches;
  const w=stack?width:width/2,h=stack?height/2:height;
  for(let i=0;i<2;i++){
    const x=stack?0:i*w,y=stack?i*h:0;
    ctx.save();
    ctx.translate(x,y);ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
    callback(ctx,w,h,i,x,y);
    ctx.restore();
  }
}

function drawFrames(poses,tracks,ratio) {
  const cuts=tracks.map((t,i)=>fingerSection(t,poses[i]));
  const span=Math.max(...cuts.map(c=>Math.abs(c.gap)+Math.max(5.4,2.7*c.r)));
  panes("section",ratio,(ctx,w,h,i)=>drawSection(ctx,w,h,tracks[i],cuts[i],span));
  if(!renderScene)return;
  const stage=$("stage"), fast=!!(S.playing||pointer);
  size(stage,ratio);
  panes("overlay",ratio,(ctx,w,h,i,x,y)=>{
    const lens=camera(poses,w,h);
    const x0=Math.round(x*ratio),x1=Math.round((x+w)*ratio);
    const y0=Math.round(y*ratio),y1=Math.round((y+h)*ratio);
    renderScene(poses[i],lens.matrix,lens.eye,fast,[x0,stage.height-y1,x1-x0,y1-y0],!i,$("glass").checked);
    outline(ctx,poses[i],lens,w,h,COLORS[i]);
    const info=tracks[i].label+"   "+finger()+"   "+forceText(cuts[i].force);
    ctx.font="600 14px system-ui";
    ctx.fillStyle="#071421de";ctx.fillRect(10,10,Math.min(w-20,ctx.measureText(info).width+22),30);
    ctx.fillStyle=COLORS[i];ctx.textBaseline="middle";ctx.fillText(info,20,25,w-40);
    if(!i){ctx.strokeStyle="#314658";ctx.lineWidth=2;ctx.strokeRect(0,0,w,h);}
  });
}

function drawGraph(tracks,ratio) {
  const [ctx,w,h]=pen("graph",ratio);
  const last=current().frames-1;
  const metric=$("metric").value;
  const curves=tracks.map(t=>tipSeries(t)[metric]);
  const points=curves.flat().filter(v=>v!==null);
  const low=Math.floor(Math.min(0,...points)),high=Math.ceil(Math.max(0,...points));
  const peak=high>low?high:low+1, unit=metric==="force"?" N":" mm";
  const X=i=>48+i*(w-60)/last, Y=f=>h-22-(f-low)*(h-33)/(peak-low);
  ctx.font="12px monospace";
  ctx.fillStyle="#b1c6d7";ctx.textAlign="right";
  for(const level of [low,peak]){
    ctx.fillText(level+unit,42,Y(level)+4);
    ctx.fillRect(X(0),Y(level),X(last)-X(0),.4);
  }
  if(low<0&&peak>0)ctx.fillRect(X(0),Y(0),X(last)-X(0),1);
  ctx.fillText(millis(last)+" ms",w-8,h-3);
  ctx.textAlign="left";ctx.fillText(millis(0)+" ms",X(0),h-3);
  ctx.setLineDash([3,3]);ctx.lineWidth=1;ctx.strokeStyle="#bfcddd";
  ctx.beginPath();ctx.moveTo(X(S.tick),6);ctx.lineTo(X(S.tick),h-18);ctx.stroke();
  ctx.setLineDash([]);
  curves.forEach((values,i)=>{
    ctx.beginPath();
    let drawing=false;
    values.forEach((v,j)=>{
      if(v===null){drawing=false;return;}
      if(drawing)ctx.lineTo(X(j),Y(v));else ctx.moveTo(X(j),Y(v));
      drawing=true;
    });
    if(!D.onset||i){ctx.lineWidth=2;ctx.strokeStyle=COLORS[i];ctx.stroke();}
  });
  curves.forEach((values,i)=>{
    const tick=tracks[i].step??S.tick;
    if(values[tick]!==null)dot(ctx,[X(tick),Y(values[tick])],3,"#0e2032",COLORS[i]);
  });
}

function readings(tracks) {
  const table=$("table");
  table.replaceChildren();
  for(const [i,t] of tracks.entries()){
    const tick=t.step??S.tick;
    const row=table.insertRow();
    const head=row.insertCell();
    const status=t.solo[tick]?"单指承力":t.hand[tick]>D.threshold?"多处分担":"低载";
    const label=D.onset?millis(tick)+" ms":t.label;
    head.innerHTML="<span>"+label+"</span>"+forceText(t.hand[tick])+"<small>"+status+"</small>";
    head.className=i?"new":"old";
    for(const part of order){
      const tip=t.tips[part],td=row.insertCell(),speed=tip.speed[tick];
      td.dataset.tip=String(part===S.tipPart);
      td.dataset.on=String(speed!==null);
      td.innerHTML="<span>"+forceText(tip.force[tick])+"</span><small>"+signed(tip.mesh[tick])+"</small><small>"+
        (speed===null?"—":speed.toFixed(1)+" mm/s")+"</small>";
    }
  }
  document.querySelectorAll("#readings th").forEach((e,i)=>e.dataset.tip=String(order[i-1]===S.tipPart));
}

function redraw() {
  pending=0;
  const tracks=selected(),poses=tracks.map(t=>posed(t,t.step??S.tick));
  const ratio=Math.min(S.playing||pointer?1.25:2,devicePixelRatio||1);
  $("time").value=millis(S.tick)+" ms";
  $("seek").value=S.tick;
  $("prev").disabled=S.tick===0;
  $("next").disabled=S.tick===current().frames-1;
  $("chartName").textContent=finger();
  $("reset").setAttribute("aria-pressed",String(!S.pair&&!rotation.tangent));
  $("tangent").setAttribute("aria-pressed",String(!!rotation.tangent));
  $("pair").setAttribute("aria-pressed",String(S.pair));
  $("legend").textContent=active().label;
  if(D.onset){
    $("handLeft").setAttribute("aria-pressed",String(S.tipSide===0));
    $("handRight").setAttribute("aria-pressed",String(S.tipSide===1));
    $("baseline").textContent=S.tick?"上一步":"初始";
  }
  for(const b of $("parts").children)b.setAttribute("aria-pressed",String(+b.dataset.part===S.tipPart));
  drawFrames(poses,tracks,ratio);
  readings(tracks);drawGraph(tracks,ratio);
}
function invalidate(){if(!pending)pending=requestAnimationFrame(redraw);}

function stamp() {
  const params=new URLSearchParams({sample:S.key,step:S.tick});
  params.set(D.onset?"side":"update",D.onset?S.tipSide:S.update);
  params.set("tip",S.tipPart);
  history.replaceState(null,"","#"+params);
}
function playing(enable) {
  S.playing=enable;
  $("play").textContent=enable?"暂停":"慢放";
  cancelAnimationFrame(stepFrame);
  if(enable) {
    if(S.tick===current().frames-1)S.tick=0;
    // Show every native step, including on slow software WebGL drivers.
    let time=performance.now();
    function advance(now){
      if(now-time>=55&&!pending){
        time=now;S.tick++;invalidate();
        if(S.tick>=current().frames-1){playing(false);stamp();return;}
      }
      stepFrame=requestAnimationFrame(advance);
    }
    stepFrame=requestAnimationFrame(advance);
  }
  invalidate();
}
function seek(k) {
  playing(false);
  S.tick=limit(Math.round(k),0,current().frames-1);
  stamp();invalidate();
}
function choose(key,params=new URLSearchParams()) {
  S.key=key;
  const c=current();
  D.tracks=c.tracks;
  D.ballRadius=c.radius;
  const get=(id,min,max,base)=>{
    const val=Number(params.get(id));
    return params.has(id)&&Number.isInteger(val)&&val>=min&&val<=max?val:base;
  };
  S.tipSide=D.onset?get("side",0,1,c.side):c.side;
  S.tipPart=get("tip",0,2,c.digit);
  if(!D.onset)S.update=get("update",1,c.updates,c.updates);
  S.tick=get("step",0,c.frames-1,c.focus);
  for(const id of Object.keys(D.cases))$(id).setAttribute("aria-pressed",String(id===key));
  $("caseName").textContent=c.label+" · 延迟 "+(c.delay*D.dt*1000)+" ms";
  $("step").textContent="每步 "+(1000*D.dt/c.factor)+" ms";
  $("details").textContent="球半径 "+(1000*c.radius).toFixed(2)+" mm";
  if(D.onset){
    for(const t of D.tracks)t.label="当前步";
  }else{
    $("update").replaceChildren(...D.tracks.slice(1).map((t,i)=>new Option(t.label,i+1)));
    $("update").value=String(S.update);
  }
  $("seek").max=c.frames-1;
  $("metric").value=selected().some(t=>tipSeries(t).force.some(f=>f>D.threshold))?"force":"mesh";
  playing(false);resetCamera();stamp();
}

function bind() {
  if(D.onset){
    document.title=document.querySelector("h1").textContent="G1 投篮 · 接球前后";
    $("phase").textContent="首次承力";
    $("compare").hidden=true;
    $("sides").hidden=$("both").hidden=false;
    $("focus").textContent="首次受力";
    $("scene").setAttribute("aria-label","前一物理步与当前物理步的手部三维视图，拖动旋转，滚轮缩放");
    $("method").textContent="橙色标记上一步，绿色标记当前步。复位时两边都显示初始姿态。可切换左右手，查看同一根手指前后的变化。";
    $("both").onclick=()=>seek(current().pair);
    ["handLeft","handRight"].forEach((id,i)=>$(id).onclick=()=>{
      S.tipSide=i;stamp();if(rotation.tangent)tangentView();else resetCamera(S.pair);
    });
  }
  for(const [j,key] of Object.keys(D.cases).entries()){
    const b=document.createElement("button");
    b.id=key;
    b.textContent=D.onset?"第 "+(j+1)+" 球":({sharing:"左手换指",right_share:"右手换指",remaining:"右手单指"})[key];
    b.onclick=()=>choose(key);
    $("samples").appendChild(b);
  }
  for(const part of order){
    const button=document.createElement("button");
    button.textContent=D.grip.regions[part];
    button.dataset.part=part;
    button.onclick=()=>{S.tipPart=part;stamp();if(rotation.tangent)tangentView();else invalidate();};
    $("parts").appendChild(button);
  }
  $("update").onchange=()=>{S.update=+$("update").value;stamp();invalidate();};
  $("focus").onclick=()=>{
    S.tipSide=current().side;S.tipPart=current().digit;seek(current().focus);
    if(rotation.tangent)tangentView();else resetCamera();
  };
  $("seek").oninput=e=>seek(+e.target.value);
  $("prev").onclick=()=>seek(S.tick-1);
  $("next").onclick=()=>seek(S.tick+1);
  $("play").onclick=()=>{playing(!S.playing);stamp();};
  $("reset").onclick=()=>resetCamera();
  $("tangent").onclick=tangentView;
  $("pair").onclick=()=>resetCamera(true);
  $("metric").onchange=$("shape").onchange=$("glass").onchange=invalidate;
  $("graph").onclick=e=>{
    const b=$("graph").getBoundingClientRect();
    seek((current().frames-1)*(e.clientX-b.left-48)/(b.width-60));
  };
  window.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;
    if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
      e.preventDefault();seek(S.tick+(e.key==="ArrowRight"?1:-1));
    }else if(e.code==="Space"&&e.target.tagName!=="BUTTON"){
      e.preventDefault();if(!e.repeat)$("play").click();
    }
  });
  const stage=$("scene");
  stage.addEventListener("pointerdown",e=>{
    if(!e.isPrimary)return;
    stage.setPointerCapture(e.pointerId);
    pointer={id:e.pointerId,x:e.clientX,y:e.clientY,...rotation};
  });
  stage.addEventListener("pointermove",e=>{
    if(e.pointerId!==pointer?.id)return;
    rotation.yaw=pointer.yaw-(e.clientX-pointer.x)*.009;
    rotation.pitch=limit(pointer.pitch+(e.clientY-pointer.y)*.009,-1.52,1.52);
    invalidate();
  });
  stage.addEventListener("lostpointercapture",()=>{pointer=null;invalidate();});
  stage.addEventListener("wheel",e=>{
    e.preventDefault();
    rotation.zoom=limit(rotation.zoom*Math.exp(-e.deltaY*.0013),.5,S.pair?2:1.8);
    invalidate();
  },{passive:false});
  window.addEventListener("resize",invalidate);
}

async function boot() {
  const stage=$("stage");
  const gl=stage.getContext("webgl2",{alpha:false,antialias:true,powerPreference:"low-power"});
  const [geometry]=await Promise.all([
    unpack(D.mesh),...Object.values(D.cases).flatMap(c=>c.tracks.map(async t=>{
      t.q=new Float64Array(await unpack(t.poses));delete t.poses;
      if(t.q.length!==43*c.frames)throw Error("关节帧数不一致");
    }))
  ]);
  D.mesh=null;sectionHands=sectionMeshes(D,geometry);
  const status=$("status");
  function support(ok){
    $("scene").hidden=$("viewTools").hidden=!ok;
    status.hidden=ok;
    if(!ok)status.textContent="当前浏览器未启用三维显示。仍可查看原始手模剖面和仿真读数。";
    document.documentElement.dataset.ready=ok?"surface":"section";
  }
  if(gl) {
    const scene={...D,ballRadius:baseRadius};
    renderScene=renderer(gl,scene,geometry);
    stage.addEventListener("webglcontextlost",e=>{
      e.preventDefault();renderScene=null;playing(false);support(false);
    });
    stage.addEventListener("webglcontextrestored",()=>{
      renderScene=renderer(gl,scene,geometry);support(true);invalidate();
    });
  }
  $("notices").textContent=Object.entries(D.assets).map(([k,v])=>k+"\n"+v).join("\n\n");
  const initial=new URLSearchParams(location.hash.slice(1));
  $("player").hidden=false;
  support(!!gl);bind();
  const key=initial.get("sample"),fallback=D.cases.remaining?"remaining":Object.keys(D.cases)[0];
  choose(Object.hasOwn(D.cases,key)?key:fallback,initial);
}

boot().catch(e=>{
  $("status").hidden=false;
  $("status").textContent="无法载入训练记录。"+e.message;
  console.error(e);
});
