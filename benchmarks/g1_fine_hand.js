
// Positions are rigidly attached to a wrist. Draw the exact triangles once
// per orientation. Only the ball and tip markers move as time advances.
const root = $("inspection");
function unpack(encoded, ArrayType) {
  const s = atob(encoded), raw = new Uint8Array(s.length);
  for(let i=0; i<s.length; ++i) raw[i] = s.charCodeAt(i);
  return new ArrayType(raw.buffer);
}
const local = unpack(D.centers, Float64Array);
const models = D.meshes.map(({vertices,faces})=>{
  const xyz = unpack(vertices, Float32Array);
  const face = unpack(faces, Uint32Array);
  const soup = new Float32Array(face.length*3);
  for(let i=0; i<face.length; ++i){
    for(let k=0; k<3; ++k) soup[3*i+k] = xyz[3*face[i]+k];
  }
  return {xyz, face, soup};
});
const layer = document.createElement("canvas");
const origin = [.105,0,.008];
let yaw = 0, pitch = 0, viewMode = "both", layerKey, pendingDraw = 0;
const home = () => {yaw = -14*RAD; pitch = 21*RAD};
home();
function setup(canvas) {
  const w=canvas.clientWidth, h=canvas.clientHeight;
  if(!w || !h) return null;
  const d=Math.min(devicePixelRatio||1, 2, 1250/w);
  const W=Math.round(w*d), H=Math.round(h*d);
  if(canvas.width!==W || canvas.height!==H){canvas.width=W; canvas.height=H}
  const c=canvas.getContext("2d");
  c.setTransform(d,0,0,d,0,0);
  c.fillStyle="#081722";
  c.fillRect(0,0,w,h);
  c.lineJoin=c.lineCap="round";
  return {w,h,c,d};
}
function camera(w,h,side) {
  const sign = side ? -1 : 1;
  // Mirror the display, keeping the index finger above the little finger.
  const x = [Math.cos(yaw),sign*Math.sin(yaw),0];
  const y = [-Math.sin(yaw)*Math.sin(pitch),sign*Math.cos(yaw)*Math.sin(pitch),-Math.cos(pitch)];
  const z = mul3(cross3(x,y),sign);
  const scale = Math.min((w-32)/.211, (h-60)/.167);
  const project = v => {
    const t = sub3(v,origin);
    return [w*.5+dot3(x,t)*scale,h*.5+dot3(y,t)*scale];
  };
  return {x,y,z,scale,project};
}
// Orthographic, depth-tested software rendering keeps the file usable
// without WebGL. A triangle's colour depends on its normal, never on force.
function solidHand(side, cam, width, height, d) {
  const key = [side,width,height,yaw,pitch,d].join(",");
  if(key===layerKey) return;
  const w = layer.width = Math.round(width*d);
  const h = layer.height = Math.round(height*d);
  const ctx = layer.getContext("2d");
  const image = ctx.createImageData(w,h);
  const depth = new Float32Array(w*h).fill(-Infinity);
  const pixels = image.data;
  const {xyz,face} = models[side];
  const p = new Float32Array(xyz.length);
  const {x,y,z} = cam, m = d*cam.scale;
  for(let i=0; i<xyz.length; i+=3) {
    const u=xyz[i]-origin[0],v=xyz[i+1]-origin[1],s=xyz[i+2]-origin[2];
    p[i]   = w*.5+m*(x[0]*u+x[1]*v+x[2]*s);
    p[i+1] = h*.5+m*(y[0]*u+y[1]*v+y[2]*s);
    p[i+2] = m*(z[0]*u+z[1]*v+z[2]*s);
  }
  for(let k=0; k<face.length; k+=3) {
    const a=3*face[k], b=3*face[k+1], c=3*face[k+2];
    const X=p[a], Y=p[a+1], Z=p[a+2];
    const bx=p[b]-X, by=p[b+1]-Y, bz=p[b+2]-Z;
    const cx=p[c]-X, cy=p[c+1]-Y, cz=p[c+2]-Z;
    const area=bx*cy-by*cx;
    if(Math.abs(area)<1e-7)continue;
    const x0=Math.max(0,Math.ceil(Math.min(X,p[b],p[c])));
    const x1=Math.min(w-1,Math.floor(Math.max(X,p[b],p[c])));
    const y0=Math.max(0,Math.ceil(Math.min(Y,p[b+1],p[c+1])));
    const y1=Math.min(h-1,Math.floor(Math.max(Y,p[b+1],p[c+1])));
    const nx=by*cz-bz*cy, ny=bz*cx-bx*cz;
    const light=Math.sign(area)*(.35*nx-.55*ny+.75*area)/Math.hypot(nx,ny,area);
    const value=49+Math.max(0,light)*126+Math.max(0,light)**12*43;
    for(let j=y0;j<=y1;j++){
      for(let i=x0;i<=x1;i++){
        const u=((i-X)*cy-(j-Y)*cx)/area;
        const v=((j-Y)*bx-(i-X)*by)/area;
        if(u<0||v<0||u+v>1)continue;
        const h0=Z+u*bz+v*cz, index=j*w+i;
        if(h0<=depth[index])continue;
        depth[index]=h0;
        const o=4*index;
        pixels[o]=value*.91; pixels[o+1]=value;
        pixels[o+2]=value*1.09; pixels[o+3]=255;
      }
    }
  }
  ctx.putImageData(image,0,0);
  layerKey=key;
}
function shapePath(c,p,q,r) {
  const angle=Math.atan2(q[1]-p[1],q[0]-p[0]), a=angle+Math.PI*.5;
  c.beginPath();
  c.arc(...p,r,a,a+Math.PI);
  c.arc(...q,r,a+Math.PI,a+2*Math.PI);
  c.closePath();
}
function caption(c,label,x,y,color,align="left",room=9999){
  c.textAlign=align;c.textBaseline="middle";c.fillStyle=color;
  c.font="13px system-ui, sans-serif";c.fillText(label,x,y,room);
}
function ruler(c,k,w,h){
  const mm=[.05,.1,.2,.5,1,2,5,10,20,50].filter(v=>k*v<w*.19).pop() || .05;
  const u=14, y=h-17;
  c.strokeStyle="#adc6d2";c.lineWidth=1.4;c.beginPath();
  for(const x of [u,u+k*mm]){c.moveTo(x,y-3);c.lineTo(x,y+3)}
  c.moveTo(u,y);c.lineTo(u+k*mm,y);c.stroke();
  caption(c,mm+" mm",u+k*mm+9,y,"#adc6d2");
}
function handPanel(state) {
  const setupView=setup($("localHand"));
  if(!setupView)return;
  const {c,w,h,d}=setupView;
  const {side,ball,tip,load,point}=state;
  const cam=camera(w,h,side), {scale,project}=cam;
  if(viewMode!=="pad"){
    solidHand(side,cam,w,h,d);
    c.drawImage(layer,0,0,w,h);
  }
  c.save();c.beginPath();c.rect(0,32,w,h-64);c.clip();
  if($("showBall").checked) {
    const xy=project(ball);
    c.beginPath();c.arc(...xy,scale*D.ballRadius,0,2*Math.PI);
    c.fillStyle="#ffad5e19";c.fill();
    c.strokeStyle="#ffb56d";c.lineWidth=1.7;c.stroke();
  }
  if(viewMode!=="shell"){
    const count=D.grip.shapes.length/2;
    for(let k=0;k<count;++k){
      const [u,v,r]=D.grip.shapes[side*count+k];
      const guard=k>=D.grip.count;
      const rgb=k===tip?"#ffe29b":guard?"#af93fc":"#61ebcf";
      const xy=project(u), q=project(v);
      shapePath(c,xy,q,r*scale);
      c.strokeStyle=rgb;c.lineWidth=k===tip?2.2:1.1;
      c.fillStyle=rgb+(viewMode==="pad"?"5c":"28");
      c.fill();c.stroke();
    }
  }
  const p=project(point);
  c.beginPath();c.arc(...p,7.5,0,2*Math.PI);
  c.strokeStyle="#05121d";c.lineWidth=4;c.stroke();
  c.strokeStyle=state.measured?"#fff4ca":"#bed6e7";c.lineWidth=2;c.stroke();
  if(state.measured){
    c.fillStyle="#ffb56d";c.beginPath();c.arc(...p,3,0,2*Math.PI);c.fill();
  }
  c.restore();
  caption(c,$("handPart").selectedOptions[0].text+" · "+(state.measured?"受力":"未受力"),14,17,"#f1f8fb","left",w*.54);
  caption(c,load, w-14,17,"#ffcd92","right",w*.4);
  ruler(c,scale*.001,w,h);
  caption(c,"拖动旋转",w-14,h-17,"#adc6d2","right");
}

function sectionPanel(state) {
  const {side,ball,tip,visible,collider,measured}=state;
  const [a,b,r]=D.grip.shapes[side*(D.grip.shapes.length/2)+tip];
  const cut=radialCut(models[side].soup,a,b,r,ball,D.ballRadius,[1,0,0]);
  const {ends,lines,gap,ballRadius}=cut;
  const frame=setup($("localCut"));
  if(!frame)return;
  const {c,w,h}=frame;
  const hot="#ffb56d", mint="#70edc5", white="#ebf4ff", dim="#a9c2cc";
  const zoom=+$("cutZoom").value;
  const span=Math.max(zoom, 1.25*Math.abs(gap)+zoom*.33);
  const k=(h-82)/span, cx=w/2, cy=h/2+.5*gap*k;
  const xy=([x,y])=>[cx+x*k,cy-y*k];
  c.save();c.beginPath();c.rect(0,34,w,h-68);c.clip();
  const grid=[.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1000].find(mm=>mm*k>19)||1000;
  c.lineWidth=1;c.strokeStyle="#203744";c.beginPath();
  for(let x=cx%(grid*k);x<w;x+=grid*k){c.moveTo(x,0);c.lineTo(x,h)}
  for(let y=cy%(grid*k);y<h;y+=grid*k){c.moveTo(0,y);c.lineTo(w,y)}
  c.stroke();
  c.beginPath();c.arc(cx,cy-(ballRadius+gap)*k,ballRadius*k,0,Math.PI*2);
  c.fillStyle="#e88b4752";c.fill();c.strokeStyle=hot;c.lineWidth=2;c.stroke();
  shapePath(c,xy(ends[0]),xy(ends[1]),cut.r*k);
  c.fillStyle="#70edc526";c.fill();c.lineWidth=1.8;
  c.setLineDash([7,3]);c.strokeStyle=mint;c.stroke();c.setLineDash([]);
  c.strokeStyle=white;c.lineWidth=1.7;c.beginPath();
  for(const [p,q] of lines){
    c.moveTo(...xy(p));c.lineTo(...xy(q));
  }
  c.stroke();
  c.strokeStyle="#d5e5ed77";c.setLineDash([3,4]);
  c.beginPath();c.moveTo(cx,0);c.lineTo(cx,h);c.stroke();c.setLineDash([]);
  if(measured){
    const y0=cy-gap*k, y1=y0+visible*k;
    c.beginPath();c.moveTo(cx,y0);c.lineTo(cx,y1);
    for(const y of [y0,y1]){c.moveTo(cx-7,y);c.lineTo(cx+7,y)}
    c.lineWidth=2;c.strokeStyle="#ffd698";c.stroke();
  }
  c.restore();
  caption(c,"球面",14,17,hot);
  caption(c,"手模",59,17,white);
  caption(c,"碰撞体",104,17,mint);
  caption(c,(tIndex*.5).toFixed(1)+" ms",w-14,17,dim,"right",w*.37);
  ruler(c,k,w,h);
  caption(c,span>zoom+.0001?"自动缩放":"法线剖面",w-14,h-17,dim,"right");
  const signed=mm=>mm==null?"未测":(mm>0?"+":"")+mm.toFixed(4)+" mm";
  $("normalMesh").textContent=signed(visible);
  $("normalPad").textContent=signed(collider);
  $("localCut").dataset.gap=gap;
  $("localCut").dataset.surface=cut.meshGap??"";
  $("localCut").dataset.index=tIndex;
}
function channel(){
  const digit=finger%5, side=finger>=5?1:0;
  return digit<3?3*side+digit:17+2*side+digit-3;
}
function snapshot(){
  const side=finger>=5?1:0;
  const first=3*((spot*samples.length+tIndex)*2+side);
  const ball=Array.from(local.subarray(first,first+3));
  const tip=D.digits[finger%5], row=samples[tIndex];
  const [a,b,r]=D.grip.shapes[side*D.grip.shapes.length/2+tip];
  const axis=sub3(b,a), len2=dot3(axis,axis);
  const q=add3(a,mul3(axis,len2?limit(dot3(sub3(ball,a),axis)/len2,0,1):0));
  const point=add3(q,mul3(norm3(sub3(ball,q)),r));
  const offset=21+2*finger, visible=row[offset], collider=row[offset+1];
  const force=row[channel()], measured=visible!==null;
  const load=(measured&&force<.001?"<0.001":force.toFixed(3))+" N";
  return {ball,tip,point,load,side,measured,visible,collider};
}
function paint() {
  pendingDraw=0;
  if (!root.open)return;
  const s=snapshot();
  handPanel(s);
  sectionPanel(s);
}
function refresh(){
  if(!pendingDraw && root.open)pendingDraw=requestAnimationFrame(paint);
}
root.hidden=false;
const hand=$("localHand"), part=$("handPart");
part.replaceChildren(...Array.from($("digit").options,opt=>new Option(opt.text,opt.value)));
part.onchange=()=>{
  video.pause();finger=+part.value;
  $("digit").value=part.value;setTime(tIndex);
};
let drag=null;
hand.onpointerdown=e=>{
  hand.setPointerCapture(e.pointerId);
  drag=[e.clientX,e.clientY,yaw,pitch];
};
hand.onpointermove=e=>{
  if(!drag)return;
  yaw=drag[2]+(e.clientX-drag[0])*.013;
  pitch=limit(drag[3]-(e.clientY-drag[1])*.013,-1.56,1.56);
  refresh();
};
hand.onlostpointercapture=()=>{drag=null};
hand.onkeydown=e=>{
  if(!e.key.startsWith("Arrow"))return;
  e.preventDefault();e.stopPropagation();
  yaw+=({ArrowRight:.14,ArrowLeft:-.14}[e.key]||0);
  pitch=limit(pitch+({ArrowUp:.14,ArrowDown:-.14}[e.key]||0),-1.56,1.56);
  refresh();
};
$("resetPose").onclick=()=>{home();refresh()};
$("showBall").onchange=$("cutZoom").onchange=refresh;
root.ontoggle=refresh;
const layers=root.querySelectorAll("[data-layer]");
layers.forEach(button=>button.onclick=()=>{
  viewMode=button.dataset.layer;
  layers.forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
  refresh();
});
const jump=locate=>{
  video.pause();
  const offset=21+2*finger, col=channel();
  let best=-1;
  for(let k=0;k<samples.length;k++){
    const v=samples[k];
    if(v[offset]===null)continue;
    if(best===-1||locate==="last"||v[col]>samples[best][col])best=k;
  }
  if(best!==-1)setTime(best);
};
$("peakTip").onclick=()=>jump("peak");
$("lastTip").onclick=()=>jump("last");
$("sourceText").textContent=Object.entries(D.notices).map(([k,v])=>k+"\n\n"+v).join("\n\n");
const observer=new ResizeObserver(refresh);
observer.observe(hand);
observer.observe($("localCut"));
let key=null;
return ()=>{
  const next=spot*10+finger;
  if(key!==next){
    key=next;
    part.value=finger;
    const enabled=samples.some(v=>v[21+2*finger]!==null);
    $("peakTip").disabled=$("lastTip").disabled=!enabled;
    $("tipNote").textContent=enabled?"":"本球该指尖未受力";
  }
  refresh();
};
