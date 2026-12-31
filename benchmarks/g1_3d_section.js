// Reuse the full-resolution wrist triangles in the local recording.
// The compact vertex format stores wrist coordinates, not world positions.
function sectionMeshes(scene,buffer) {
  const p=new Float32Array(buffer,0,4*scene.vertices);
  const codes=new Uint8Array(buffer,0,16*scene.vertices);
  const full=new Uint32Array(buffer,16*scene.vertices,3*scene.triangles);
  return scene.pads.map(([id])=>{
    const output=[];
    for (let i=0;i<full.length;i+=3) {
      if ((codes[16*full[i]+15]&31)!==id) continue;
      for (let j=i;j<i+3;j++) {
        const v=4*full[j];
        output.push(p[v],p[v+1],p[v+2]);
      }
    }
    if (!output.length) throw Error("缺少原始手模");
    return new Float32Array(output);
  });
}

// The cut contains both the ball centre and the fingertip axis. On a
// sphere, reuse the paired capsule direction or the local finger axis.
// Place zero at the collider surface, with +y pointing towards the ball.
function radialCut(triangles,a,b,r,ball,radius,reference) {
  const axis=sub3(b,a), length=dot3(axis,axis);
  const foot=add3(a,mul3(axis,length?limit(dot3(sub3(ball,a),axis)/length,0,1):0));
  const delta=sub3(ball,foot), y=norm3(delta);
  const out=cross3(length?norm3(axis):reference,y);
  const z=norm3(Math.hypot(...out)>1e-7?out:cross3(Math.abs(y[0])<.9?[1,0,0]:[0,1,0],y));
  const x=cross3(y,z), origin=add3(foot,mul3(y,r));
  const plane=v=>[1e3*dot3(sub3(v,origin),x),1e3*dot3(sub3(v,origin),y)];
  const gap=(Math.hypot(...delta)-r-radius)*1e3;
  const lines=[], height=new Float64Array(3);
  let surface=Infinity;
  for (let i=0;i<triangles.length;i+=9) {
    for (let k=0;k<3;k++) {
      const j=i+3*k;
      height[k]=(triangles[j]-origin[0])*z[0]+(triangles[j+1]-origin[1])*z[1]+(triangles[j+2]-origin[2])*z[2];
    }
    // Half-open edges avoid counting a shared vertex twice.
    if ((height[0]<0)===(height[1]<0) && (height[1]<0)===(height[2]<0)) continue;
    const segment=[];
    for (let k=0;k<3;k++) {
      const m=(k+1)%3;
      if ((height[k]<0)===(height[m]<0)) continue;
      const t=height[k]/(height[k]-height[m]), j=i+3*k, l=i+3*m;
      segment.push(plane([0,1,2].map(c=>triangles[j+c]+t*(triangles[l+c]-triangles[j+c]))));
    }
    lines.push(segment);
    const [[u,v],[s,t]]=segment;
    if ((u<0)!==(s<0)) {
      const h=v-u*(t-v)/(s-u);
      if (h>=-1e3*r) surface=Math.min(surface,h);
    }
  }
  return {lines,ends:[plane(a),plane(b)],r:r*1e3,gap,ballRadius:radius*1e3,
          meshGap:Number.isFinite(surface)?gap-surface:null};
}

let sectionHands=null;
function fingerSection(track,pose) {
  const side=S.tipSide, part=S.tipPart;
  const id=side*(D.grip.shapes.length/2)+part;
  const [a,b,r]=(track.shapes??D.grip.shapes)[id];
  const T=pose.transforms[D.pads[side][0]];
  const v=sub3(pose.ball,[T[12],T[13],T[14]]);
  const ball=[0,4,8].map(i=>dot3(v,[T[i],T[i+1],T[i+2]]));
  let ref=[1,0,0];
  for (const item of D.tracks) {
    const [p,q]=(item.shapes??D.grip.shapes)[id];
    if (Math.hypot(...sub3(q,p))>1e-9) {ref=norm3(sub3(q,p)); break;}
  }
  const cut=radialCut(sectionHands[side],a,b,r,ball,D.ballRadius,ref);
  const series=tipSeries(track), k=track.step??S.tick;
  // Display recorded MuJoCo values. Float32 playback geometry is used for
  // drawing only. Occluded probes must stay explicitly unreadable.
  return {...cut,force:series.force[k],measured:series.mesh[k],collider:series.collider[k]};
}

function drawSection(ctx,width,height,track,cut,span) {
  const {lines,ends,r,gap,ballRadius,force,measured,collider}=cut;
  const compact=height<248 || width<375;
  const top=compact?29:44, bottom=compact?28:44, avail=height-top-bottom;
  const scale=Math.min(avail/span,width/(4*r+1));
  const cx=width/2, cy=top+avail/2+gap*scale/2;
  const pos=([u,v])=>[cx+scale*u,cy-scale*v];
  const mesh="#dfd4ff", pad="#83cdff", ball="#feae70";
  ctx.fillStyle="#0a1826";ctx.fillRect(0,0,width,height);
  ctx.strokeStyle="#294253";ctx.lineWidth=1;ctx.strokeRect(.5,.5,width-1,height-1);
  ctx.save();ctx.beginPath();ctx.rect(1,top,width-2,avail);ctx.clip();
  const grid=Math.pow(10,Math.ceil(Math.log10(13/scale)));
  ctx.strokeStyle="#172e40";ctx.beginPath();
  for (let i=-Math.ceil(cx/(grid*scale));i<=cx/(grid*scale);i++) {
    const x=cx+i*grid*scale;ctx.moveTo(x,top);ctx.lineTo(x,top+avail);
  }
  for (let i=Math.floor((cy-top-avail)/(grid*scale));i<=(cy-top)/(grid*scale);i++) {
    const y=cy-i*grid*scale;ctx.moveTo(0,y);ctx.lineTo(width,y);
  }
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(...pos([0,ballRadius+gap]),ballRadius*scale,0,Math.PI*2);
  ctx.fillStyle="rgba(231,115,54,.42)";ctx.fill();
  ctx.strokeStyle=ball;ctx.lineWidth=2;ctx.stroke();
  const [p,q]=ends.map(pos);
  const capsule=Math.hypot(q[0]-p[0],q[1]-p[1])>1e-7;
  ctx.beginPath();
  if (capsule) {
    const theta=Math.atan2(q[1]-p[1],q[0]-p[0]);
    ctx.arc(...p,r*scale,theta+Math.PI/2,theta+1.5*Math.PI);
    ctx.arc(...q,r*scale,theta-Math.PI/2,theta+Math.PI/2);
    ctx.closePath();
  } else ctx.arc(...p,r*scale,0,2*Math.PI);
  ctx.fillStyle="rgba(45,131,187,.26)";ctx.fill();
  ctx.strokeStyle=pad;ctx.lineWidth=1.7;ctx.setLineDash([6,3]);ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();ctx.strokeStyle=mesh;ctx.lineWidth=1.65;
  for (const [a,b] of lines) {ctx.moveTo(...pos(a));ctx.lineTo(...pos(b));}
  ctx.stroke();
  ctx.strokeStyle="#dbe6ef77";ctx.lineWidth=1;ctx.setLineDash([3,4]);
  ctx.beginPath();ctx.moveTo(cx,top);ctx.lineTo(cx,top+avail);ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth=2;ctx.strokeStyle=pad;ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();
  for (const a of capsule?[p,q]:[p]) dot(ctx,a,2.8,pad,pad);
  if (measured!==null) {
    const meshY=cy-(gap-measured)*scale, ballY=cy-gap*scale;
    const col=measured>0?"#8deddc":"#ffb878";
    ctx.strokeStyle=col;ctx.lineWidth=2;ctx.beginPath();
    for (const v of [meshY,ballY]) {ctx.moveTo(cx-6,v);ctx.lineTo(cx+6,v);}
    ctx.moveTo(cx,meshY);ctx.lineTo(cx,ballY);ctx.stroke();
  }
  const unit=[.1,.2,.5,1,2,5,10,20,50,100,200,500,1000].filter(x=>x*scale<=width*.21).pop()??.1;
  ctx.fillStyle="#071422bf";
  ctx.fillRect(7,top+avail-41,Math.max(54,unit*scale+14),35);
  const x=14,y=top+avail-13,w=unit*scale;
  ctx.strokeStyle="#e3ebf2";ctx.lineWidth=1.6;ctx.beginPath();
  ctx.moveTo(x,y-4);ctx.lineTo(x,y);ctx.lineTo(x+w,y);ctx.lineTo(x+w,y-4);ctx.stroke();
  ctx.font="12px monospace";ctx.textBaseline="bottom";ctx.fillStyle="#deecf6";
  ctx.fillText(unit+" mm",x,y-6);
  if (avail>=135 && width>295) {
    ctx.font="12px system-ui";ctx.fillStyle=ball;ctx.fillText("篮球",14,top+25);
  }
  ctx.restore();
  const tip=(S.tipSide?"右":"左")+D.grip.regions[S.tipPart];
  const load=(force>1e-6 && force<.005?"<0.005":force.toFixed(2))+" N";
  const signed=mm=>mm===null?"遮挡":(mm>0?"+":"")+mm.toFixed(3);
  const left=width<330?8:14;
  ctx.font=(compact?"12":"14")+"px system-ui";
  ctx.textBaseline="middle";ctx.textAlign="left";
  ctx.fillStyle=COLORS[Number(track===active())];ctx.fillText(track.label+" · "+tip,left,top/2,width*.44);
  ctx.textAlign="right";ctx.fillStyle="#ecf6ff";
  ctx.fillText(load+"   "+millis(track.step??S.tick)+" ms",width-left,top/2,width*.47);
  ctx.textAlign="left";ctx.fillStyle=mesh;
  ctx.fillText("手模 "+signed(measured)+" mm",left,height-bottom/2,width*.45);
  ctx.textAlign="right";ctx.fillStyle=pad;
  ctx.fillText((capsule?"胶囊 ":"球形 ")+signed(collider)+" mm",width-left,height-bottom/2,width*.45);
}
