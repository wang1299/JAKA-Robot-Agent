"use strict";
const $=id=>document.getElementById(id), clamp=(v,a,b)=>Math.max(a,Math.min(v,b));
const {cams,tiles}=data, local=location.protocol==="file:";
const photoURL=i=>local?"../../atlas/rgb/"+encodeURIComponent(cams[i][6]):"/api/mapping/products/combined/rgb/"+i+".jpg";
const canvas=$("scene"), pos=[0,0,0], keys=new Set(), thumbs=[35,60,121,195,238,274];
let yaw=0,pitch=0,session=1,zoom=1,current=238,modePhoto=false,available=false;
let hintTimer,dirty=true,busy=false,requested=false,drag=null,target=null,gl,worker,paint;
let active=[],lastSort=0,lastMove=0,coarse=false,lastPlan=0,needsPlan=true,tipTime=0;
function tip(msg,ms=3300){
  clearTimeout(hintTimer); $("tip").textContent=msg;$("tip").hidden=false;
  if(ms)hintTimer=setTimeout(()=>$("tip").hidden=true,ms);
}
function basis(){
  const c=Math.cos(yaw),s=Math.sin(yaw),p=Math.sin(pitch),q=Math.cos(pitch);
  return [[s,-c,0],[c*p,s*p,-q],[c*q,s*q,p]];
}
function focal(){return Math.max(canvas.width*.536,canvas.height*.86)*zoom}
function resize(){
  const ratio=Math.min(devicePixelRatio,1.6,1920/Math.max(1,canvas.clientWidth));
  canvas.width=Math.max(1,Math.round(canvas.clientWidth*ratio));canvas.height=Math.max(1,Math.round(canvas.clientHeight*ratio));
  dirty=requested=needsPlan=true;
}
// Sort visible splats in a dedicated worker. Buckets run from far to near for source-over.
// Whole tiles stay here. Only a tightly packed visible buffer traverses the worker boundary.
function sortWorker(){
 const cache=new Map(),bins=new Uint32Array(16384);
 let ids=new Uint32Array(0),bucket=new Uint16Array(0);
 self.onmessage=({data:m})=>{
   if(m.add){cache.set(m.add,new Uint32Array(m.buf));return}
   if(m.drop){cache.delete(m.drop);return}
   const {list,eye,axes:[r,d,f],ax,ay,fast,epoch}=m;
   const blocks=list.map(k=>cache.get(k)).filter(Boolean);
   const stride=fast?3:1;
   const size=blocks.reduce((n,b)=>n+Math.ceil(b.length/(4*stride)),0);
   if(size>ids.length){ids=new Uint32Array(size+50000);bucket=new Uint16Array(ids.length)}
   let count=0;
   const px=eye[0]*500+32768,py=eye[1]*500+32768,pz=eye[2]*500+32768;
   bins.fill(0);
   for(let j=0;j<blocks.length;j++){
     const a=blocks[j];
     for(let i=0;i<a.length;i+=4*stride){
       const x=(a[i]&65535)-px,y=(a[i]>>>16)-py,z=(a[i+1]&65535)-pz;
       const depth=f[0]*x+f[1]*y+f[2]*z;
       if(depth<105||depth>7400||Math.abs(r[0]*x+r[1]*y)>ax*depth+130 ||
          Math.abs(d[0]*x+d[1]*y+d[2]*z)>ay*depth+130)continue;
       const b=16383-(depth*2|0);
       ids[count]=(j<<24)|i; bucket[count]=b; bins[b]++; count++;
     }
   }
   for(let i=0,c=0;i<bins.length;i++){const n=bins[i];bins[i]=c;c+=n}
   const step=Math.max(1,Math.ceil(count/m.limit));
   if(step>1){
     bins.fill(0);
     for(let i=0;i<count;i+=step)bins[bucket[i]]++;
     for(let i=0,c=0;i<bins.length;i++){const n=bins[i];bins[i]=c;c+=n}
   }
   const out=new Uint32Array(Math.ceil(count/step)*4);
   for(let i=0;i<count;i+=step){
     const idx=ids[i],a=blocks[idx>>>24],k=idx&0xffffff,p=bins[bucket[i]]++*4;
     out[p]=a[k];out[p+1]=a[k+1];out[p+2]=a[k+2];out[p+3]=a[k+3];
   }
   self.postMessage({buf:out.buffer,fast,epoch,step},[out.buffer]);
 };
}
// Close-up detail uses real 3D triangles back-projected from the registered RGB-D pair.
// Keep reconstructed depth and depth edges separately, with less weight off-axis.
let enhance=true,detailPass=null,software=false;
function makeDetailPass() {
 const meshes=new Map(),grids=new Map(),missing=new Set(),pendingMesh=new Set();
 const program=gl.createProgram();
 for(const [type,code] of [
   [gl.VERTEX_SHADER,`#version 300 es
   layout(location=0) in vec3 world;
   layout(location=1) in vec2 uv;
   uniform mat3 R;
   uniform vec3 eye;
   uniform vec2 proj;
   out vec2 coord;
   void main(){
     vec3 p=R*(world-eye);
     gl_Position=vec4(p.xy*proj,1.01*p.z-.42,p.z);
     coord=uv;
   }`],
   [gl.FRAGMENT_SHADER,`#version 300 es
   precision highp float;
   uniform sampler2D rgb;
   uniform float strength;
   in vec2 coord;
   out vec4 frag;
   void main(){
     vec2 e=min(coord,1.-coord);
     float a=strength*smoothstep(.0,.044,min(e.x,e.y));
     frag=vec4(texture(rgb,coord).rgb*a,a);
   }`]
 ]){
   const sh=gl.createShader(type);gl.shaderSource(sh,code);gl.compileShader(sh);
   if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
   gl.attachShader(program,sh);
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 const u=n=>gl.getUniformLocation(program,n),R=u("R"),E=u("eye"),P=u("proj"),A=u("strength");
 function dispose(m){
   gl.deleteTexture(m.tex);gl.deleteBuffer(m.vbo);gl.deleteBuffer(m.ibo);gl.deleteVertexArray(m.vao);
 }
 function make(i,depth,img){
   const [fx,fy,cx,cy,...mat]=data.calibration[i],cam=cams[i];
   const vertices=new Float32Array(16000*5),idx=new Uint16Array(16000*6);
   const estimated=[],edge=[];
   let count=0;
   function tri(i,j,k){
     const a=depth[i]&32767,b=depth[j]&32767,c=depth[k]&32767,min=Math.min(a,b,c),max=Math.max(a,b,c);
     if(min<300||max>13000)return;
     if(max-min>70+.044*min){edge.push(i,j,k);return}
     if((depth[i]|depth[j]|depth[k])&32768){estimated.push(i,j,k);return}
     idx[count++]=i;idx[count++]=j;idx[count++]=k;
   }
   for(let j=0;j<16000;j++){
     const col=j%160,row=Math.floor(j/160),x=col*8+4,y=row*8+4,z=(depth[j]&32767)*.001;
     const dx=(x-cx)*z/fx,dy=(y-cy)*z/fy;
     for(let k=0;k<3;k++)vertices[j*5+k]=cam[k]+mat[k]*dx+mat[k+3]*dy+mat[k+6]*z;
     vertices[j*5+3]=(x+.5)/1280;vertices[j*5+4]=(y+.5)/800;
     if(row<99&&col<159){tri(j,j+1,j+160);tri(j+1,j+161,j+160)}
   }
   idx.set(estimated,count);idx.set(edge,count+estimated.length);
   const tex=gl.createTexture(),vao=gl.createVertexArray(),vbo=gl.createBuffer(),ibo=gl.createBuffer();
   gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
   gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
   gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,20,0);
   gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,2,gl.FLOAT,false,20,12);
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);
   gl.bindTexture(gl.TEXTURE_2D,tex);
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
   gl.bindVertexArray(null);return {tex,vao,vbo,ibo,count,est:estimated.length,edge:edge.length};
 }
 async function acquire(i){
   pendingMesh.add(i);
   const group=i>>3;
   try{
     if(!grids.has(group))grids.set(group,bytes(data.grids[group]));
     const raw=await grids.get(group);
     const depth=new Uint16Array(raw,(i%8)*32000,16000);
     const image=new Image();
     const blob=local?URL.createObjectURL(new Blob([await bytes({id:"r"+i})],{type:"image/jpeg"})):null;
     try{
       image.src=blob||photoURL(i);await image.decode();
       meshes.set(i,make(i,depth,image));
     }finally{
       if(blob)URL.revokeObjectURL(blob);
       gl.bindVertexArray(null);
     }
     if(meshes.size>6){const first=meshes.keys().next().value;dispose(meshes.get(first));meshes.delete(first)}
     dirty=true;
   }catch(e){console.warn("RGB-D",i,e);missing.add(i);tip("当前原始 RGB-D 数据加载失败，显示纯高斯场景")}
   finally{pendingMesh.delete(i)}
 }
 return axes=>{
   const [id]=nearest(pos[0],pos[1],.94);
   if(!meshes.has(id)&&!pendingMesh.has(id)&&!missing.has(id)&&pendingMesh.size<2)acquire(id);
   let selected=null,weight=0,delta=0;
   for(const [i,m] of meshes){
     const c=cams[i];if(c[5]!==session)continue;
     const dist=Math.hypot(c[0]-pos[0],c[1]-pos[1]),dot=Math.cos(c[3]-yaw);
     const strength=.985*clamp(1.15-dist/1.08,0,1)*clamp((dot-.36)*2.14,0,1);
     if(strength>weight){selected=m;weight=strength;delta=dist}
   }
   if(!selected)return;
   gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
   gl.uniformMatrix3fv(R,false,[0,1,2].flatMap(i=>axes.map(v=>v[i])));
   gl.uniform3fv(E,pos);gl.uniform2f(P,2*focal()/canvas.width,-2*focal()/canvas.height);
   gl.uniform1f(A,weight);gl.bindTexture(gl.TEXTURE_2D,selected.tex);
   gl.bindVertexArray(selected.vao);
   gl.drawElements(gl.TRIANGLES,selected.count,gl.UNSIGNED_SHORT,0);
   gl.uniform1f(A,weight*clamp(1-delta*1.52,0,1));
   if(delta<.65)gl.drawElements(gl.TRIANGLES,selected.est,gl.UNSIGNED_SHORT,selected.count*2);
   if(delta<.12){
     gl.uniform1f(A,weight*(1-delta/.12));
     gl.drawElements(gl.TRIANGLES,selected.edge,gl.UNSIGNED_SHORT,(selected.count+selected.est)*2);
   }
   gl.disable(gl.DEPTH_TEST);gl.bindVertexArray(null);
 };
}
$("enhance").onclick=()=>{
 enhance=!enhance;$("enhance").setAttribute("aria-pressed",enhance);dirty=true;
 tip(enhance?"实景增强已开启 · 近景叠加实测 RGB-D 表面":"纯高斯模式 · InfiniSplat v3",2300);
};
function startRenderer(){
 gl=canvas.getContext("webgl2",{alpha:false,antialias:false,depth:true,powerPreference:"high-performance"});
 if(!gl)throw Error("此浏览器未启用 WebGL 2");
 const debug=gl.getExtension("WEBGL_debug_renderer_info");
 software=debug&&/swiftshader|llvmpipe|software|basic render/i.test(gl.getParameter(debug.UNMASKED_RENDERER_WEBGL));
 detailPass=makeDetailPass();
 const program=gl.createProgram();
 function shader(type,source){
   const sh=gl.createShader(type);gl.shaderSource(sh,source);gl.compileShader(sh);
   if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
   gl.attachShader(program,sh);
 }
 shader(gl.VERTEX_SHADER,`#version 300 es
 precision highp float;
 precision highp int;
 layout(location=0) in uvec4 a;
 uniform vec3 eye;
 uniform mat3 R;
 uniform vec2 screen;
 uniform float focal,spread;
 out vec4 color; out vec2 uv;
 vec4 unpack8(uint n){return vec4(uvec4(n,n>>8u,n>>16u,n>>24u)&uvec4(255u));}
 void main(){
   vec3 world=(vec3(uvec3(a.x&65535u,a.x>>16u,a.y&65535u))-32768.)*.002;
   vec3 p=R*(world-eye);
   gl_Position=vec4(2.,2.,2.,1.);
   if(p.z<.205)return;
   float k=focal/p.z;
   vec2 center=p.xy*k;
   if(any(greaterThan(abs(center),.68*screen)))return;
   vec4 b=unpack8(a.y),c=unpack8(a.z),o=unpack8(a.w);
   vec3 scale=exp2((vec3(b.zw,c.x)-128.)/24.)*.016*spread;
   vec3 s=(o.yzw-128.)/127.;
   float t=dot(s,s);
   vec4 q=vec4(1.-t,2.*s)/(1.+t);
   float w=q.x,x=q.y,y=q.z,z=q.w;
   mat3 rot=mat3(1.-2.*(y*y+z*z),2.*(x*y+w*z),2.*(x*z-w*y),
                2.*(x*y-w*z),1.-2.*(x*x+z*z),2.*(y*z+w*x),
                2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y));
   mat3 v=transpose(R*rot);
   vec3 gx=(v*vec3(1.,0.,-p.x/p.z))*scale*k;
   vec3 gy=(v*vec3(0.,1.,-p.y/p.z))*scale*k;
   float A=dot(gx,gx)+.32,B=dot(gx,gy),D=dot(gy,gy)+.32;
   float L=sqrt(A);
   uv=vec2((gl_VertexID&1)==0?-2.8:2.8,(gl_VertexID&2)==0?-2.8:2.8);
   vec2 delta=mat2(L,B/L,0.,sqrt(max(.001,D-B*B/A)))*uv;
   vec2 ndc=(center+delta)*2./screen;
   gl_Position=vec4(ndc.x,-ndc.y,0.,1.);
   color=vec4(c.yzw,o.x)/255.;
 }`);
 shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float;
 in vec4 color;in vec2 uv;out vec4 frag;
 void main(){
   float a=min(.994,color.a*exp(-.5*dot(uv,uv)));
   if(a<.0039)discard;
   frag=vec4(color.rgb*a,a);
 }`);
 gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);
 const u=n=>gl.getUniformLocation(program,n),R=u("R"),E=u("eye"),F=u("focal"),S=u("screen"),H=u("spread");
 const buf=gl.createBuffer();
 gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.enableVertexAttribArray(0);
 gl.vertexAttribIPointer(0,4,gl.UNSIGNED_INT,16,0);gl.vertexAttribDivisor(0,1);
 gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.clearColor(.81,.837,.84,1);
 let count=0,fast=false,step=1,generation=-1;
 const url=URL.createObjectURL(new Blob(["("+sortWorker.toString()+")()"],{type:"text/javascript"}));
 worker=new Worker(url);URL.revokeObjectURL(url);
 worker.onerror=()=>fallback("渲染线程无法启动");
 worker.onmessage=({data:m})=>{
   busy=false;
   if(m.epoch!==epoch||!available)return;
   count=m.buf.byteLength/16;fast=m.fast;step=m.step;generation=m.epoch;
   gl.bindBuffer(gl.ARRAY_BUFFER,buf);
   gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(m.buf),gl.DYNAMIC_DRAW);
   dirty=true;
   if(!modePhoto&&complete&&!fast&&count<19000&&performance.now()-tipTime>7000){
     tip("此方向观测稀疏，可点复位或查看拍摄原图");tipTime=performance.now();
   }
 };
 paint=()=>{
   const axes=basis();
   gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   gl.bindVertexArray(null);gl.useProgram(program);
   gl.uniformMatrix3fv(R,false,[0,1,2].flatMap(i=>axes.map(v=>v[i])));
   gl.uniform3fv(E,pos);gl.uniform2f(S,canvas.width,canvas.height);gl.uniform1f(F,focal());
   gl.uniform1f(H,Math.min(4.4,Math.pow(step,.34)*(fast?1.39:1)*(coverage<.22?1.86:1)));
   if(generation===epoch&&count)gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
   if(enhance)detailPass(axes);
 };
 canvas.addEventListener("webglcontextlost",()=>fallback("图形设备连接中断"));
 available=true;
}
let epoch=0,pending=0,coverage=0,complete=false;
const loaded=new Map(),inflight=new Set(),failed=new Map(),callbacks=new Map();
window.tourBytes=(id,text)=>{
  const resolve=callbacks.get(id);
  if(!resolve)return;
  const b=atob(text),a=new Uint8Array(b.length);
  for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);
  resolve(a.buffer);
};
async function bytes(tile){
 if(!local){
   const response=await fetch("/api/mapping/tour/"+tile.id+".bin?v="+tile.sha.slice(0,12),{signal:AbortSignal.timeout(45000)});
   if(!response.ok)throw Error("分块读取失败");
   return response.arrayBuffer();
 }
 const script=document.createElement("script");
 try{
   return await new Promise((resolve,reject)=>{
     callbacks.set(tile.id,resolve);
     script.src="resources/"+tile.id+".js";script.onerror=reject;
     script.onload=()=>reject(Error("无效分块"));document.head.append(script);
   });
 }finally{callbacks.delete(tile.id);script.remove()}
}
function desired(){
 const x=pos[0],y=pos[1],out=[];
 for(const t of tiles){
   if(t.s!==session)continue;
   const [[l,b],[r,u]]=t.b, dx=clamp(x,l,r)-x,dy=clamp(y,b,u)-y;
   const dist=Math.hypot(dx,dy),ahead=dx*Math.cos(yaw)+dy*Math.sin(yaw);
   if(dist>(t.lod?5.3:10.5)||dist>3&&ahead<-.8*dist)continue;
   out.push({t,value:dist-.35*ahead+(t.lod?4:0)});
 }
 active=out.sort((a,b)=>a.value-b.value).map(v=>v.t);
 const keep=new Set(active.map(t=>t.id));
 let n=0;
 for(const k of loaded.values())n+=k;
 for(const [id,size] of loaded){
   if(n<6800000)break;
   if(!keep.has(id)){worker.postMessage({drop:id});loaded.delete(id);n-=size}
 }
 stream();
}
function stream(){
 if(!available)return;
 let sum=0,done=0,errors=0;
 for(const t of active){
   sum+=t.n;
   if(loaded.has(t.id)){done+=t.n;continue}
   if(failed.get(t.id)>=2){errors++;continue}
   if(pending>=3||inflight.has(t.id))continue;
   pending++;inflight.add(t.id);
   bytes(t).then(async buf=>{
     if(buf.byteLength!==t.n*16)throw Error("分块长度不符");
     if(crypto.subtle){
       const sha=await crypto.subtle.digest("SHA-256",buf);
       if(Array.from(new Uint8Array(sha),v=>v.toString(16).padStart(2,"0")).join("")!==t.sha)throw Error("分块校验失败");
     }
     if(!available)return;
     worker.postMessage({add:t.id,buf},[buf]);loaded.set(t.id,t.n);requested=true;
   }).catch(()=>failed.set(t.id,1+(failed.get(t.id)||0)))
     .finally(()=>{inflight.delete(t.id);pending--;stream()});
 }
 coverage=sum?done/sum:0;complete=done===sum&&sum>0;
 $("load").hidden=complete||modePhoto;$("load").style.transform="scaleX("+coverage+")";
 if(!modePhoto)$("detail").textContent=complete?"InfiniSplat v3 · 3D 漫游":errors?"部分分块未加载，点复位重试":"加载附近场景 "+Math.round(coverage*100)+"%";
 if(!pending&&!done)fallback("场景数据不可用");
}
function scheduleSort(now,moving){
 if(!available||busy||!requested||modePhoto||now-lastSort<(moving?72:95))return;
 const list=active.filter(t=>loaded.has(t.id)).map(t=>t.id);
 if(!list.length)return;
 busy=true;requested=false;lastSort=now;
 const limit=software?(moving?14000:79000):(moving?230000:980000);
 worker.postMessage({epoch,list,eye:pos,axes:basis(),fast:moving,limit,ax:canvas.width*.6/focal(),ay:canvas.height*.6/focal()});
}
const [res,ox,oy,height]=data.plan, floor=new Image(),plan=$("plan"),ctx=plan.getContext("2d");
const pixels=(x,y)=>[(x-ox)/res,height-1-(y-oy)/res];
let geo,transform,expanded=false;
floor.onload=()=>{
 const c=document.createElement("canvas");c.width=floor.width;c.height=floor.height;
 const g=c.getContext("2d");g.drawImage(floor,0,0);geo=g.getImageData(0,0,c.width,c.height).data;
 needsPlan=true;
};
floor.src=data.floor;
function drawMap(){
 if(!geo)return;
 const w=plan.clientWidth,h=plan.clientHeight;
 if(plan.width!==2*w||plan.height!==2*h){plan.width=2*w;plan.height=2*h}
 ctx.setTransform(2,0,0,2,0,0);ctx.fillStyle="#dedede";ctx.fillRect(0,0,w,h);
 const k=expanded?Math.min(w/44,h/57):Math.min(w,h)/(session?11:16);
 const [x,y]=expanded?[.5,5.2]:pos;
 const [u,v]=pixels(x,y);
 const xy=(a,b)=>[w/2+(a-x)*k,h/2-(b-y)*k];transform=xy;
 ctx.drawImage(floor,w/2-u*k*res,h/2-v*k*res,floor.width*k*res,floor.height*k*res);
 for(const [a,b,,,,s] of cams){
   ctx.fillStyle=s?"#e49037":"#138b80";
   ctx.beginPath();ctx.arc(...xy(a,b),expanded?2.5:1.9,0,Math.PI*2);ctx.fill();
 }
 ctx.save();ctx.translate(...xy(...pos));ctx.rotate(-yaw);
 ctx.beginPath();ctx.moveTo(0,0);ctx.arc(0,0,35,-.82,.82);ctx.fillStyle="#00988e48";ctx.fill();
 ctx.beginPath();ctx.moveTo(11,0);ctx.lineTo(-7,7);ctx.lineTo(-4,0);ctx.lineTo(-7,-7);ctx.closePath();
 ctx.fillStyle="#074a51";ctx.strokeStyle="white";ctx.lineWidth=2;ctx.fill();ctx.stroke();ctx.restore();
}
function expand(value){
 expanded=value;$("map").classList.toggle("big",value);
 $("mapTitle").textContent=value?"点选拍摄位置　·　绿色走廊 / 橙色室内":"平面图";
 drawMap();
}
$("expand").onclick=()=>expand(!expanded);
plan.onclick=e=>{
 if(!transform)return;
 let best=24,i=-1;
 cams.forEach(([x,y],j)=>{
   const [u,v]=transform(x,y),dist=Math.hypot(e.offsetX-u,e.offsetY-v);
   if(dist<best){i=j;best=dist}
 });
 if(i>=0){expand(false);jump(i)}else if(!expanded)expand(true);else tip("请点击彩色采集点");
};
function nearest(x,y,angle=0){
 let n=Infinity,id=-1;
 cams.forEach(([a,b,,y0,,s],i)=>{
   if(s!==session)return;
   const d=(a-x)**2+(b-y)**2+angle*(1-Math.cos(yaw-y0));
   if(d<n){id=i;n=d}
 });
 return [id,Math.sqrt(n)];
}
function clearPath(x,y){
 if(!geo)return false;
 const len=Math.hypot(x-pos[0],y-pos[1]),n=Math.ceil(len/res);
 for(let j=1;j<=n;j++){
   const [u,v]=pixels(pos[0]+(x-pos[0])*j/n,pos[1]+(y-pos[1])*j/n);
   if(geo[(Math.round(v)*floor.width+Math.round(u))*4]<240)return false;
 }
 return true;
}
function move(dx,dy){
 const x=pos[0]+dx,y=pos[1]+dy,[i,d]=nearest(x,y);
 if(d>(session?1.05:1.5)||!clearPath(x,y)){
   if(performance.now()>tipTime+3000){tip("已到漫游边界，可点平面图换位置",1800);tipTime=performance.now()}
   target=null;return;
 }
 pos[0]=x;pos[1]=y;current=i;mark();
}
const rings=Array.from({length:3},()=>{
 const b=document.createElement("button");b.className="step";b.hidden=true;b.title="移动到这里";
 b.onclick=()=>{target=cams[+b.dataset.dest]};$("steps").append(b);return b;
});
function steps(){
 const [r,d,f]=basis(),w=canvas.clientWidth,h=canvas.clientHeight,k=focal()*w/canvas.width,spots=[];
 if(!modePhoto&&!expanded&&!drag&&!keys.size&&!target){
   cams.forEach(([x,y,,,,s],i)=>{
     if(s!==session)return;
     const a=x-pos[0],b=y-pos[1],dist=Math.hypot(a,b);
     if(dist<1.75||dist>6)return;
     const dot=t=>a*t[0]+b*t[1]-pos[2]*t[2],z=dot(f);
     if(z<.55)return;
     const u=w/2+dot(r)*k/z,v=h/2+dot(d)*k/z;
     if(u<w*.15||u>w*.85||v>h-110||v<h*.42||!clearPath(x,y))return;
     spots.push({i,u,v,dist});
   });
 }
 const list=[];
 for(const p of spots.sort((a,b)=>a.dist-b.dist)){
   if(list.length===3)break;
   if(!list.some(q=>Math.hypot(q.u-p.u,q.v-p.v)<94))list.push(p);
 }
 rings.forEach((b,i)=>{
   const p=list[i];b.hidden=!p;if(!p)return;
   b.dataset.dest=p.i;b.style.left=p.u+"px";b.style.top=p.v+"px";
   b.style.transform="translate(-50%,-50%) scale("+clamp(4/p.dist,.6,1.15)+")";
 });
}
function badges(){
 $("title").textContent=session?"室内工作室":"室外走廊";
 $("hall").setAttribute("aria-pressed",!session);$("room").setAttribute("aria-pressed",!!session);
 const index=thumbs.reduce((a,b)=>Math.abs(a-current)<=Math.abs(b-current)?a:b);
 for(const a of $("spots").children)a.classList.toggle("on",+a.dataset.i===index);
}
function photo(show){
 modePhoto=show||!available;
 $("photo").setAttribute("aria-pressed",modePhoto);
 $("compare").hidden=$("still").hidden=!modePhoto;$("pad").hidden=$("guide").hidden=$("enhance").hidden=modePhoto;
 $("back").hidden=!available;$("load").hidden=true;
 if(modePhoto){
   release();$("detail").textContent=available?"拍摄原图":"原图浏览 · 3D 不可用";
   $("still").src=photoURL(current);$("frame").textContent=(current+1)+" / "+cams.length;
   $("prev").disabled=current===0;$("next").disabled=current===cams.length-1;
 }else{stream();dirty=requested=true}
 steps();badges();
}
function fallback(msg){
 available=false;if(worker)worker.terminate();
 photo(true);tip(msg+"，已切换到原图浏览。请用支持 WebGL 2 的浏览器打开。",0);
}
function jump(i){
 release();const c=cams[i];
 if(!c)return;
 current=i;session=c[5];zoom=1;[pos[0],pos[1],pos[2],yaw,pitch]=c;
 epoch++;target=null;dirty=needsPlan=requested=true;lastPlan=0;failed.clear();
 if(available){$("tip").hidden=true;desired()}
 photo(!available);
}
for(const [j,i] of thumbs.entries()){
 const btn=document.createElement("button"),pic=new Image(),s=document.createElement("span");
 pic.src=photoURL(i);pic.alt="";btn.dataset.i=i;
 s.textContent=["门厅","长廊","走廊中段","走廊南端","室内过道","办公区"][j];
 btn.append(pic,s);btn.onclick=()=>jump(i);$("spots").append(btn);
}
$("room").onclick=()=>jump(238);$("hall").onclick=()=>jump(60);
$("photo").onclick=()=>{if(!modePhoto)current=nearest(...pos.slice(0,2),.8)[0];photo(!modePhoto)};
$("prev").onclick=()=>{jump(current-1);photo(true)};$("next").onclick=()=>{jump(current+1);photo(true)};
$("back").onclick=()=>photo(false);
$("still").onerror=()=>tip("无法读取对应照片，请核对图像目录");
$("reset").onclick=()=>jump(nearest(pos[0],pos[1])[0]);
$("full").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen().catch(()=>tip("可用 F11 切换全屏"));
function mark(){lastMove=performance.now();dirty=needsPlan=requested=true}
function key(k,on){
 if(on){target=null;keys.add(k)}else keys.delete(k);
 const b=document.querySelector('[data-key="'+k+'"]');if(b)b.classList.toggle("down",on);
 dirty=true;
}
function release(){
 for(const k of keys)key(k,false);
 target=drag=null;
}
const codes={ArrowUp:"w",ArrowDown:"s",ArrowLeft:"a",ArrowRight:"d",KeyW:"w",KeyA:"a",KeyS:"s",KeyD:"d",KeyQ:"q",KeyE:"e"};
window.addEventListener("keydown",e=>{
 if(e.code==="Escape"){expand(false);if(modePhoto&&available)photo(false);return}
 if(modePhoto||expanded||e.metaKey||e.ctrlKey||e.altKey||!codes[e.code])return;
 e.preventDefault();key(codes[e.code],true);
});
window.addEventListener("keyup",e=>{if(codes[e.code])key(codes[e.code],false)});
window.addEventListener("blur",release);document.addEventListener("visibilitychange",release);
for(const b of document.querySelectorAll("[data-key]")){
 b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);key(b.dataset.key,true)};
 b.onlostpointercapture=b.onpointercancel=b.onpointerup=()=>key(b.dataset.key,false);
}
canvas.onpointerdown=e=>{
 if(expanded){expand(false);return}
 canvas.setPointerCapture(e.pointerId);target=null;drag=[e.clientX,e.clientY,e.pointerId];
};
canvas.onpointermove=e=>{
 if(!drag||e.pointerId!==drag[2])return;
 yaw-=(e.clientX-drag[0])*.004/zoom;
 pitch=clamp(pitch-(e.clientY-drag[1])*.004/zoom,-1.25,1.25);
 drag=[e.clientX,e.clientY,e.pointerId];mark();
};
canvas.onlostpointercapture=canvas.onpointerup=()=>{drag=null;dirty=true};
canvas.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.73,2.8);mark()};
let prev=performance.now();
function tick(now){
 const dt=Math.min(.065,(now-prev)/1000);prev=now;
 if(available&&!modePhoto&&!expanded){
   if(keys.size){
     const diff=(a,b)=>+keys.has(a)-keys.has(b);
     const turn=diff("a","d");
     if(turn){yaw+=turn*dt*1.38;mark()}
     const f=diff("w","s"),l=diff("q","e"),k=dt*(session?.86:1.42)/Math.max(1,Math.hypot(f,l));
     if(f||l)move((f*Math.cos(yaw)-l*Math.sin(yaw))*k,(f*Math.sin(yaw)+l*Math.cos(yaw))*k);
   }else if(target){
     const x=target[0]-pos[0],y=target[1]-pos[1],d=Math.hypot(x,y);
     if(d<.025)target=null;
     else{const a=Math.min(1,dt*Math.min(3,1+d)/d);move(x*a,y*a)}
   }
   const moving=now-lastMove<150;
   if(coarse!==moving){coarse=moving;requested=dirty=true}
   if(needsPlan&&(now-lastPlan>310||!moving)){desired();lastPlan=now;needsPlan=false;badges()}
   scheduleSort(now,moving);
   if(dirty){
     paint();$("heading").style.transform="rotate("+(Math.PI/2-yaw)+"rad)";
     drawMap();steps();dirty=false;
   }
 }
 requestAnimationFrame(tick);
}
window.addEventListener("resize",()=>{resize();drawMap()});
resize();
try{startRenderer()}catch(err){fallback(err.message)}
const initial=Number(new URLSearchParams(location.search).get("view")??238);
jump(Number.isInteger(initial)&&cams[initial]?initial:238);
requestAnimationFrame(tick);
