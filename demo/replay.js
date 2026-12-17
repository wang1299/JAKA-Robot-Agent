"use strict";
const get = id => document.getElementById(id);
const ids = ["32", "26", "33", "34", "65", "882"];
const points = Uint8Array.from(atob(scan), ch => ch.charCodeAt(0));
const canvas = get("cloud");
const ctx = canvas.getContext("2d");
let selected = "32", frame = "14", annotated = true;
const nameFor = id => observations[id].name + " · " + id;
const distance = (a, b) => Math.hypot(a.xyz[0]-b.xyz[0], a.xyz[1]-b.xyz[1]);

function button(parent, title, action) {
  const b = document.createElement("button");
  b.type = "button";
  b.setAttribute("aria-label", title);
  b.addEventListener("click", action);
  get(parent).append(b);
  return b;
}
const choices = new Map();
for (const id of ids) {
  const b = button("picks", nameFor(id), () => select(id));
  b.textContent = observations[id].name;
  const ref = document.createElement("i");
  ref.textContent = "#" + id;
  b.append(ref);
  choices.set(id,b);
}
function select(id) {
  selected = id;
  const obj = observations[id], frames = Object.keys(obj.frames);
  if (!frames.includes(frame)) frame = frames[0];
  for (const [key,b] of choices) b.setAttribute("aria-pressed", key === id);
  get("film").replaceChildren();
  for (const key of frames) {
    const b = button("film", "查看第 " + key + " 号原图", () => {
      frame = key;
      showPhoto();
    });
    b.dataset.frame = key;
    const img = new Image();
    img.src = "frames/" + key + ".jpg";
    img.alt = "帧 " + key;
    b.append(img);
  }
  const nearest = ids.filter(key => key !== id)
    .sort((a,b) => distance(obj,observations[a]) - distance(obj,observations[b]))[0];
  const other = observations[nearest];
  const shared = frames.filter(key => key in other.frames);
  get("title").textContent = nameFor(id);
  get("xyz").innerHTML = obj.xyz.map((v,i) => "<b>" + "XYZ"[i] + "</b>" + v.toFixed(2)).join("");
  get("analysis").innerHTML = "样例中与它最近的物体是 <strong>" + nameFor(nearest) +
    "</strong>，水平间距约 <strong>" + distance(obj,other).toFixed(2) + " 米</strong>。" +
    (shared.length ? "两者在 " + shared.join("、") + " 号原图中同时有观测框。" :
      "这三张照片里没有同时标注二者的画面。");
  get("label").textContent = nameFor(id);
  showPhoto();
  schedule();
}

function showPhoto() {
  get("rgb").src = "frames/" + frame + ".jpg";
  get("frame").textContent = "RGB  /  " + frame.padStart(3, "0");
  const keys = Object.keys(observations[selected].frames);
  get("counter").textContent = "视角 " + (keys.indexOf(frame)+1) + " / " + keys.length;
  for (const b of get("film").children) b.setAttribute("aria-pressed", b.dataset.frame === frame);
  get("boxes").replaceChildren();
  for (const id of ids) {
    const box = observations[id].frames[frame];
    if (!box) continue;
    const [x,y,r,bottom] = box;
    const b = button("boxes", nameFor(id), () => select(id));
    b.className = "box";
    b.dataset.active = selected === id;
    b.title = nameFor(id);
    Object.assign(b.style, {left:x/12.8+"%", top:y/8+"%", width:(r-x)/12.8+"%", height:(bottom-y)/8+"%"});
    if (selected === id) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = observations[id].name;
      b.append(tag);
    }
  }
}
get("toggle").onclick = () => {
  annotated = !annotated;
  get("boxes").hidden = !annotated;
  get("toggle").setAttribute("aria-pressed", annotated);
  get("toggle").textContent = annotated ? "隐藏标注" : "显示标注";
};

// Orthographic view of the same six objects, in a common local coordinate frame.
const palette = ["#477782","#65a5ab","#79ccd0","#81ded3","#82ecdc","#b5eee1","#c2f2ea"];
let yaw, pitch, pending = false;
function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {pending = false; draw();});
}
function reset() { yaw = 0.58; pitch = 0.76; schedule(); }
function rotate(dx,dy) {
  yaw += dx;
  pitch = Math.min(1.47,Math.max(.1,pitch+dy));
  schedule();
}
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = Math.min(devicePixelRatio,2);
  canvas.width = w*ratio;
  canvas.height = h*ratio;
  ctx.scale(ratio,ratio);
  const c = Math.cos(yaw), s = Math.sin(yaw), p = Math.sin(pitch), q = Math.cos(pitch);
  const scale = Math.min(w/7.5,h/(7.5*p+2.5*q));
  function project(x,y,z) {
    x-=2.5; y-=2.9;
    return [w/2+(s*x-c*y)*scale, h*.52-((c*x+s*y)*p+(z-1)*q)*scale];
  }
  ctx.strokeStyle = "#5695a54d";
  ctx.beginPath();
  for(let i=-3;i<=9;i++){
    ctx.moveTo(...project(-3,i,0)); ctx.lineTo(...project(9,i,0));
    ctx.moveTo(...project(i,-3,0)); ctx.lineTo(...project(i,9,0));
  }
  ctx.stroke();
  const size = Math.max(1.25,scale*.03);
  for(let i=0;i<points.length;i+=3) {
    const z = points[i+2]/25;
    const [x,y] = project(points[i]/25,points[i+1]/25,z);
    ctx.globalAlpha = z<.12 ? .29 : .75;
    ctx.fillStyle = palette[Math.min(6, Math.floor(z*4))];
    ctx.fillRect(x,y,size,size);
  }
  ctx.globalAlpha = 1;
  for (const id of ids) {
    const [x,y] = project(...observations[id].xyz);
    if (id === selected) {
      get("point").style.cssText = "left:"+x+"px;top:"+y+"px";
      get("label").style.cssText = "left:"+Math.max(80,Math.min(w-80,x))+"px;top:"+Math.max(33,y-18)+"px";
    } else {
      ctx.beginPath(); ctx.arc(x,y,4,0,2*Math.PI);
      ctx.fillStyle = "#173743"; ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6; ctx.stroke();
    }
  }
}
get("count").textContent = (points.length/3).toLocaleString("en-US") + " POINTS  /  XYZ";
get("reset").onclick = reset;
canvas.onpointerdown = e => canvas.setPointerCapture(e.pointerId);
canvas.onpointermove = e => {
  if (canvas.hasPointerCapture(e.pointerId)) rotate(e.movementX*.009,e.movementY*.006);
};
canvas.onkeydown = e => {
  const d = {ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.1],ArrowDown:[0,.1]}[e.key];
  if(d) { e.preventDefault(); rotate(...d); }
};
new ResizeObserver(schedule).observe(canvas);
reset();
select(selected);
