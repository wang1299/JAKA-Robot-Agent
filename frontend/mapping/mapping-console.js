"use strict";

// One visible map, with separate viewports and coordinate frames for live and archived data.
const desk = (() => {
  const body = document.body, stage = document.querySelector(".stage");
  const icons = {
    process:"M3 5h18v5H3zM3 15h7v5H3zM14 15h7v5h-7zM12 10v2.5M6 15v-2.5h12V15",
    cube:"M12 2 2 7.5v10L12 23l10-5.5v-10L12 2ZM2 7.5 12 13l10-5.5M12 13v10M7 5l10 5.5",
    refresh:"M20 10A8.5 8.5 0 1 0 19 17M20 4v6h-6",
    logo:"M12 2 2 7.5 12 13l10-5.5L12 2ZM2 12l10 5.5L22 12M2 16.5 12 22l10-5.5",
    scan:"M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5M5 12h14M9 8h6m-6 8h6",
    repeat:"M3 11a9 9 0 1 1 2 7M3 4v7h7m1-4 6 5-6 4Z",
    pen:"m4 15 12-12q1-1 2 0l3 3q1 1 0 2L9 20l-6 1 1-6Zm9-9 5 5M4 15l5 5",
    pin:"M20 10c0 5-8 12-8 12s-8-7-8-12a8 8 0 0 1 16 0ZM15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    cross:"M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0ZM12 1v6m0 10v6M1 12h6m10 0h6M11 12h2",
    nav:"M3 10 21 3l-7 18-3-8-8-3Z", stack:"m2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5",
    pulse:"M2 12h5l3-9 4 18 3-9h5", battery:"M2 6h17v12H2ZM22 10v4M6 10v4m4-4v4m4-4v4",
    expand:"M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6", play:"M6 4v16l13-8-13-8Z",
    pan:"M12 2v20M2 12h20M9 5l3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3",
    ruler:"M2 15 15 2l7 7L9 22Zm3-3 3 3m1-7 3 3m1-7 3 3",
    panel:"M2 4h20v16H2ZM15 4v16M7 9l3 3-3 3",mini:"M2 4h20v16H2Zm10 8h7v5h-7Z",
    camera:"M2 7h5l2-3h6l2 3h5v13H2ZM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0"
  };
  for (const icon of document.querySelectorAll("[data-icon]")) {
    icon.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + icons[icon.dataset.icon] + '"/></svg>';
  }
  const narrow = matchMedia("(max-width:780px)");
  const reviewing = () => body.dataset.view === "archive";
  let redraw = paint, chassis = {}, identity = {}, base = null, updating = false, retry = 0;
  let current = null, miniFrame = null, drag = null, toastTimer, lastMode = "", frameId = "";
  let tool = "", draft = [], angle = 0, markBusy = false, markFrame = "";
  let boundaries = [], boundary = 0, frontierKey = "";
  const tab = () => body.dataset.tab;
  const isLive = () => ["home","live"].includes(body.dataset.mode);
  const useRun = () => !!state.id && (body.dataset.mode==="live" || ["starting","recording","stopping"].includes(state.status));
  let laser=null,laserUntil=0;
  function drawLaser(ctx,project,position,enabled,preview=false,runScan=null) {
    const label=$("laser-state");
    label.hidden=!enabled;
    if (!enabled) return;
    const scan=performance.now()<laserUntil?laser:null;
    const points=runScan || scan?.points;
    if (!position || !points?.length) {
      label.textContent=!position?"激光 · 等待同图位姿":"激光 · 等待扫描";
      return;
    }
    const [x,y,a]=position, c=Math.cos(a), s=Math.sin(a);
    const convert=([u,v])=>project([x+c*u-s*v,y+s*u+c*v]);
    const pixels=points.map(runScan?project:convert);
    const [ox,oy]=runScan?project(position):convert(scan.origin);
    ctx.save();
    ctx.beginPath();
    const stride=Math.max(1,Math.ceil(points.length/(preview?95:40)));
    for(let i=0;i<pixels.length;i+=stride) {
      ctx.moveTo(ox,oy);ctx.lineTo(...pixels[i]);
    }
    ctx.strokeStyle=preview?"#e8403055":"#ed47372e";ctx.lineWidth=1;ctx.stroke();
    ctx.fillStyle="#e13b2c";
    for (const [u,v] of pixels) ctx.fillRect(u-1.35,v-1.35,2.7,2.7);
    ctx.restore();
    label.textContent=(preview?"校正预览":"激光")+" · "+points.length+" 点";
  }
  $("layer-scan").onchange=()=>{ $("review-laser").checked=$("layer-scan").checked;redraw(); };
  $("review-laser").onchange=()=>{ $("layer-scan").checked=$("review-laser").checked;redraw(); };
  const marking = () => isLive() && tab() === "mark" && state.status === "recording";
  const views = {live:{x:0,y:0,z:1}, archive:{x:0,y:0,z:1}};
  const view = () => views[body.dataset.view];
  function log(message) {
    const list = $("events"), item = document.createElement("li");
    item.textContent = new Date().toLocaleTimeString("zh-CN", {hour12:false}) + "  " + message;
    list.prepend(item);
    if (list.children.length > 120) list.lastChild.remove();
  }
  function toast(message) {
    log(message);
    clearTimeout(toastTimer);
    $("toast").textContent = message;
    $("toast").hidden = false;
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3600);
  }
  function selectTab(name) {
    body.dataset.tab = name;
    document.querySelectorAll("[data-tab]").forEach(button => {
      if (button !== body) button.setAttribute("aria-pressed", String(button.dataset.tab === name));
    });
    for (const sheet of document.querySelectorAll("[data-sheet]")) sheet.hidden = !sheet.dataset.sheet.split(" ").includes(name);
    $("chassis-catalog").open = name === "catalog";
    $("workbench-diagnostics").open = name === "health";
    $("map-raster-tools").open = name === "raster";
    if (name === "mark") { setTool("");syncMarks(); }
    if (isLive() && $("drive-end")) {
      (name==="mark"?$("mark-save").parentElement:document.querySelector(".drive-actions")).append($("drive-end"));
      paint();
    }
  }
  function setMode(name) {
    // Select the renderer before displaying its tool pane.
    const archive = !["home","live","diagnostics","indoor","process"].includes(name);
    const section=({process:"process",library:"manage",indoor:"scene",live:"build",resume:"build",edit:"build"})[name] || "main";
    body.dataset.section=section;
    for(const b of document.querySelectorAll("[data-section-target]")) b.setAttribute("aria-pressed",String(b.dataset.sectionTarget===section));
    for(const nav of document.querySelectorAll("[data-strip]")) nav.hidden=nav.dataset.strip!==section;
    $("laser-state").hidden=true;
    body.dataset.mode = name;
    $("pipeline").hidden = name !== "process";
    $("indoor").hidden = name !== "indoor";
    window.dispatchEvent(new CustomEvent("workspace-change", {detail: name}));
    body.dataset.view = archive ? "archive" : "live";
    redraw = archive ? desk.drawArchive : paint;
    for (const btn of document.querySelectorAll("button[data-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === name));
      if (btn.dataset.mode === name) $("mode-label").textContent = btn.textContent;
    }
    current = null;
    $("map-meta").textContent = "";
    $("scale").hidden = true;
    $("pointer").textContent = "X —   Y —";
    $("clear-result").hidden = true;
    $("mini").parentElement.hidden = true;
    if (lastMode || !narrow.matches) body.classList.remove("fold");
    lastMode = name;
    selectTab(({process:"control",home:"control",live:"control",library:"archive",diagnostics:"health"})[name] || "tools");
    setTool(name === "library" ? "pan" : "");
    sync();redraw();
  }
  for (const btn of document.querySelectorAll("button[data-mode],button[data-section-target],button[data-tab],#collapse")) {
    btn.addEventListener("click", event => {
      if (!$("drive-end").hidden || $("drive-profile").disabled && !$("drive-start").hidden) {
        // Keep the dead-man controls visible even when the tool pane changes.
        if (!btn.dataset.tab || !["control","mark"].includes(btn.dataset.tab)) {
          event.stopImmediatePropagation();
          toast("请先结束控制，再切换页面");
          return;
        }
      }
      if (btn.id === "collapse") body.classList.toggle("fold");
      else if (btn.dataset.mode) setMode(btn.dataset.mode);
      else if(btn.dataset.sectionTarget) setMode(btn.dataset.sectionTarget==="main"?"home":"live");
      else selectTab(btn.dataset.tab);
    });
  }
  // A compact stop bar remains available while placing live annotations.
  const end = $("drive-end");
  new MutationObserver(() => {
    if (!end.hidden) {
      body.classList.remove("fold");
      if (!isLive()) setMode("live");
    }
    body.classList.toggle("armed", !end.hidden);
    if (end.hidden && $("drive-hint").dataset.error === "true") toast($("drive-hint").textContent);
  }).observe(end,{attributes:true,attributeFilter:["hidden"]});
  $("full").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch { toast("浏览器不支持全屏，可按 F11"); }
  };
  document.querySelector(".camera-viewport").onclick = async () => {
    const camera = document.querySelector(".camera");
    if (!end.hidden) return toast("请先结束控制再放大画面");
    try {
      if (document.fullscreenElement === camera) await document.exitFullscreen();
      else await camera.requestFullscreen();
    } catch { toast("当前浏览器不支持放大预览"); }
  };
  function setTool(next) {
    tool = next;
    stage.dataset.tool = next;
    drag = null;
    for (const id of ["pan","measure"]) $(id).setAttribute("aria-pressed",String(tool===id));
    measuring = next === "measure";
    measurement = [];
    $("measure-reset").hidden = !measuring;
    $("measure-reset").parentElement.hidden = !measuring;
    $("measure-value").textContent = "在地图上依次选点";
    redraw?.();
  }
  for (const id of ["pan","measure"]) $(id).onclick = () => setTool(tool === id ? "" : id);
  $("measure-reset").onclick = () => setTool("measure");
  $("overview").onclick = () => {
    $("overview").setAttribute("aria-pressed",String($("overview").getAttribute("aria-pressed")!=="true"));
    redraw();
  };
  function reset(which = body.dataset.view) {
    Object.assign(views[which],{x:0,y:0,z:1});
    if (which === body.dataset.view) { measurement = []; if (measuring) setTool(""); }
  }
  function unfollow() {
    if (reviewing() || !$("follow").checked) return;
    $("follow").checked = false;
    const center = current?.center;
    paint();
    if (center && current) {
      view().x = (current.center[0]-center[0])*current.px;
      view().y = (center[1]-current.center[1])*current.px;
    }
  }
  function scale(factor, x=0, y=0) {
    if (!current) return;
    const v=view(), z=Math.min(24,Math.max(.25,v.z*factor));
    if (reviewing() || !$("follow").checked) {
      v.x = x + (v.x-x)*z/v.z;
      v.y = y + (v.y-y)*z/v.z;
    }
    v.z = z;
    redraw();
  }
  $("zoom-in").onclick = () => scale(1.3);
  $("zoom-out").onclick = () => scale(1/1.3);
  $("zoom-reset").onclick = () => { reset(); $("follow").checked=false; redraw(); };
  $("follow").onchange = () => { view().x = view().y = 0; paint(); };
  const world = (x,y) => [current.center[0]+(x-current.width/2)/current.px,
    current.center[1]-(y-current.height/2)/current.px];
  const coord = pt => "X " + pt[0].toFixed(2) + "   Y " + pt[1].toFixed(2) + " m";
  function measure(point) {
    if (measurement.length >= 128) return;
    measurement.push(point);
    let total=0, last=0;
    for (let i=1;i<measurement.length;i++) {
      last = Math.hypot(pointDiff(i,0),pointDiff(i,1));
      total += last;
    }
    function pointDiff(i,k) { return measurement[i][k]-measurement[i-1][k]; }
    $("measure-value").textContent = measurement.length > 1
      ? "末段 " + last.toFixed(2) + " m · 累计 " + total.toFixed(2) + " m" : "选择第二点";
    redraw();
  }
  for (const el of [$("map"),$("review-map")]) {
    el.oncontextmenu = e => e.preventDefault();
    el.addEventListener("wheel", e => {
      e.preventDefault();
      if (!drag) scale(e.deltaY<0?1.16:1/1.16,e.offsetX-el.clientWidth/2,e.offsetY-el.clientHeight/2);
    },{passive:false});
    el.addEventListener("pointerdown", e => {
      if (!current || drag || !e.isPrimary) { e.stopImmediatePropagation(); return; }
      if (e.button===0 && measuring) {
        measure(world(e.offsetX,e.offsetY));
      } else if (e.button===0 && !tool && marking()) {
        vertex(world(e.offsetX,e.offsetY));
      } else if (!reviewing() || tool==="pan" || e.button!==0 || body.dataset.mode==="library" || body.classList.contains("fold")) {
        unfollow();
        drag={id:e.pointerId,x:e.clientX-view().x,y:e.clientY-view().y};
        el.setPointerCapture(e.pointerId);
      } else return;
      e.stopImmediatePropagation();
    },true);
    el.addEventListener("pointermove", e => {
      if (drag?.id===e.pointerId) {
        view().x = e.clientX-drag.x;
        view().y = e.clientY-drag.y;
        redraw();
      }
      if (current && !drag) $("pointer").textContent = coord(world(e.offsetX,e.offsetY));
    });
    for (const ev of ["pointerup","pointercancel","lostpointercapture"])
      el.addEventListener(ev,e=>{if (drag?.id===e.pointerId) drag=null;});
  }
  function centreOn(point) {
    unfollow();
    if (!current) return;
    view().x+=(current.center[0]-point[0])*current.px;
    view().y+=(point[1]-current.center[1])*current.px;
    redraw();
  }
  $("mini").onclick = e => {
    if (miniFrame) centreOn([miniFrame.x+e.offsetX*320/e.target.clientWidth/miniFrame.k,
      miniFrame.y-e.offsetY*196/e.target.clientHeight/miniFrame.k]);
  };
  function robot(ctx,x,y,theta) {
    ctx.save();
    ctx.translate(x,y);
    ctx.rotate(-theta);
    ctx.beginPath(); ctx.arc(0,0,21,0,2*Math.PI);
    ctx.fillStyle="#ffb53d42"; ctx.fill();
    ctx.beginPath(); ctx.moveTo(14,0); ctx.lineTo(-9,-9); ctx.lineTo(-5,0); ctx.lineTo(-9,9); ctx.closePath();
    ctx.fillStyle="#ffbd4a"; ctx.strokeStyle="#452d19"; ctx.lineWidth=1.8; ctx.fill(); ctx.stroke();
    ctx.restore();
  }
  function drawExtras(ctx, viewport, project, grid, pose) {
    current=viewport;
    const mini=$("mini");
    mini.parentElement.hidden = !grid || $("overview").getAttribute("aria-pressed")!=="true";
    if (!current) { $("pose-readout").textContent="暂无位姿"; return; }
    const {center,px,width,height}=current;
    $("pose-readout").textContent=pose ? coord(pose)+"   θ "+(pose[2]*180/Math.PI).toFixed(1)+"°" : "暂无对应位姿";
    const length=10**Math.floor(Math.log10(86/px));
    const meters=[5,2,1].find(n=>n*length*px<=92)*length;
    $("scale").hidden=false;
    $("scale").textContent=Number(meters.toPrecision(3))+" m";
    $("scale").style.width=meters*px+"px";
    if (grid && !mini.parentElement.hidden) {
      const {geometry:g,image}=grid, w=g.width*g.resolution,h=g.height*g.resolution;
      const c=mini.getContext("2d"), k=Math.min(304/w,180/h), x=(320-w*k)/2, y=(196-h*k)/2;
      miniFrame={x:g.origin[0]-x/k,y:g.origin[1]+h+y/k,k};
      c.clearRect(0,0,320,196);
      c.drawImage(image,x,y,w*k,h*k);
      c.strokeStyle="#087e70"; c.lineWidth=3;
      const x0=Math.max(1,(center[0]-miniFrame.x-width/px/2)*k);
      const y0=Math.max(1,(miniFrame.y-center[1]-height/px/2)*k);
      const x1=Math.min(319,(center[0]-miniFrame.x+width/px/2)*k);
      const y1=Math.min(195,(miniFrame.y-center[1]+height/px/2)*k);
      if (x1>x0 && y1>y0) c.strokeRect(x0,y0,x1-x0,y1-y0);
      if (pose) { c.fillStyle="#ffb341"; c.beginPath(); c.arc((pose[0]-miniFrame.x)*k,(miniFrame.y-pose[1])*k,6,0,Math.PI*2); c.fill(); }
    }
    if (pose) robot(ctx,...project(pose),pose[2]);
    if (!reviewing()) drawMarks(ctx,project,grid);
    if (measurement.length) poly(ctx,measurement.map(project),"#ffb24a",false,"");
  }
  function poly(ctx, points, color, close, name) {
    if (!points.length) return;
    ctx.save(); ctx.strokeStyle=color; ctx.fillStyle=color; ctx.lineWidth=2;
    ctx.beginPath(); for(const p of points) ctx.lineTo(...p);
    if(close)ctx.closePath(); ctx.stroke();
    for (const p of points) { ctx.beginPath(); ctx.arc(...p,4,0,2*Math.PI); ctx.fill(); }
    if(name){ctx.font="bold 13px Microsoft YaHei";ctx.fillText(name,points[0][0]+7,points[0][1]-5);}
    ctx.restore();
  }
  function vertex(point,theta=0) {
    if (!marking() || markBusy) return;
    if ($("live-kind").value==="point") draft=[];
    if (draft.length<96) draft.push(point.slice(0,2));
    angle=theta; syncMarks(); paint();
  }
  function syncMarks() {
    const ready=marking() && state.grid?.revision && !markBusy;
    $("here").disabled=!ready || !state.position || !state.odom_online;
    $("pop-vertex").disabled=!draft.length || markBusy;
    $("mark-undo").disabled=!ready || !state.marks?.length;
    $("mark-save").textContent = {point:"添加点位",wall:"添加禁行线",zone:"添加区域",route:"添加路径"}[$("live-kind").value];
    $("mark-save").disabled=!ready || draft.length<({point:1,wall:2,zone:3,route:2})[$("live-kind").value];
    $("vertex-count").textContent = ready ? "已选 "+draft.length+" 个顶点 · 已保存 "+(state.marks?.length || 0)+" 条" : "等待采集与有效激光数据";
    $("mark-list").replaceChildren(...(state.marks||[]).slice().reverse().map(row=>{
      const li=document.createElement("li"); li.textContent=row.name+" · "+row.vertices.length+" 点"; return li;
    }));
  }
  function drawMarks(ctx,project,grid) {
    if ($("show-marks").checked) {
      for(const row of state.marks||[]) poly(ctx,row.vertices.map(project),
        ({point:"#087ca2",zone:"#ffb341",wall:"#ff6b6b",route:"#c5a4ff"})[row.kind],row.kind==="zone",row.name);
    }
    if (marking()) poly(ctx,draft.map(project),"#a63278",$("live-kind").value==="zone","草稿");
    if (grid && exploring() && state.id) {
      if (grid.key!==frontierKey) findBoundaries(grid);
      boundaries.forEach((p,i)=>{
        const [x,y]=project(p);
        ctx.strokeStyle=boundary===i?"#ffbf57":"#007e73";
        ctx.beginPath();ctx.arc(x,y,boundary===i?12:5,0,Math.PI*2);ctx.lineWidth=2;ctx.stroke();
      });
    }
  }
  $("live-kind").onchange=()=>{draft=[];syncMarks();paint();};
  $("pop-vertex").onclick=()=>{draft.pop();syncMarks();paint();};
  $("here").onclick=()=>{if (state.position) vertex(state.position,state.position[2]);};
  async function saveMark(undo) {
    if (markBusy || !marking()) return;
    const kind=$("live-kind").value;
    const name=$("live-name").value.trim() || $("live-kind").selectedOptions[0].textContent+" "+((state.marks?.length||0)+1);
    const data={batch:state.id,closures:state.slam.loop_closures};
    if(undo) data.undo=state.marks.at(-1).id;
    else data.item={name,kind,subtype:({point:"normal",zone:"note",wall:"wall",route:"two_way"})[kind],vertices:draft,yaw:angle};
    markBusy=true; syncMarks();
    try {
      const r=await fetch("/api/mapping/mark",{method:"POST",headers:{"X-Collector-Token":token,"Content-Type":"application/json"},
        body:JSON.stringify(data),signal:AbortSignal.timeout(5000)});
      if(!r.ok) throw new Error((await r.json()).error);
      draft=[];$("live-name").value="";
      log(undo?"已撤回随扫标注":"已标注 "+name);
      await refresh();
    } catch(e) {toast(e.message);}
    finally {markBusy=false;syncMarks();paint();}
  }
  $("mark-save").onclick=()=>saveMark(false);
  $("mark-undo").onclick=()=>saveMark(true);
  function exploring() { return $("frontiers").getAttribute("aria-pressed")==="true"; }
  function findBoundaries(grid) {
    // colourMap has already flattened live alpha to white/free, grey/unknown, dark/obstacle.
    const g=grid.geometry, work=document.createElement("canvas");
    const stride=Math.max(1,Math.ceil(Math.max(g.width,g.height)/850));
    const w=work.width=Math.ceil(g.width/stride),h=work.height=Math.ceil(g.height/stride);
    const ctx=work.getContext("2d");
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(grid.image,0,0,w,h);
    const data=ctx.getImageData(0,0,w,h).data;
    const bins=new Map(),step=g.resolution*stride;
    for(let y=1;y<h-1;y++) for(let x=1;x<w-1;x++){
      const i=(y*w+x)*4;
      if(data[i]===255 && (data[i-4]===220 || data[i+4]===220 || data[i-w*4]===220 || data[i+w*4]===220)){
        const key=Math.floor(x*step)+":"+Math.floor(y*step);
        const bin=bins.get(key)||[0,0,0];
        bin[0]+=x;bin[1]+=y;bin[2]++;bins.set(key,bin);
      }
    }
    boundaries=[...bins.values()].filter(b=>b[2]*step>=.45).sort((a,b)=>b[2]-a[2]).slice(0,20)
      .map(([x,y,n])=>[g.origin[0]+(x/n+.5)*step,g.origin[1]+(h-y/n-.5)*step]);
    boundary=boundary%boundaries.length||0;frontierKey=grid.key;
    $("frontier-note").textContent="待查看边界 "+boundaries.length+" 处，仅供补扫参考";
    $("skip-frontier").disabled=!boundaries.length;
  }
  $("frontiers").onclick=()=>{
    $("frontiers").setAttribute("aria-pressed",String(!exploring()));
    frontierKey=""; $("skip-frontier").disabled=true;
    $("frontier-note").textContent=exploring()?"等待本次采集生成栅格":"";
    paint();
  };
  $("skip-frontier").onclick=()=>{
    if (!boundaries.length) return;
    boundary=(boundary+1)%boundaries.length;centreOn(boundaries[boundary]);paint();
  };
  // Read the verified raster only on a frame change. Do not create a copy or request motion.
  async function preview() {
    if (!token || useRun() || reviewing() || updating || base || Date.now()<retry || !chassis.online) return;
    updating=true;
    try {
      const r=await fetch("/api/mapping/current.png",{cache:"no-store",signal:AbortSignal.timeout(14000)});
      if(!r.ok) throw new Error("底盘图暂不可用");
      const geometry=JSON.parse(r.headers.get("X-Mapping-Frame"));
      const bitmap=await createImageBitmap(await r.blob());
      if (useRun() || !geometry || bitmap.width!==geometry.width || bitmap.height!==geometry.height) {bitmap.close();return;}
      const image=colourMap(bitmap);
      bitmap.close();
      base={geometry,image};paint();
    } catch(e) { retry=Date.now()+20000;log("读取底盘图失败，等待重试"); }
    finally { updating=false; }
  }
  function colourMap(bitmap,live=false) {
    const image=document.createElement("canvas");
    image.width=bitmap.width;image.height=bitmap.height;
    const ctx=image.getContext("2d");
    ctx.drawImage(bitmap,0,0);
    // Recolour the display copy in strips. Preserve the original occupancy values on disk.
    for(let y=0;y<image.height;y+=128) {
      const strip=ctx.getImageData(0,y,image.width,Math.min(128,image.height-y)), d=strip.data;
      for(let i=0;i<d.length;i+=4){
        const value=d[i];
        const tone = live ? (!d[i+3] ? 220 : d[i+3] < 190 ? 255 : 22)
          : !d[i+3] ? 220 : value<=80 ? 22 : value>=235 ? 255 : 220;
        d[i]=d[i+1]=d[i+2]=tone; d[i+3]=255;
      }
      ctx.putImageData(strip,0,y);
    }
    return image;
  }
  function poseFor(frame) {
    const p=chassis.status?.current_pose;
    if (!frame || !chassis.online || chassis.link_stale || !p || frame.map_name!==identity.map_name ||
        frame.floor!==identity.floor || (chassis.status.current_floor!=null && Number(chassis.status.current_floor)!==frame.floor) ||
        ![p.x,p.y,p.theta].every(Number.isFinite)) return null;
    return [p.x,p.y,p.theta];
  }
  function idleMap() {
    if (useRun()) return null;
    if (base && !reviewing()) {
      $("map-title").textContent="底盘当前图";
      $("slam-tracking").textContent=base.geometry.map_name+" · "+base.geometry.floor+" 层 · 只读";
    }
    return base;
  }
  window.addEventListener("mapping-chassis-state",({detail})=>{
    chassis=detail;
    if (!useRun() && !reviewing()) {preview();paint();}
  });
  window.addEventListener("mapping-overlays",({detail})=>{
    identity=detail.chassis;
    laser=detail.telemetry?.laser;
    laserUntil=performance.now()+1900;
    if (base && identity.map_name && (identity.map_name!==base.geometry.map_name || identity.floor!==base.geometry.floor)) {
      base=null;reset("live");
    }
    preview();
    if (!useRun() && !reviewing()) paint();
  });
  function sync() {
    const active=["starting","recording","stopping"].includes(state.status);
    body.dataset.scanning=String(active);
    const config=state.settings;
    if (frameId!==(state.id||"")) {
      frameId=state.id||"";reset("live");draft=[];boundaries=[];frontierKey="";
      $("skip-frontier").disabled=true;
      if (active && config) {
        $("scan-resolution").value=String(config.resolution);
        $("loop-radius").value=config.loop_radius??1.35;
        $("precision").value=config.precise?"dense":"normal";
        $("auto").checked=config.auto_capture;
        $("capture-mode").value=config.capture_mode;
        $("capture-interval").value=config.capture_interval_s;
        $("step-turn").value=config.turn_deg;
        $("step-distance").value=config.distance_m;
        updateCaptureControls(true);
      }
    }
    const version=state.id+"/"+state.slam?.loop_closures;
    if(markFrame!==version && draft.length){draft=[];toast("回环已更新地图，请重新选取草稿顶点");}
    markFrame=version;
    $("precision").disabled=$("loop-radius").disabled=active||action;
    $("sampling").textContent=($("scan-resolution").selectedOptions[0]?.textContent||"")+"  ·  "+
      (!$("auto").checked?"手动采样":state.timed_capture && $("capture-mode").value==="interval"
       ?"每 "+$("capture-interval").value+" 秒采样":"按位姿采样")+"  ·  "+(state.photos||0)+" 组 RGB-D";
    if (!reviewing()) {
      $("map-title").textContent=!useRun() && base ? "底盘当前图" : "实时二维 SLAM";
      if (!useRun() && base) $("slam-tracking").textContent=base.geometry.map_name+" · "+base.geometry.floor+" 层 · 只读";
      $("map-meta").textContent = active ? "关键帧 "+(state.slam?.keyframes||0)+"  ·  重叠率 "+
        (state.slam?.overlap==null?"—":Math.round(100*state.slam.overlap)+"%") : "";
    }
    syncMarks();
    preview();
  }
  for (const id of ["scan-resolution","auto","capture-mode","capture-interval"]) $(id).addEventListener("change",sync);
  let previous="";
  window.addEventListener("mapping-state",()=>{
    const summary=state.status+" "+(state.error||feedError||"");
    if(summary!==previous) {previous=summary;log($("run-status").textContent+" "+(state.error||feedError||""));}
    sync();
  });
  for (const id of ["workbench-stop-result","review-status","catalog-operation","annotation-status","notice","drive-hint"]) {
    let text="";
    new MutationObserver(()=>{
      const next=$(id).textContent;
      if (text!==next && next) { if (id==="workbench-stop-result") toast(next); else log(next); }
      text=next;
    }).observe($(id),{childList:true,subtree:true,characterData:true});
  }
  if(narrow.matches) body.classList.add("fold");
  window.addEventListener("DOMContentLoaded",()=>setMode("home"));
  return {colourMap,drawLaser,useRun,centreOn,view,reset,setMode,selectTab,drawExtras,poseFor,idleMap,toast,reviewing,robot};
})();
