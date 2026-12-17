"use strict";

(() => {
  const canvas = $("review-map");
  const context = canvas.getContext("2d");
  const modes = [...document.querySelectorAll("[data-review-mode]")];
  const actions = {
    resume: ["将机器人放在旧地图可辨认的位置，点选位置并拖出朝向。", "继续扫图"],
    edit: ["选择笔刷和笔划，在图上拖动修图。", ""],
    localize: ["点选机器人位置，按住拖动确定朝向。让红色激光点尽量贴合墙线，再提交校正。", "校正"],
    navigate: ["在空闲区域选目标点。拖动可指定到达朝向。", "执行导航"],
    annotations: ["在图上点击放置点位或顶点。选中顶点后再次点图可移动它。", ""],
  };
  const colors = {occupied: "#0b1716", free: "#f0f5f0", unknown: "#a4b3af"};
  let mode = "resume", batch = null, image = null, projection = null, gesture = null;
  let displayImage = null, displaySeq = 0;
  function setFinish(enabled) {
    const seq = ++displaySeq;
    displayImage = null;
    $("review-finish").setAttribute("aria-pressed", String(enabled));
    $("review-finish").textContent = enabled ? "退出修整预览" : "预览自动修整";
    $("review-finish-file").hidden = $("review-finish-note").hidden = !enabled;
    if (enabled) {
      const enhanced = new Image();
      enhanced.onload = () => {
        if (seq !== displaySeq) return;
        displayImage = enhanced;
        draw();
      };
      enhanced.onerror = () => {
        if (seq===displaySeq) { setFinish(false); feedback("修整预览暂不可用",true); }
      };
      $("review-finish-file").href = enhanced.src = "/api/mapping/archive/"+batch.id+"/finished.png?rev="+batch.revision;
    }
    update();
    draw();
  }
  $("review-finish").onclick = () => setFinish($("review-finish").getAttribute("aria-pressed")!=="true");
  window.addEventListener("workspace-change",e=>{
    if(e.detail!=="edit" && $("review-finish").getAttribute("aria-pressed")==="true") setFinish(false);
  });
  let busy = false, listed = false, lastSealed = null;
  let seenNavigation = false;
  let live = {}, liveChassis = null;
  let archivedRows = [];
  const marks = makeMapAnnotations({redraw: draw, target: pose => {
    if (pose.some(value => !Number.isFinite(value))) return;
    setPose(pose);
    mode = "navigate";
    desk.setMode(mode);
    update();
  }});

  function feedback(message = "", error = false) {
    $("review-status").textContent = message;
    $("review-status").dataset.error = String(error);
  }

  let mask=null, worker=null, trajectory=[];
  const selectedFrame=()=>batch?.publication && batch.publication.revision===batch.revision ? batch.publication : null;
  function clearance() {
    worker?.terminate(); worker=null; mask=null;
    $("clear-result").hidden=true;
    if (!image || !batch || !$("clearance").checked) return draw();
    const {width:w,height:h,resolution}=batch.grid;
    if (w*h>10000000 || Math.max(w,h)>16000) {
      $("clearance").checked=false;feedback("当前图过大，无法在浏览器中计算净空",true);
      return draw();
    }
    const layer=document.createElement("canvas");
    layer.width=w; layer.height=h;
    const ctx=layer.getContext("2d");
    ctx.drawImage(image,0,0);
    const {data:pixels}=ctx.getImageData(0,0,w,h);
    const r=Number($("radius").value)/resolution;
    const thread=worker=new Worker("/mapping-clearance.js");
    thread.onmessage=({data})=>{
      if (thread!==worker) return;
      ctx.putImageData(new ImageData(data.pixels,w,h),0,0);
      mask=layer;
      $("clear-result").textContent="绿 · 净空 ≥ "+$("radius").value+" m  "+(data.wide*resolution**2).toFixed(1)+
        " m²　  橙 · 不足  "+((data.free-data.wide)*resolution**2).toFixed(1)+" m²";
      thread.terminate();worker=null;
      draw();
    };
    thread.onerror=()=>{feedback("净空计算失败",true);thread.terminate();};
    thread.postMessage({w,h,r,pixels},[pixels.buffer]);
    draw();
  }
  $("clearance").onchange=$("radius").onchange=clearance;
  $("review-trail").onchange=draw;
  $("get-map").onclick=()=>{desk.setMode("library");desk.selectTab("catalog");};
  $("pose-here").onclick=()=>{
    const p=desk.poseFor(selectedFrame());
    if (p) {setPose(p);draw();}
  };
  $("aim-clear").onclick=()=>{
    for(const id of ["review-x","review-y","review-yaw"]) $(id).value="";
    draw();
  };
  $("aim-robot").onclick=()=>{
    const p=desk.poseFor(selectedFrame());
    if(!p) return feedback("无法取得当前地图位姿",true);
    desk.view().z=Math.max(5,desk.view().z);
    draw();desk.centreOn(p);
  };
  $("mark-here").onclick=()=>{
    const p=desk.poseFor(selectedFrame());
    if (!p) return;
    marks.place(p.slice(0,2));
    $("annotation-yaw").value=(p[2]*180/Math.PI).toFixed(1);
    draw();
  };
  for (const [id,sign] of [["yaw-left",1],["yaw-right",-1]]) $(id).onclick=()=>{
    const p=chosenPose();
    if (!p.every(Number.isFinite)) return feedback("请先选择位置与朝向",true);
    p[2]+=sign*Math.PI/36;setPose(p);draw();
  };
  async function loadTrail(data) {
    trajectory=[];
    if (!data.last_pose) return;
    try {
      const response=await fetch("/api/mapping/files/"+data.id+"/slam_trajectory.jsonl");
      if (!response.ok || Number(response.headers.get("Content-Length"))>16000000) return;
      const points=(await response.text()).trim().split("\n").filter(Boolean).map(row=>JSON.parse(row).slam_pose);
      if (batch?.id===data.id) { trajectory=points;draw(); }
    } catch { if(batch?.id===data.id) feedback("无法读取轨迹",true); }
  }

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    projection = null;
    $("review-empty").hidden = !!image;
    $("clear-result").hidden=!mask || !image;
    if (!image || !batch) {
      $("laser-state").hidden=true;
      $("map-identity").textContent=""; $("scale").hidden=true;
      desk.drawExtras(context,null);
      $("review-empty").textContent=batch?"正在读取地图…":"暂无封存图 · 在地图管理打开底盘图或导入 PNG";
      return;
    }
    const gw = batch.grid.width, gh = batch.grid.height;
    const viewport=desk.view();
    const scale = viewport.z*Math.min((width - 52) / gw, (height - 90) / gh);
    if (scale <= 0) return;
    const x = (width - gw * scale) / 2 + viewport.x, y = (height - gh * scale) / 2 + viewport.y;
    projection = {x, y, scale};
    context.imageSmoothingEnabled = false;
    context.drawImage((mode==="edit" && displayImage) || image, x, y, gw * scale, gh * scale);
    if(mask)context.drawImage(mask,x,y,gw*scale,gh*scale);
    const [left, bottom] = batch.grid.origin;
    const cell = batch.grid.resolution;
    const project = ([wx, wy]) => [x + (wx - left) * scale / cell, y + (gh - (wy - bottom) / cell) * scale];
    const current = liveChassis?.online && batch.publication?.map_name === liveChassis?.map_name
      && batch.publication?.floor === liveChassis?.floor && batch.publication?.revision === batch.revision;
    context.save();
    context.beginPath(); context.rect(x, y, gw * scale, gh * scale); context.clip();
    if (current && $("review-layer-particles").checked && live.particles?.length) {
      context.fillStyle = "#6b47a5";
      context.globalAlpha = .50;
      for (const position of live.particles) {const [px, py] = project(position); context.fillRect(px, py, 2, 2);}
      context.globalAlpha = 1;
    }
    const end = live.plan?.at(-1), target = batch.navigation?.target;
    const move = liveChassis?.move;
    if (current && $("review-layer-plan").checked && ["running", "moving"].includes(move) && end
      && target && Math.hypot(end[0] - target[0], end[1] - target[1]) <= 1.2) {
      context.beginPath();
      context.strokeStyle = "#00968a";
      context.lineWidth = 3;
      live.plan.forEach((position, i) => {
        const [px, py] = project(position); if (i) context.lineTo(px, py); else context.moveTo(px, py);
      });
      context.stroke();
    }
    if ($("review-trail").checked && trajectory.length) {
      context.beginPath();
      context.strokeStyle="#237ef8";context.lineWidth=2;
      for(const p of trajectory) context.lineTo(...project(p));
      context.stroke();
    }
    marks.draw(context, project, $("review-layer-annotations").checked);
    context.restore();
    const px=scale/cell, center=[left+(width/2-x)/px,bottom+gh*cell-(height/2-y)/px];
    const pose=desk.poseFor(selectedFrame());
    const calibrating=document.body.dataset.mode==="localize";
    const proposed=calibrating && chosenPose().every(Number.isFinite) ? chosenPose() : null;
    desk.drawLaser(context,project,pose && (proposed || pose),$("review-laser").checked,!!proposed);
    if(calibrating) {
      $("aim-robot").disabled=!pose;
      $("align-state").textContent=!pose ? "等待当前地图的底盘位姿" : !proposed ? "当前朝向 "+(pose[2]*180/Math.PI).toFixed(1)+"° · 可先取当前位姿" :
        "预计调整 "+Math.hypot(pose[0]-proposed[0],pose[1]-proposed[1]).toFixed(2)+" m · "+
        (Math.atan2(Math.sin(proposed[2]-pose[2]),Math.cos(proposed[2]-pose[2]))*180/Math.PI).toFixed(1)+"°";
      if(proposed){
        context.save();context.strokeStyle="#007e75";context.lineWidth=2;context.setLineDash([5,4]);
        context.beginPath();context.moveTo(...project(proposed));context.lineTo(...project([proposed[0]+Math.cos(proposed[2])*88/px,proposed[1]+Math.sin(proposed[2])*88/px]));context.stroke();context.restore();
      }
    }
    desk.drawExtras(context,{width,height,center,px},project,{image,geometry:batch.grid},pose);
    $("map-meta").textContent=pose?"底盘位姿已叠加":"";
    $("map-identity").textContent=batch.grid.width+" × "+batch.grid.height+" · "+(cell*100).toFixed(1)+" cm/px";
    if (document.body.dataset.mode==="library") return;
    if (mode === "edit" && gesture?.points.length) {
      const radius = $("review-radius").valueAsNumber || 3;
      context.fillStyle = context.strokeStyle = colors[$("review-brush").value];
      context.lineWidth = radius * scale * 2;
      context.lineCap = context.lineJoin = "round";
      context.beginPath();
      for (const [col, row] of gesture.points) context.lineTo(x + (col + .5) * scale, y + (row + .5) * scale);
      context.stroke();
      if (gesture.points.length === 1) {
        const [[col, row]] = gesture.points;
        context.beginPath();
        context.arc(x + (col + .5) * scale, y + (row + .5) * scale, radius * scale, 0, Math.PI * 2);
        context.fill();
      }
    }
    if (mode !== "edit" && mode !== "annotations") {
      const pose = chosenPose();
      if (pose.some(value => !Number.isFinite(value))) return;
      const [left, bottom] = batch.grid.origin;
      const resolution = batch.grid.resolution;
      const px = x + (pose[0] - left) / resolution * scale;
      const py = y + (gh - (pose[1] - bottom) / resolution) * scale;
      context.save();
      context.translate(px, py);
      context.rotate(-pose[2]);
      context.fillStyle = "#08765c";
      context.strokeStyle = "#fff";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(12, 0);
      context.lineTo(-7, -7);
      context.lineTo(-4, 0);
      context.lineTo(-7, 7);
      context.closePath();
      context.fill();
      context.stroke();
      context.restore();
    }
  }

  function chosenPose() {
    return [$("review-x").valueAsNumber, $("review-y").valueAsNumber,
      $("review-yaw").valueAsNumber * Math.PI / 180];
  }

  function setPose([x, y, yaw]) {
    $("review-x").value = x.toFixed(3);
    $("review-y").value = y.toFixed(3);
    $("review-yaw").value = (yaw * 180 / Math.PI).toFixed(1);
  }

  function update() {
    const preview = $("review-finish").getAttribute("aria-pressed")==="true";
    $("review-finish").disabled = busy || !batch;
    const locked = preview || busy || ["starting", "recording", "stopping"].includes(state.status);
    const published = batch?.publication?.revision === batch?.revision && !!batch?.publication;
    $("review-batch").disabled = busy;
    $("rename").disabled = $("duplicate").disabled = $("archive-alias").disabled = busy || !batch;
    $("archive-files").hidden = !batch;
    $("export-empty").hidden = !!batch;
    $("review-refresh").disabled = busy;
    $("alignment").hidden=mode!=="localize" || !batch;
    $("review-edit").hidden = mode !== "edit";
    $("review-pose").hidden = mode === "edit" || mode === "annotations" || !batch;
    const needsCurrent = ["localize","navigate"].includes(mode);
    const currentPose = desk.poseFor(selectedFrame());
    $("get-map").hidden = !!batch && (!needsCurrent || !!currentPose);
    $("nudge").hidden = $("review-pose").hidden;
    $("pose-here").disabled = $("mark-here").disabled = locked || !currentPose;
    $("review-submit").hidden = $("review-pose").hidden;
    $("review-submit").textContent = actions[mode][1];
    $("review-submit").disabled = locked || !batch || (mode === "resume" && !batch.can_resume) || (needsCurrent && !currentPose)
      || (mode === "navigate" && !batch.localized);
    $("review-activate").disabled = locked || !batch;
    $("review-clean").disabled = locked || !batch;
    $("review-undo").disabled = locked || !batch?.undo;
    $("review-redo").disabled = locked || !batch?.redo;
    $("review-check").disabled = busy || !batch;
    $("raster-import").disabled = locked || !token;
    $("raster-merge").disabled = locked || !batch || !$("raster-other").value;
    $("review-original").disabled = locked || !batch?.edited;
    $("review-cancel").hidden = !batch?.navigation;
    $("review-cancel").disabled = busy;
    $("review-navigation").hidden = !batch?.navigation;
    $("review-version").textContent = batch ? [batch.title,batch.edited ? "修订图" : "原始地图"].filter(Boolean).join(" · ") : "";
    $("review-published").textContent = published ? batch.publication.map_name + " · "
      + batch.publication.floor + " 层" + (batch.localized ? " · 已校正" : " · 需校正定位") : "";
    $("details").textContent=batch ? batch.grid.width+" × "+batch.grid.height+" px · "+(batch.grid.resolution*100).toFixed(1)+" cm/px" : "可从底盘读取地图，或导入 PNG。";
    $("archive-bar").textContent=batch ? batch.id+"  ·  "+($("review-published").textContent||"未启用此版本") : "未选择批次";
    $("review-hint").textContent = !batch ? "请先在地图管理中打开地图或完成一次采集。"
      : mode==="resume" && !batch.can_resume ? "此图没有原始激光记录。请选择工作台采集的批次。"
      : needsCurrent && !published ? "请从地图管理打开底盘当前图，或启用所选地图。"
      : needsCurrent && !currentPose ? "所选地图与底盘不一致，或底盘位姿暂不可用。"
      : mode === "navigate" && !batch?.localized ? "请先在已启用地图上完成定位校正。" : actions[mode][0];
    for (const button of modes) {
      button.disabled = busy;
    }
    marks.setMode(mode === "annotations" && !!batch, locked);
    $("review-edit").hidden = mode !== "edit" || !batch;
    draw();
  }

  async function request(path, settings) {
    const options = {cache: "no-store", signal: AbortSignal.timeout(settings ? 45000 : 4500)};
    if (settings) {
      options.method = "POST";
      options.headers = {"X-Collector-Token": token, "Content-Type": "application/json"};
      options.body = JSON.stringify(settings);
    }
    const response = await fetch("/api/mapping/" + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "地图操作失败");
    return data;
  }

  function showMap(data, resetPose) {
    const changed = batch?.id !== data.id || batch?.revision !== data.revision;
    if (batch?.id!==data.id) {
      desk.reset("archive");
      $("archive-zip").href="/api/mapping/archive/"+data.id+"/map.zip";
      loadTrail(data);
      const names={"manifest.json":"批次清单","map.png":"原始地图","map.yaml":"地图参数",
        ...(data.last_pose?{"slam_trajectory.jsonl":"SLAM 轨迹"}:{}),
        ...(data.can_resume?{"rosbridge.jsonl":"原始雷达"}:{})};
      $("archive-links").replaceChildren(...Object.entries(names).map(([file,label])=>{
        const a=document.createElement("a");a.className="button";a.textContent=label;
        a.href="/api/mapping/files/"+data.id+"/"+file;return a;
      }));
    }
    $("archive-alias").value=data.title||"";
    const history=$("history-list");
    history.replaceChildren();
    for(const item of archivedRows) {
      const b=document.createElement("button");
      b.setAttribute("aria-pressed",String(item.id===data.id));
      const description=document.createElement("strong"),date=document.createElement("small");
      description.textContent=item.title || (item.imported_from_chassis?"底盘地图":item.checkpoint_from?"检查点":item.raster_source?"导入地图":"扫描地图");
      date.textContent=item.finished?new Date(item.finished*1000).toLocaleString("zh-CN",{hour12:false}):item.id;
      b.title=item.id;b.append(description,date);
      b.onclick=()=>list(item.id);
      history.append(b);
    }
    batch = data;
    const other = $("raster-other"), previous = other.value;
    other.replaceChildren(new Option("请选择", ""), ...archivedRows.filter(row => row.id !== batch.id)
      .map(row => new Option(row.id, row.id)));
    if (Array.from(other.options).some(option => option.value === previous)) other.value = previous;
    $("archive-files").hidden=false;
    marks.showBatch(data);
    $("review-download").hidden = $("annotation-download").hidden = false;
    $("review-download").href = "/api/mapping/archive/" + data.id + "/revised.png";
    $("annotation-download").href = "/api/mapping/archive/" + data.id + "/annotations";
    $("annotation-download").download = data.id + "-annotations.json";
    window.dispatchEvent(new CustomEvent("mapping-archive", {detail: data}));
    if (resetPose) {
      seenNavigation = false;
      $("review-navigation").textContent = "";
      for (const id of ["review-x", "review-y", "review-yaw"]) $(id).value = "";
      if (mode === "resume" && data.last_pose) setPose(data.last_pose);
      $("review-name").value = data.publication?.map_name || "JAKA_" + data.id.replaceAll("-", "_");
      $("review-floor").value = data.publication?.floor || $("review-floor").value;
    }
    if (changed) {
      if ($("review-finish").getAttribute("aria-pressed")==="true") setFinish(false);
      image = null;
      worker?.terminate();worker=mask=null;
      const loaded = new Image();
      loaded.onload = () => {
        if (batch?.id !== data.id || batch?.revision !== data.revision) return;
        image = loaded;
        clearance();
      };
      loaded.onerror = () => feedback("无法读取地图图像", true);
      loaded.src = "/api/mapping/archive/" + data.id + "/image.png?rev=" + data.revision;
    }
    update();
  }

  async function list(preferred) {
    if (busy) return;
    busy = true;
    update();
    try {
      const select = $("review-batch");
      const current = preferred || select.value;
      const result = await request("archives");
      archivedRows = result.batches;
      select.replaceChildren(...result.batches.map(row => new Option(row.title ? row.title+" · "+row.id : (row.checkpoint_from ? "检查点 · "
        : row.imported_from_chassis ? "底盘图 · " : row.raster_source === "png" ? "导入图 · "
          : row.raster_source ? "合并图 · " : "") + row.id, row.id)));
      if (result.batches.some(row => row.id === current)) select.value = current;
      if (select.value) showMap(await request("archive/" + select.value), batch?.id !== select.value);
      else {
        worker?.terminate(); worker=mask=null;
        batch = image = null; $("archive-files").hidden=true;
        marks.showBatch(null);trajectory=[];
        $("annotation-download").hidden=$("review-download").hidden=true;
        select.replaceChildren(new Option("暂无封存图",""));
      }
      listed = true;
    } catch (error) { feedback(error.message, true); }
    finally { busy = false; update(); }
  }

  for (const name of ["rename","duplicate"]) $(name).onclick=async()=>{
    if(busy||!batch) return;
    busy=true;update();
    let result;
    try {
      result=await request("archive/"+batch.id+"/"+name,{revision:batch.revision,title:$("archive-alias").value});
    } catch(e) {feedback(e.message,true);}
    finally {busy=false;update();}
    if(result) {
      await list(result.id);
      feedback(name==="rename"?"显示名已保存":"已复制地图与标注，不含原始激光、影像和底盘绑定。");
    }
  };

  async function act(operation, parameters, message) {
    if (!batch || busy) return;
    busy = true;
    feedback();
    update();
    try {
      if (operation === "resume") {
        const {pose, ...settings} = parameters;
        await request("start", {...settings, continued_from: batch.id, resume_pose: pose});
        await refresh();
        desk.setMode("live");
      } else {
        const result = await request("archive/" + batch.id + "/" + operation, {revision: batch.revision, ...parameters});
        showMap(result, false);
        if(operation==="localize") {
          const r=result.localization;
          if(r) message=r.message+" · 偏差 "+r.distance.toFixed(2)+" m / "+r.angle_deg.toFixed(1)+"°";
          $("aim-clear").click();
        }
        if (operation === "navigate") {
          seenNavigation = false;
          $("review-navigation").textContent = "等待底盘报告导航状态";
        }
      }
      feedback(message);
    } catch (error) {
      feedback(error.message, true);
      if (operation === "navigate" || operation==="localize") {
        // The chassis may have accepted a request whose HTTP reply was lost.
        try { showMap(await request("archive/" + batch.id), false); } catch { /* Keep the original error. */ }
      }
    }
    finally { busy = false; update(); }
  }

  function pixel(event) {
    if (!projection) return null;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((event.clientX - rect.left - projection.x) / projection.scale);
    const y = Math.floor((event.clientY - rect.top - projection.y) / projection.scale);
    return x >= 0 && y >= 0 && x < batch.grid.width && y < batch.grid.height ? [x, y] : null;
  }

  function world([x, y]) {
    const [left, bottom] = batch.grid.origin;
    return [left + (x + .5) * batch.grid.resolution,
      bottom + (batch.grid.height - y - .5) * batch.grid.resolution];
  }

  canvas.addEventListener("pointerdown", event => {
    if ($("review-finish").getAttribute("aria-pressed")==="true") return;
    if (document.body.dataset.mode!==mode || event.button !== 0 || busy || ["starting", "recording", "stopping"].includes(state.status)) return;
    const point = pixel(event);
    if (!point) return;
    if (mode === "annotations") { marks.place(world(point)); return; }
    if (mode==="resume" && !batch.can_resume) return;
    canvas.setPointerCapture(event.pointerId);
    gesture = {id: event.pointerId, points: [point]};
    if (mode !== "edit") {
      const angle=chosenPose()[2];
      setPose([...world(point),Number.isFinite(angle)?angle:mode==="localize"?desk.poseFor(selectedFrame())?.[2]??0:0]);
    }
    draw();
  });
  canvas.addEventListener("pointermove", event => {
    if (gesture?.id !== event.pointerId) return;
    const point = pixel(event);
    if (!point) return;
    if (mode === "edit") {
      const previous = gesture.points.at(-1);
      if ($("review-stroke").value === "line") { gesture.points.splice(1, 1, point); draw(); return; }
      if ((point[0] !== previous[0] || point[1] !== previous[1]) && gesture.points.length < 127) gesture.points.push(point);
    } else {
      const first = gesture.points[0];
      if (Math.hypot(point[0] - first[0], point[1] - first[1]) >= 2) {
        setPose([...world(first), Math.atan2(first[1] - point[1], point[0] - first[0])]);
      }
    }
    draw();
  });
  canvas.addEventListener("pointerup", event => {
    if (gesture?.id !== event.pointerId) return;
    const points = gesture.points;
    const last = pixel(event);
    if (last && mode === "edit") {
      if ($("review-stroke").value === "line") points.splice(1, 1, last);
      else points.push(last);
    }
    gesture = null;
    draw();
    if (mode === "edit" && $("review-radius").reportValidity()) {
      act("edit", {mode: $("review-brush").value, radius: $("review-radius").valueAsNumber, points}, "笔刷已保存");
    }
  });
  canvas.addEventListener("pointercancel", () => { gesture = null; draw(); });
  $("review-batch").addEventListener("change", () => list());
  $("review-refresh").addEventListener("click", () => list());
  for (const button of modes) button.addEventListener("click", () => {
    if (mode !== button.dataset.reviewMode) {
      for (const id of ["review-x","review-y","review-yaw"]) $(id).value = "";
      if (button.dataset.reviewMode === "resume" && batch?.last_pose) setPose(batch.last_pose);
    }
    mode = button.dataset.reviewMode;
    if(mode==="localize"){
      $("review-laser").checked=$("layer-scan").checked=true;
    }
    gesture = null;
    feedback();
    update();
  });
  for (const id of ["review-x", "review-y", "review-yaw"]) $(id).addEventListener("input", draw);
  $("review-submit").addEventListener("click", () => {
    const pose = chosenPose();
    if (pose.some(value => !Number.isFinite(value))) return feedback("请在地图上选择位置和朝向", true);
    const settings = mode === "resume" ? captureSettings() : {};
    if (!settings) return feedback("请在扫图工具的采集设置中核对参数",true);
    const operation = {resume: "resume", localize: "localize", navigate: "navigate"}[mode];
    if (operation === "localize" || operation === "navigate") {
      const target = "X " + pose[0].toFixed(2) + " m，Y " + pose[1].toFixed(2) + " m，朝向 " + (pose[2]*180/Math.PI).toFixed(1) + "°";
      if (!window.confirm((operation === "localize" ? "按以下位置和朝向校正底盘定位？请先确认机器人已停稳。" : "确认导航到以下位置？机器人将开始移动。") + "\n" + target)) return;
    }
    act(operation, {pose, ...settings}, {resume: "正在读取原批次，等候续扫起点匹配", localize: "底盘位姿已核对",
      navigate: "底盘已接收导航指令"}[mode]);
  });
  $("review-clean").onclick = () => act("edit", {mode:"clean"}, "已清理狭窄飞线，可撤销。原始地图未覆盖。");
  $("review-undo").addEventListener("click", () => act("edit", {mode: "undo"}, "已撤销"));
  $("review-redo").addEventListener("click", () => act("edit", {mode: "redo"}, "已重做"));
  $("review-check").addEventListener("click", async () => {
    if (!batch || busy) return;
    try {
      const result = await request("archive/" + batch.id + "/check");
      feedback("尺寸" + (result.dimensions_match ? "一致" : "不一致") + " · 空闲 " + result.free
        + " · 障碍 " + result.occupied + " · 未知 " + result.unknown + " 像素", !result.dimensions_match || !result.free);
    } catch (error) { feedback(error.message, true); }
  });
  $("review-original").addEventListener("click", () => act("edit", {mode: "original"}, "已恢复原图"));
  $("review-activate").addEventListener("click", () => {
    if (!$("review-name").reportValidity() || !$("review-floor").reportValidity()) return;
    if (!window.confirm("确认将此图启用为底盘当前地图？启用后需要重新校正。")) return;
    act("activate", {name: $("review-name").value, floor: $("review-floor").valueAsNumber}, "底盘已启用地图，请校正定位");
  });
  $("review-cancel").addEventListener("click", () => act("cancel", {}, "底盘已接收取消导航请求"));
  async function rasterAction(endpoint, data) {
    const status = $("raster-status");
    if (busy) return;
    busy = true; update();
    status.textContent = "正在生成地图…";
    status.dataset.error = "false";
    let result;
    try {
      result = await request(endpoint, data);
      status.textContent = "已生成新批次 " + result.id;
    } catch (error) {
      status.textContent = error.message || "生成地图失败";
      status.dataset.error = "true";
    } finally { busy = false; update(); }
    if (result) await list(result.id);
  }
  $("raster-other").addEventListener("change", update);
  $("raster-merge").addEventListener("click", () => {
    const fields = ["raster-move-x", "raster-move-y", "raster-angle"].map(id => $(id));
    if (!fields.every(field => field.reportValidity()) || !batch) return;
    const [x, y, angle] = fields.map(field => field.valueAsNumber);
    rasterAction("archive/" + batch.id + "/merge", {revision: batch.revision,
      other: $("raster-other").value, x, y, angle});
  });
  $("raster-import").addEventListener("click", () => {
    const fields = ["raster-x", "raster-y", "raster-resolution"].map(id => $(id));
    if (!fields.every(field => field.reportValidity())) return;
    const [x, y, resolution] = fields.map(field => field.valueAsNumber);
    const file = $("raster-file").files[0], status = $("raster-status");
    if (!file || file.size > 9 * 1024 ** 2) {
      status.textContent = "请选择不超过 9 MiB 的 PNG 占据图";
      status.dataset.error = "true";
      return;
    }
    const reader = new FileReader();
    reader.onload = () => rasterAction("catalog/import", {png: reader.result.split(",", 2)[1], x, y, resolution});
    reader.onerror = () => { status.textContent = "无法读取选中的 PNG"; status.dataset.error = "true"; };
    reader.readAsDataURL(file);
  });
  for (const layer of ["annotations", "plan", "particles"])
    $("review-layer-" + layer).addEventListener("change", draw);
  window.addEventListener("mapping-open-batch", ({detail}) => list(detail));
  window.addEventListener("mapping-overlays", ({detail}) => { live = detail.telemetry; liveChassis = detail.chassis; draw(); });
  window.addEventListener("mapping-state", () => {
    if (!busy && (!listed || (state.status === "sealed" && lastSealed !== state.id))) {
      if (state.status === "sealed") lastSealed = state.id;
      list(lastSealed);
    }
    update();
  });
  window.addEventListener("mapping-chassis-state", ({detail}) => {
    const goal = batch?.navigation;
    if (liveChassis) liveChassis = {...liveChassis, online: detail.online, move: detail.status?.move_status};
    if (desk.reviewing()) draw();
    if (!goal || !detail.online || detail.link_stale) return;
    const status = detail.status?.move_status;
    if (status === "running" || status === "moving") {
      seenNavigation = true;
      $("review-navigation").textContent = "底盘导航中";
    } else if (seenNavigation || status !== goal.previous_status) {
      const labels = {succeeded: "底盘报告已到达", failed: "底盘报告导航失败",
        canceled: "底盘报告导航已取消", cancelled: "底盘报告导航已取消"};
      if (labels[status]) $("review-navigation").textContent = labels[status];
    }
  });
  desk.drawArchive=draw;
  new ResizeObserver(draw).observe(canvas);
  update();
})();
