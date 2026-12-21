"use strict";

const $ = id => document.getElementById(id);
if (!["127.0.0.1", "localhost"].includes(location.hostname)) $("independent-photo").remove();
const canvas = $("map");
const drawing = canvas.getContext("2d");
let token = "";
let state = {status: "idle"};
let action = false;
let actionError = "";
let feedError = "";
let lastImage = "";
let gridView = null;
let gridRequest = "";
let transform = null;
let measuring = false;
let measurement = [];
const phaseNames = {
  idle: "待开始", starting: "正在连接", recording: "采集中",
  stopping: "正在封存", sealed: "已封存", error: "采集异常",
};

function elapsed(value) {
  const seconds = Math.max(0, Math.floor(value));
  return [Math.floor(seconds / 60), seconds % 60].map(x => String(x).padStart(2, "0")).join(":");
}

function badge(element, text, tone = "") {
  element.lastChild.textContent = text;
  element.dataset.tone = tone;
}

function paint() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  drawing.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawing.fillStyle = "#dcdcdc";
  drawing.fillRect(0, 0, width, height);

  const run=desk.useRun();
  const scan = run && (state.scan_online || state.status==="sealed") ? state.scan || [] : [];
  const trail = run ? state.trail || [] : [];
  const idle = desk.idleMap(), viewport = desk.view();
  const position = run ? state.position : desk.poseFor(idle?.geometry);
  const points = [...scan, ...trail, ...(position ? [position] : [])];
  const gridSource = run ? gridView : idle;
  const map = $("layer-grid").checked ? gridSource : null;
  if (gridSource) {
    const {origin, width, height, resolution} = gridSource.geometry;
    points.push(origin, [origin[0] + width * resolution, origin[1] + height * resolution]);
  }
  $("empty-map").hidden = points.length > 0;
  const extent = points.reduce((box, [x, y]) => [
    Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y),
  ], [Infinity, Infinity, -Infinity, -Infinity]);
  const middle = $("follow").checked && position ? position
    : points.length ? [(extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2] : [0, 0];
  const px = points.length
    ? viewport.z * Math.max(.01,Math.min(140, (width - 75) / Math.max(4, extent[2] - extent[0]),
      (height - 96) / Math.max(4, extent[3] - extent[1])))
    : 42;
  const center = [middle[0]-viewport.x/px, middle[1]+viewport.y/px];
  const project = ([x, y]) => [width / 2 + (x - center[0]) * px, height / 2 - (y - center[1]) * px];
  transform = points.length ? {center, px, width, height} : null;
  const gridMeters = [0.25, 0.5, 1, 2, 5, 10, 20].find(step => step * px >= 29) || 50;
  const grid = gridMeters * px;
  const [gridX, gridY] = project([0, 0]);
  drawing.strokeStyle = "rgba(72,83,90,0.06)";
  drawing.lineWidth = 1;
  drawing.beginPath();
  for (let x = ((gridX % grid) + grid) % grid; x < width; x += grid) {
    drawing.moveTo(x, 0);
    drawing.lineTo(x, height);
  }
  for (let y = ((gridY % grid) + grid) % grid; y < height; y += grid) {
    drawing.moveTo(0, y);
    drawing.lineTo(width, y);
  }
  drawing.stroke();

  if (map) {
    const {origin, width, height, resolution} = map.geometry;
    const [left, top] = project([origin[0], origin[1] + height * resolution]);
    drawing.imageSmoothingEnabled = false;
    drawing.drawImage(map.image, left, top, width * resolution * px, height * resolution * px);
  }
  if (run && transform) drawQuality(project,px);
  desk.drawLaser(drawing,project,position,$("layer-scan").checked,false,run?scan:null);
  if (trail.length && $("layer-trail").checked) {
    drawing.lineWidth = 2.5;
    drawing.strokeStyle = "#2675c2";
    drawing.lineJoin = "round";
    drawing.beginPath();
    trail.forEach((point, index) => {
      const [x, y] = project(point);
      if (index === 0) drawing.moveTo(x, y);
      else drawing.lineTo(x, y);
    });
    drawing.stroke();
  }
  $("scale").hidden = !transform;
  desk.drawExtras(drawing, transform, project, gridSource, position);
}

function refreshGrid() {
  const run = state.id;
  const geometry = state.grid;
  if (!geometry || gridView?.run !== run) gridView = null;
  if (!geometry) {
    gridRequest = "";
    return;
  }
  const key = run + "/" + geometry.revision;
  if (key === gridRequest || gridView?.key === key) return;
  gridRequest = key;
  const image = new Image();
  image.onload = () => {
    if (state.id !== run || gridRequest !== key) return;
    gridView = {run, key, image:desk.colourMap(image,true), geometry};
    paint();
  };
  image.onerror = () => { if (gridRequest === key) gridRequest = ""; };
  image.src = "/api/mapping/grid/" + key + ".png";
}

function update() {
  updateQuality();
  const {status} = state;
  const active = ["starting", "recording", "stopping"].includes(status);
  const finished = Boolean(state.finished);
  const up = Boolean(token) && !feedError;
  const label = phaseNames[status] || "未知";
  $("start").hidden = active;
  $("start").disabled = !up || action;
  $("stop").hidden = !active;
  $("stop").disabled = action || status === "stopping" || !up;
  $("stop").textContent = state.boxfusion ? "保存并生成拟物体地图" : "保存";
  $("stop").title = "结束扫图并封存本批次";
  $("scan-checkpoint").hidden = !active;
  $("scan-checkpoint").disabled = action || !up || status !== "recording" || !state.grid?.revision;
  $("photo").disabled = action || !up || status !== "recording" || !state.camera_available
    || state.camera_busy || !state.odom_online;
  $("auto").disabled = $("scan-resolution").disabled = active || action;
  updateCaptureControls(active || action);
  $("batch").textContent = state.id ? "批次 " + state.id : "启动后创建独立的雷达与 RGB-D 批次";
  badge($("run-status"), label, status === "recording" || status === "sealed" ? "active" : status === "error" ? "warn" : "");
  badge($("camera-status"), state.camera_available ? "设备已识别" : "未检测到相机",
    state.camera_available ? "active" : "warn");
  // Keep the acquisition error visible in every workspace.
  const warning = actionError || feedError || state.error
    || (status === "recording" && !state.scan_online && state.started && Date.now() / 1000 - state.started > 4 ? "等待底盘激光扫描" : "");
  $("notice").textContent = warning;
  $("notice").hidden = !warning;
  const slam = state.slam || {};
  const frames = slam.scans || 0;
  const tracking = {waiting: "等待激光与里程计", initializing: "正在初始化地图",
    waiting_for_anchor: "正在匹配续扫起点与原地图",
    matched: "激光匹配中", odometry: "匹配质量不足，使用里程计预测", insufficient: "有效激光点不足"};
  $("slam-tracking").textContent = finished ? "批次已结束"
    : frames && active && !state.scan_online ? "激光数据已中断"
    : tracking[slam.tracking] || tracking.waiting;
  $("scans").textContent = (slam.matches || 0) + " / " + frames;
  $("closures").textContent = slam.loop_closures || 0;
  $("distance").firstChild.textContent = Number(state.distance || 0).toFixed(2) + " ";
  $("elapsed").textContent = elapsed(state.started ? (state.finished || Date.now() / 1000) - state.started : 0);
  $("photo-count").textContent = state.photos || 0;
  $("camera-note").textContent = state.camera_error || (state.camera_busy ? "正在保存" : "");
  const imageKey = state.id + "-" + state.photos;
  if (state.preview_available && lastImage !== imageKey) {
    lastImage = imageKey;
    $("camera-image").src = "/api/mapping/preview?v=" + encodeURIComponent(imageKey);
  }
  $("camera-image").hidden = !state.preview_available;
  $("empty-camera").hidden = Boolean(state.preview_available);
  $("image-labels").hidden = !state.preview_available;
  $("downloads").hidden = !state.download_available;
  $("metadata").hidden = !state.photos;
  $("quality-export").hidden = !state.quality || state.quality.log_error;
  $("map-png").hidden = $("map-yaml").hidden = !state.map_saved;
  $("slam-trajectory").hidden = !state.trajectory_saved;
  if (finished) {
    const target = "/api/mapping/files/" + encodeURIComponent(state.id) + "/";
    $("manifest").href = target + "manifest.json";
    $("record").href = target + "rosbridge.jsonl";
    $("metadata").href = target + "metadata.jsonl";
    $("quality-export").href = target + "quality.jsonl";
    $("map-png").href = target + "map.png";
    $("map-yaml").href = target + "map.yaml";
    $("slam-trajectory").href = target + "slam_trajectory.jsonl";
  }
  $("file-status").textContent = state.download_available
    ? (status === "error" ? "部分记录" : "可下载") : finished ? "未封存" : "待封存";
  $("file-note").textContent = finished ? state.path
    : "结束后保存雷达、里程计、坐标变换和图像索引。";
  $("record-stage").dataset.tone = status === "recording" || status === "sealed" ? "active" : "";
  $("record-stage-text").textContent = label;
  $("grid-stage").dataset.tone = frames ? "active" : "";
  $("grid-stage-text").textContent = state.map_saved ? "已保存地图"
    : frames ? (slam.keyframes || 0) + " 个关键帧" : "待录入激光";
  updateBoxFusion();
  refreshGrid();
  paint();
}

function updateBoxFusion() {
  const job = state.boxfusion;
  const batch = state.id || job?.batch_id;
  const complete = job?.status === "completed";
  const messages = {idle: "等待封存批次", queued: "等待服务器处理", running: "正在生成拟物体地图",
    interrupted: "建图任务中断", failed: "拟物体建图失败", completed: "拟物体地图已生成"};
  const title = job?.stage || (job ? messages[job.status] || "待开始" : "生成服务待接入");
  $("boxfusion-stage-text").textContent = title;
  $("boxfusion-stage").dataset.tone = complete || job?.status === "running" ? "active" : "";
  $("boxfusion-status").hidden = !job;
  $("boxfusion-status").textContent = [title, complete ? job.stats.num_objects + " 个拟物体" + (job.sahi_error ? " · SAHI 未完成" : job.candidates!=null ? " · " + job.candidates + " 个 SAHI 候选" : "") : job?.message]
    .filter(Boolean).join(" · ");
  $("boxfusion-view").hidden = !complete || !batch;
  $("boxfusion-result").hidden = !complete || !batch;
  if (complete && batch) $("boxfusion-result").href = "/api/mapping/files/" + batch + "/zmq_scene_graph.json";
  const submit = $("boxfusion-submit");
  submit.textContent = job?.sahi_error ? "重试 SAHI 重搜" : "生成拟物体地图";
  submit.hidden = !job || !batch || !(state.status === "sealed" || !state.id)
    || !(["idle", "interrupted", "failed"].includes(job.status) || job.sahi_error);
  submit.disabled = action || !token;
}

async function refresh() {
  try {
    const result = await fetch("/api/mapping/state", {signal: AbortSignal.timeout(4500), cache: "no-store"});
    if (!result.ok) throw new Error("采集状态不可用");
    state = await result.json();
    token = state.token;
    feedError = "";
  } catch {
    feedError = "建图服务未响应，正在重连";
  }
  update();
  window.dispatchEvent(new Event("mapping-state"));
}

async function send(name, settings) {
  if (action) return;
  action = true;
  actionError = "";
  update();
  try {
    const headers = {"X-Collector-Token": token};
    if (settings) headers["Content-Type"] = "application/json";
    const response = await fetch("/api/mapping/" + name, {
      method: "POST", headers, body: settings ? JSON.stringify(settings) : undefined,
      signal: AbortSignal.timeout(8000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "操作失败");
    if (name === "checkpoint") window.dispatchEvent(new CustomEvent("mapping-open-batch", {detail: result.id}));
  } catch (error) {
    actionError = error.message;
  } finally {
    action = false;
    await refresh();
  }
}

function updateCaptureControls(locked) {
  const automatic = $("auto").checked;
  const timed = state.timed_capture && $("capture-mode").value === "interval";
  $("capture-mode-setting").hidden = !state.timed_capture;
  $("pose-capture-settings").hidden = timed;
  $("interval-capture-settings").hidden = !timed;
  for (const id of ["capture-mode", "step-distance", "step-turn", "capture-interval"]) {
    $(id).disabled = locked || !automatic;
  }
  $("capture-rule").textContent = !automatic ? "点击「拍照」可手动保存一组 RGB-D。" : timed
    ? "到达设定间隔时保存一组 RGB-D，机器人静止时也会拍摄。"
    : "移动或转向达到设定值时保存一组 RGB-D。";
}

function captureSettings() {
  const radius=$("loop-radius");
  if (!radius.reportValidity()) {
    if (!desk.reviewing()) desk.selectTab("setup");
    desk.toast("回环半径须为 0.5–2.5 米，步长 0.05 米"); return null;
  }
  const options = {loop_radius:radius.valueAsNumber, precise:$("precision").value==="dense"};
  if (!$("auto").checked) return {...options, auto_capture: false};
  const mode = state.timed_capture ? $("capture-mode").value : "pose";
  if (mode === "interval") {
    const interval = $("capture-interval");
    return interval.reportValidity()
      ? {...options, auto_capture: true, capture_mode: mode, capture_interval_s: interval.valueAsNumber} : null;
  }
  const distance = $("step-distance");
  const turn = $("step-turn");
  return distance.reportValidity() && turn.reportValidity()
    ? {...options, auto_capture: true, capture_mode: mode, distance_m: distance.valueAsNumber, turn_deg: turn.valueAsNumber}
    : null;
}

for (const id of ["auto", "capture-mode"]) $(id).addEventListener("change", update);
$("start").addEventListener("click", () => {
  const settings = captureSettings();
  if (!settings) { desk.setMode("live");desk.selectTab("setup"); return; }
  desk.reset("live");
  measurement = [];
  send("start", {...settings, resolution: Number($("scan-resolution").value)});
});
$("stop").addEventListener("click", () => send("stop"));
$("boxfusion-submit").addEventListener("click", () => {
  const batch = state.id || state.boxfusion?.batch_id;
  if (batch) send("boxfusion/" + encodeURIComponent(batch));
});
$("scan-checkpoint").addEventListener("click", () => send("checkpoint"));
$("photo").addEventListener("click", () => send("photo"));
for (const id of ["layer-grid", "layer-scan", "layer-trail", "follow", "show-marks"]) $(id).addEventListener("change", paint);
window.addEventListener("DOMContentLoaded",()=>new ResizeObserver(paint).observe(canvas));

async function poll() {
  await refresh();
  window.setTimeout(poll, document.hidden ? 1800 : state.status === "recording" ? 320 : 850);
}
window.addEventListener("DOMContentLoaded",poll);


let qSelection = null, qBatch = "";
function qualityGaps() {
  const q = state.quality;
  return q && q.closures === state.slam?.loop_closures ? q.gaps || [] : [];
}
function updateQuality() {
  const q = state.quality, flags = q?.flags || [], gaps = qualityGaps();
  if (qBatch !== state.id) {
    qBatch = state.id;
    qSelection = null;
  }
  if (!gaps.some(([x,y])=>qSelection?.[0]===x && qSelection?.[1]===y)) qSelection = null;
  $("capture-q").hidden = !state.id || (!state.photos && !state.settings?.auto_capture);
  $("capture-q").dataset.alert = String(flags.length>0 || !!q?.log_error);
  const lag = (state.photos || 0) - (q?.frame || 0);
  $("q-count").textContent = q ? "第 "+q.frame+" 组"+(lag ? " · 待检 "+lag : "") : "等待采样";
  const stat = (key, value, bad) => {
    $(key).textContent = value;
    $(key).classList.toggle("q-warn",bad);
  };
  const percent = n => Number.isFinite(n) ? Math.round(n)+"%" : "—";
  stat("q-focus",({clear:"清晰",blur:"疑似模糊",texture:"弱纹理"})[q?.focus]||"—",flags.includes("blur")||flags.includes("texture"));
  stat("q-overlap",percent(q?.overlap),flags.includes("overlap")||flags.includes("uncertain"));
  stat("q-valid",percent(q?.valid),flags.includes("depth"));
  const notes = {
    error:"质检失败，请核对图像和标定", blur:"请减速或停稳补拍", texture:"纹理少，请带上桌沿或门框",
    depth:"深度不足，换角度避开反光", overlap:"重叠偏低，请补拍中间视角", uncertain:"重叠暂不可估",
    step:"相邻距离 "+q?.step+" m，减小步幅",turn:"转角 "+q?.turn+"°，请慢转", pose:"位姿未对齐，暂停标记"
  };
  const hints=flags.map(f=>notes[f]).filter(Boolean);
  if(q?.log_error) hints.push("质检记录写入失败");
  $("q-advice").textContent = hints.join(" · ") || (!q ? "保存后自动检查，原图全部保留" :
    q.frame===1 ? "首组已检查，下一组开始计算重叠" : "画面质量正常");
  $("q-gaps").textContent = !q?.mapped || q.closures!==state.slam?.loop_closures ? "等待定位" :
    q.mapped<3 ? "估算覆盖中" : gaps.length ? "疑似漏扫 "+(gaps.length===24?"≥":"")+gaps.length+" 处" : "附近未见缺口";
  $("q-next").disabled = !gaps.length || !transform;
}
function drawQuality(project,px) {
  if (!$("q-layer").checked || $("capture-q").hidden) return;
  drawing.save();
  for(const point of qualityGaps()) {
    const [x,y] = project(point), chosen = qSelection?.[0]===point[0] && qSelection?.[1]===point[1];
    const radius = Math.max(9,Math.min(23,px*.34));
    drawing.fillStyle=chosen?"#e27410":"#ffb73545";
    drawing.strokeStyle=chosen?"#994000":"#c96400";
    drawing.lineWidth=chosen?2.5:1.5;
    drawing.setLineDash(chosen?[]:[4,2]);
    drawing.beginPath();drawing.arc(x,y,radius,0,2*Math.PI);drawing.fill();drawing.stroke();
    drawing.fillStyle=chosen?"#fff":"#9e4400";drawing.textAlign="center";
    drawing.font="bold 13px sans-serif";drawing.fillText("?",x,y+4);
  }
  drawing.restore();
}
$("q-next").onclick=()=>{
  const list=qualityGaps();
  if(!list.length) return;
  $("q-layer").checked=true;
  const i=list.findIndex(p=>p[0]===qSelection?.[0] && p[1]===qSelection?.[1]);
  qSelection=list[(i+1)%list.length];desk.centreOn(qSelection);paint();
};
$("q-layer").onchange=paint;
$("q-toggle").onclick=()=>{
  const closed=$("q-body").hidden=!$("q-body").hidden;
  $("q-toggle").setAttribute("aria-expanded", String(!closed));
  $("q-arrow").textContent=closed?"⌄":"⌃";
};
