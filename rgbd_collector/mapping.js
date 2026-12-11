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
let zoom = 1;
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
  drawing.fillStyle = "#101e1d";
  drawing.fillRect(0, 0, width, height);

  const scan = state.scan || [];
  const trail = state.trail || [];
  const position = state.position;
  const points = [...scan, ...trail, ...(position ? [position] : [])];
  const map = $("layer-grid").checked ? gridView : null;
  if (map) {
    const {origin, width, height, resolution} = map.geometry;
    points.push(origin, [origin[0] + width * resolution, origin[1] + height * resolution]);
  }
  $("empty-map").hidden = points.length > 0;
  const extent = points.reduce((box, [x, y]) => [
    Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y),
  ], [Infinity, Infinity, -Infinity, -Infinity]);
  const center = $("follow").checked && position ? position
    : points.length ? [(extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2] : [0, 0];
  const px = points.length
    ? zoom * Math.min(110, (width - 55) / Math.max(4, extent[2] - extent[0]),
      (height - 70) / Math.max(4, extent[3] - extent[1]))
    : 42;
  const project = ([x, y]) => [width / 2 + (x - center[0]) * px, height / 2 - (y - center[1]) * px];
  transform = points.length ? {center, px, width, height} : null;
  const gridMeters = [0.25, 0.5, 1, 2, 5, 10, 20].find(step => step * px >= 29) || 50;
  const grid = gridMeters * px;
  const [gridX, gridY] = project([0, 0]);
  drawing.strokeStyle = "#253d37";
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
  drawing.fillStyle = "#86d7c1";
  for (const point of $("layer-scan").checked ? scan : []) {
    const [x, y] = project(point);
    drawing.fillRect(x, y, 2.2, 2.2);
  }
  if (trail.length && $("layer-trail").checked) {
    drawing.lineWidth = 2.5;
    drawing.strokeStyle = "#42aaff";
    drawing.lineJoin = "round";
    drawing.beginPath();
    trail.forEach((point, index) => {
      const [x, y] = project(point);
      if (index === 0) drawing.moveTo(x, y);
      else drawing.lineTo(x, y);
    });
    drawing.stroke();
  }
  if (position) {
    const [x, y] = project(position);
    drawing.save();
    drawing.translate(x, y);
    drawing.rotate(-position[2]);
    drawing.beginPath();
    drawing.moveTo(12, 0);
    drawing.lineTo(-7, -7);
    drawing.lineTo(-5, 0);
    drawing.lineTo(-7, 7);
    drawing.closePath();
    drawing.fillStyle = "#f5bf73";
    drawing.fill();
    drawing.restore();
  }
  if (measurement.length) {
    const [a, ...segments] = measurement.map(project);
    drawing.strokeStyle = "#ffc987";
    drawing.fillStyle = "#ffc987";
    drawing.lineWidth = 2;
    drawing.beginPath();
    drawing.moveTo(...a);
    for (const point of segments) drawing.lineTo(...point);
    drawing.stroke();
    for (const [x, y] of [a, ...segments]) {
      drawing.beginPath();
      drawing.arc(x, y, 4, 0, Math.PI * 2);
      drawing.fill();
    }
  }
  $("scale").hidden = points.length === 0;
  $("scale").textContent = gridMeters + " m";
  $("scale").style.width = Math.min(160, grid) + "px";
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
    gridView = {run, key, image, geometry};
    paint();
  };
  image.onerror = () => { if (gridRequest === key) gridRequest = ""; };
  image.src = "/api/mapping/grid/" + key + ".png";
}

function update() {
  const {status} = state;
  const active = ["starting", "recording", "stopping"].includes(status);
  const finished = Boolean(state.finished);
  const up = Boolean(token) && !feedError;
  const label = phaseNames[status] || "未知";
  $("start").hidden = active;
  $("start").disabled = !up || action;
  $("stop").hidden = !active;
  $("stop").disabled = action || status === "stopping" || !up;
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
  $("map-png").hidden = $("map-yaml").hidden = !state.map_saved;
  $("slam-trajectory").hidden = !state.trajectory_saved;
  if (finished) {
    const target = "/api/mapping/files/" + encodeURIComponent(state.id) + "/";
    $("manifest").href = target + "manifest.json";
    $("record").href = target + "rosbridge.jsonl";
    $("metadata").href = target + "metadata.jsonl";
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
  refreshGrid();
  paint();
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
  if (!$("auto").checked) return {auto_capture: false};
  const mode = state.timed_capture ? $("capture-mode").value : "pose";
  if (mode === "interval") {
    const interval = $("capture-interval");
    return interval.reportValidity()
      ? {auto_capture: true, capture_mode: mode, capture_interval_s: interval.valueAsNumber} : null;
  }
  const distance = $("step-distance");
  const turn = $("step-turn");
  return distance.reportValidity() && turn.reportValidity()
    ? {auto_capture: true, capture_mode: mode, distance_m: distance.valueAsNumber, turn_deg: turn.valueAsNumber}
    : null;
}

for (const id of ["auto", "capture-mode"]) $(id).addEventListener("change", update);
$("start").addEventListener("click", () => {
  const settings = captureSettings();
  if (!settings) return;
  zoom = 1;
  measurement = [];
  send("start", {...settings, resolution: Number($("scan-resolution").value)});
});
$("stop").addEventListener("click", () => send("stop"));
$("scan-checkpoint").addEventListener("click", () => send("checkpoint"));
$("photo").addEventListener("click", () => send("photo"));
$("zoom-in").addEventListener("click", () => { zoom = Math.min(zoom * 1.3, 6); paint(); });
$("zoom-out").addEventListener("click", () => { zoom = Math.max(zoom / 1.3, .3); paint(); });
$("zoom-reset").addEventListener("click", () => { zoom = 1; paint(); });
for (const id of ["layer-grid", "layer-scan", "layer-trail", "follow"]) $(id).addEventListener("change", paint);
$("measure").addEventListener("click", () => {
  measuring = !measuring;
  measurement = [];
  $("measure").setAttribute("aria-pressed", String(measuring));
  canvas.parentElement.dataset.measure = String(measuring);
  $("measure-reset").hidden = !measuring;
  $("measure-value").textContent = measuring ? "在地图上依次选点" : "";
  paint();
});
$("measure-reset").addEventListener("click", () => {
  measurement = [];
  $("measure-value").textContent = "在地图上依次选点";
  paint();
});
canvas.addEventListener("click", event => {
  if (!measuring || !transform) return;
  const {center, px, width, height} = transform;
  if (measurement.length >= 128) return;
  measurement.push([center[0] + (event.offsetX - width / 2) / px,
    center[1] - (event.offsetY - height / 2) / px]);
  let total = 0, segment = 0;
  for (let i = 1; i < measurement.length; i++) {
    segment = Math.hypot(measurement[i][0] - measurement[i - 1][0], measurement[i][1] - measurement[i - 1][1]);
    total += segment;
  }
  $("measure-value").textContent = measurement.length > 1
    ? "末段 " + segment.toFixed(2) + " m · 累计 " + total.toFixed(2) + " m" : "选择第二点";
  paint();
});
new ResizeObserver(paint).observe(canvas);

async function poll() {
  await refresh();
  window.setTimeout(poll, 700);
}
poll();

