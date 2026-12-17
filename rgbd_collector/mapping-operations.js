"use strict";

(() => {
  const catalog = $("chassis-catalog"), diagnostics = $("workbench-diagnostics");
  const mapSelect = $("catalog-map-select"), floorSelect = $("catalog-floor-select");
  let maps = [], chassis = null, pageVisible = false, busy = false, timer, listed = false;
  let stopBusy = false;
  let lastDiagnostics = "";

  function controls() {
    const ready = !busy && listed && chassis?.online && !chassis.active
      && !["starting", "recording", "stopping", "paused"].includes(state.status);
    $("catalog-copy").disabled = !ready;
    $("catalog-switch").disabled = !ready || !mapSelect.value || !floorSelect.value
      || (mapSelect.value === catalog.dataset.currentName && floorSelect.value === catalog.dataset.currentFloor);
    const soft = chassis?.status?.soft_estop_state;
    $("workbench-soft-stop").disabled = stopBusy || !chassis?.online || soft !== false;
    $("workbench-release-stop").disabled = stopBusy || !chassis?.online || chassis.active
      || soft !== true || chassis.status.hard_estop_state !== false;
  }

  function floors(preferred) {
    const choices = maps.find(row => row.name === mapSelect.value)?.floors || [];
    floorSelect.replaceChildren(...choices.map(value => new Option(value + " 层", value)));
    if (choices.some(value => String(value) === preferred)) floorSelect.value = preferred;
    controls();
  }

  window.addEventListener("mapping-catalog", ({detail}) => {
    listed = true; maps = detail.maps;
    catalog.dataset.currentName = detail.current.map_name || "";
    catalog.dataset.currentFloor = detail.current.floor ?? "";
    mapSelect.replaceChildren(...maps.map(row => new Option(row.name, row.name)));
    if (maps.some(row => row.name === detail.current.map_name)) mapSelect.value = detail.current.map_name;
    floors(catalog.dataset.currentFloor);
  });
  mapSelect.addEventListener("change", () => floors(mapSelect.value === catalog.dataset.currentName ? catalog.dataset.currentFloor : ""));
  floorSelect.addEventListener("change", controls);
  window.addEventListener("mapping-state", controls);
  window.addEventListener("mapping-chassis-state", ({detail}) => { chassis = detail; controls(); });

  async function invoke(operation, command) {
    if (busy) return;
    const status = $("catalog-operation");
    busy = true; controls();
    status.dataset.error = "false"; status.textContent = "正在读取底盘…";
    try {
      const response = await fetch("/api/mapping/catalog/" + operation, {
        method: "POST", headers: {"X-Collector-Token": token, "Content-Type": "application/json"},
        body: JSON.stringify(command), signal: AbortSignal.timeout(30000),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
      if (operation === "copy") {
        window.dispatchEvent(new CustomEvent("mapping-open-batch", {detail: data.id}));
        desk.setMode("library");
        status.textContent = "已在封存地图中打开底盘图";
      } else {
        $("catalog-refresh").click();
        status.textContent = "已切换到 " + data.map_name + " · " + data.floor + " 层";
      }
    } catch (error) {
      status.dataset.error = "true";
      status.textContent = error.message || "底盘操作失败";
    } finally { busy = false; controls(); }
  }

  $("catalog-copy").addEventListener("click", () => invoke("copy", {}));
  $("catalog-switch").addEventListener("click", () => {
    const name = mapSelect.value, floor = Number(floorSelect.value);
    if (confirm("将底盘当前地图切换到 " + name + " · " + floor + " 层？")) invoke("switch", {name, floor});
  });

  async function softStop(active) {
    if (stopBusy || !confirm(active ? "触发底盘软急停？" : "确认机器人停稳，解除底盘软急停？")) return;
    const message = $("workbench-stop-result");
    stopBusy = true; controls();
    try {
      const response = await fetch("/api/mapping/chassis/soft-stop", {
        method: "POST", headers: {"X-Collector-Token": token, "Content-Type": "application/json"},
        body: JSON.stringify({active}), signal: AbortSignal.timeout(10000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      message.textContent = result.active ? "底盘已确认软急停" : "底盘已确认软急停解除";
    } catch (error) { message.textContent = error.message || "未确认软急停状态"; }
    finally { stopBusy = false; controls(); }
  }
  $("workbench-soft-stop").addEventListener("click", () => softStop(true));
  $("workbench-release-stop").addEventListener("click", () => softStop(false));

  const vendor = ["localhost", "127.0.0.1"].includes(location.hostname) ? "127.0.0.1" : "192.168.10.10";
  const tools = [["原厂配置", "robot-user-configuration.html"], ["电机诊断", "robot-sensor-status.html"],
    ["一键部署检测", "deployment/#/deployment"], ["更新与自诊断", "robot-update-diagnosis.html"]];
  for (const [title, path] of tools) {
    const anchor = document.createElement("a");
    anchor.href = "http://" + vendor + ":9001/" + path;
    anchor.target = "_blank"; anchor.rel = "noopener"; anchor.textContent = title;
    $("vendor-maintenance").append(anchor);
  }

  const powerLabels = {battery_voltage: ["电池电压", "V"], battery_current: ["电池电流", "A"],
    charge_voltage: ["充电电压", "V"], host_current: ["主机电流", "A"], motor_current: ["电机板电流", "A"],
    head_current: ["上位机电流", "A"], other_current: ["其他电流", "A"],
    io_charge_state: ["充电 IO", ""], float_charge_protect_is_on: ["防浮充生效", ""]};
  const statusLabels = {soft_estop_state: "软急停", hard_estop_state: "硬急停",
    current_floor: "当前楼层", target_floor: "目标楼层", move_target: "目标点", move_retry_times: "移动重试",
    chargepile_id: "充电桩 ID", error_code: "底盘故障码"};

  function display(telemetry) {
    if (!diagnostics.open) return;
    const list = [];
    const format = (value, unit = "") => typeof value === "boolean" ? (value ? "是" : "否")
      : [typeof value === "number" ? Number(value.toFixed(3)) : value, unit].join(" ").trim();
    for (const [key, label] of Object.entries(statusLabels)) {
      const value = chassis?.status?.[key];
      if (value != null && value !== "") list.push([label, format(value)]);
    }
    const speeds = telemetry.velocity;
    if (speeds) list.push(["实际线速度", format(speeds.linear, "m/s")], ["实际角速度", format(speeds.angular, "rad/s")]);
    for (const [key, [label, unit]] of Object.entries(powerLabels)) {
      const value = telemetry.power?.[key];
      if (value != null) list.push([label, format(value, unit)]);
    }
    const signature = JSON.stringify(list);
    if (signature !== lastDiagnostics) {
      const elements = list.flatMap(([label, value]) => {
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = label; dd.textContent = value;
        return [dt, dd];
      });
      $("workbench-readings").replaceChildren(...elements);
      lastDiagnostics = signature;
    }
    const ranges = [telemetry.ultrasonic, telemetry.ultrasonic_ex].filter(Boolean).flat();
    $("workbench-sensors").textContent = ranges.length ? "超声原始数据 " + ranges.join(" · ")
      : (list.length ? "当前无超声数据" : "正在等待底盘状态");
  }

  async function read() {
    if (document.hidden || (!diagnostics.open && !pageVisible && desk.useRun())) {
      timer = setTimeout(read, 1000);
      return;
    }
    let telemetry = {}, map = {};
    try {
      const response = await fetch("/api/mapping/telemetry", {cache: "no-store", signal: AbortSignal.timeout(3500)});
      if (response.ok) ({telemetry, map} = await response.json());
    } catch { /* Missing telemetry is cleared below. */ }
    display(telemetry);
    window.dispatchEvent(new CustomEvent("mapping-overlays", {detail: {telemetry,
      chassis: {...map, online: chassis?.online, move: chassis?.status?.move_status}}}));
    clearTimeout(timer);
    timer = setTimeout(read, document.body.dataset.mode==="localize" ? 350 : 650);
  }
  new IntersectionObserver(([entry]) => { pageVisible = entry.isIntersecting; }).observe($("review-map"));
  read();
})();
