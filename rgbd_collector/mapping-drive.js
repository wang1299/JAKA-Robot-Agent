"use strict";

(() => {
  const keys = [...document.querySelectorAll("[data-direction]")];
  const directions = {w:"w", a:"a", s:"s", d:"d", i:"w", j:"a", k:"s", l:"d", ArrowUp:"w", ArrowLeft:"a", ArrowDown:"s", ArrowRight:"d"};
  const pressed = new Set();
  let chassis = {};
  let lease = "";
  let sequence = 0;
  let newestReply = -1;
  let inflight = 0;
  let neutralInFlight = 0;
  let lastSent = 0;
  let lastConfirmation = 0;
  let held = null;
  let pause = null;
  let ending = null;
  let working = false;
  let statusMessage = "";
  let failed = false;
  const normal = "按住 WASD 或 IJKL，可组合转向，松键停车。";
  const stopLink = "/api/mapping/drive/stop";

  function display() {
    const data = chassis.status || {};
    const online = Boolean(chassis.online);
    const armed = Boolean(lease);
    const stopped = data.estop_state === true || data.estop_state === 1 ||
      data.estop_state === "true" || data.estop_state === "1";
    const estopKnown = stopped || [false, 0, "false", "0"].includes(data.estop_state);
    badge($("drive-link"), chassis.link_stale ? "连接波动" : online ? "底盘在线" : "底盘离线",
      online ? "active" : "warn");
    $("drive-power").textContent = typeof data.power_percent === "number" ? data.power_percent + "%" : "—";
    const motion = {idle:"空闲", stopped:"已停车", running:"移动中", moving:"移动中", succeeded:"已到达",
      canceled:"已取消", cancelled:"已取消", failed:"未成功"};
    $("drive-motion").textContent = motion[data.running_status] || motion[data.move_status] || "—";
    $("drive-estop").textContent = estopKnown ? (stopped ? "已触发" : "正常") : "未知";
    $("drive-start").hidden = armed;
    $("drive-start").disabled = !online || working || !!ending || !token || stopped || !estopKnown || Boolean(chassis.active);
    $("drive-end").hidden = !armed;
    $("drive-neutral").disabled = !armed;
    $("drive-profile").disabled = armed || working;
    $("drive-custom").hidden = $("drive-profile").value !== "custom";
    $("drive-linear").disabled = $("drive-angular").disabled = armed || working;
    for (const button of keys) {
      button.disabled = !armed || !!pause;
      button.dataset.held = held?.direction.includes(button.dataset.direction) ? "true" : "false";
    }
    const hint = statusMessage || chassis.message ||
      (armed ? "松开方向键停车" : chassis.active ? "控制权已被一个窗口占用" : normal);
    $("drive-hint").textContent = hint;
    $("drive-hint").dataset.error = (failed || Boolean(chassis.message)) ? "true" : "false";
  }

  function post(url, data, keepalive = false, timeout = 750) {
    return fetch(url, {
      method: "POST",
      headers: {"X-Collector-Token": token, "Content-Type": "application/json"},
      body: JSON.stringify(data), signal: AbortSignal.timeout(timeout), keepalive,
    }).then(async response => {
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "底盘控制请求失败");
      return result;
    });
  }

  function dropLease(message = "", error = false) {
    lease = "";
    held = null;
    pause = null;
    pressed.clear();
    statusMessage = message;
    failed = error;
    display();
  }

  function end(keepalive = false, reason = "") {
    if (!lease) return;
    const current = lease;
    const action = {started: performance.now()};
    ending = action;
    dropLease(reason || "正在结束控制，等待底盘停车确认。", Boolean(reason));
    post(stopLink, {token: current}, keepalive, 2750).then(() => {
      if (ending !== action) return;
      statusMessage = "结束请求已送达，等待底盘停车确认。";
      display();
    }).catch(() => {
      if (ending !== action) return;
      statusMessage = "暂未收到结束回执，正在核对停车状态。";
      failed = true;
      display();
    });
  }

  function pauseMotion() {
    if (!lease || pause) return;
    pause = {started: performance.now(), firstSequence: sequence, acknowledged: null};
    held = null;
    pressed.clear();
    statusMessage = "遥控回执延迟，正在确认停车。";
    send("", true);
    display();
  }

  function send(direction, urgent = false) {
    if (!lease || (inflight >= 2 && (direction || !urgent))) return;
    const current = lease;
    const id = sequence++;
    lastSent = performance.now();
    inflight++;
    if (!direction) neutralInFlight++;
    post("/api/mapping/drive/command", {token: current, sequence: id, direction}, urgent && !direction)
      .then(result => {
        if (current !== lease || id < newestReply) return;
        newestReply = id;
        lastConfirmation = performance.now();
        if (!result.active) {
          dropLease(result.message || "控制会话已失效。", Boolean(result.message));
        } else if (result.needs_neutral && held) {
          pauseMotion();
        } else if (!direction && !result.needs_neutral && pause
            && id >= pause.firstSequence && pause.acknowledged === null) {
          pause.acknowledged = performance.now();
          statusMessage = "停车指令已送达，等待底盘停车确认。";
          display();
        }
      })
      .catch(() => {
        if (current !== lease || id < newestReply) return;
        if (urgent && !direction && !held) pauseMotion();
      })
      .finally(() => {
        inflight--;
        if (!direction) neutralInFlight--;
      });
  }

  function setHeld(input) {
    if (!lease || pause) return;
    if (!input || input.kind === "pointer") pressed.clear();
    if (input && !held) lastConfirmation = performance.now();
    const changed = held?.direction !== input?.direction;
    held = input;
    statusMessage = "";
    if (changed || !input) send(input?.direction || "", true);
    display();
  }

  function updateKeyboard() {
    const active = new Set([...pressed].map(key => directions[key]));
    const linear = active.has("w") === active.has("s") ? "" : active.has("w") ? "w" : "s";
    const turn = active.has("a") === active.has("d") ? "" : active.has("a") ? "a" : "d";
    const direction = linear + turn;
    if (direction) {
      setHeld({kind: "key", direction});
    } else if (held?.kind === "key") {
      held = null;
      send("", true);
      display();
    }
  }

  $("drive-profile").addEventListener("change", display);
  $("drive-start").addEventListener("click", async () => {
    if (lease || working || ending || !token) return;
    const settings = {mode: $("drive-profile").value};
    if (settings.mode === "custom") {
      if (!$("drive-linear").reportValidity() || !$("drive-angular").reportValidity()) return;
      settings.limits = [$("drive-linear").valueAsNumber, $("drive-angular").valueAsNumber];
    }
    working = true;
    statusMessage = "";
    failed = false;
    display();
    try {
      const response = await fetch("/api/mapping/drive/start", {
        method: "POST", headers: {"X-Collector-Token": token, "Content-Type": "application/json"},
        body: JSON.stringify(settings), signal: AbortSignal.timeout(6500),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "未能启用底盘控制");
      lease = result.control_token;
      sequence = 0;
      newestReply = -1;
      lastConfirmation = performance.now();
      chassis.active = true;
      chassis.message = "";
      send("", true);
    } catch (error) {
      statusMessage = error.message;
      failed = true;
    } finally {
      working = false;
      display();
    }
  });
  $("drive-end").addEventListener("click", () => end());
  $("drive-neutral").addEventListener("click", () => setHeld(null));

  for (const button of keys) {
    button.addEventListener("pointerdown", event => {
      if (event.button !== 0 || !lease) return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      setHeld({kind: "pointer", pointerId: event.pointerId, direction: button.dataset.direction});
    });
    for (const eventName of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(eventName, event => {
        if (held?.kind === "pointer" && held.pointerId === event.pointerId) setHeld(null);
      });
    }
  }

  window.addEventListener("keydown", event => {
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    if (!lease || pause || held?.kind === "pointer" || !Object.hasOwn(directions, key) || event.altKey || event.ctrlKey || event.metaKey
        || event.target.closest("input, textarea, select, [contenteditable=true]")) return;
    event.preventDefault();
    if (!event.repeat) {
      pressed.add(key);
      updateKeyboard();
    }
  });
  window.addEventListener("keyup", event => {
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    if (pressed.delete(key)) {
      event.preventDefault();
      updateKeyboard();
    }
  });
  window.addEventListener("blur", () => { if (held || pressed.size) setHeld(null); });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (held || pressed.size)) setHeld(null);
  });
  window.addEventListener("pagehide", () => end(true));

  window.setInterval(() => {
    if (!lease) return;
    const now = performance.now();
    if (pause) {
      if (now - pause.started > (pause.acknowledged === null ? 1500 : 2800)) {
        end(true, "暂未确认停车，正在结束控制。");
      } else if (pause.acknowledged === null && !neutralInFlight && now - lastSent >= 125) {
        send("", true);
      }
      return;
    }
    if (held && now - lastConfirmation > 430) {
      pauseMotion();
      return;
    }
    const due = held ? 85 : 950;
    if (performance.now() - lastSent >= due) send(held?.direction || "");
  }, 35);

  function chassisReportsIdle() {
    return chassis.online && !chassis.link_stale
      && ["idle", "stopped"].includes(chassis.status?.running_status)
      && ["idle", "stopped", "succeeded", "canceled", "cancelled", "failed"].includes(chassis.status?.move_status);
  }

  async function pollChassis() {
    const activeLease = lease;
    const started = performance.now();
    try {
      const response = await fetch("/api/mapping/chassis", {signal: AbortSignal.timeout(1400), cache: "no-store"});
      if (!response.ok) throw new Error("底盘状态不可用");
      chassis = await response.json();
      if (ending && started >= ending.started && !chassis.active && chassisReportsIdle()) {
        ending = null;
        statusMessage = chassis.message || "控制已结束，底盘状态显示空闲。";
        failed = Boolean(chassis.message);
      }
      if (pause && pause.acknowledged !== null && started >= pause.acknowledged
          && chassis.active && chassisReportsIdle()) {
        pause = null;
        statusMessage = "底盘状态显示空闲。确认停稳后，松开方向键再重新按住。";
      }
      if (activeLease && activeLease === lease && !chassis.link_stale && !chassis.active) {
        dropLease(chassis.message || "控制会话已结束。", Boolean(chassis.message));
      } else if (activeLease && activeLease === lease && !chassis.link_stale && !chassis.online) {
        end();
      }
    } catch {
      chassis = {link_stale: true, message: "暂时无法刷新底盘状态"};
    }
    if (ending && performance.now() - ending.started > 3200) {
      statusMessage = "尚未确认底盘停车，请现场核实停稳。";
      failed = true;
    }
    window.dispatchEvent(new CustomEvent("mapping-chassis-state", {detail: chassis}));
    display();
    window.setTimeout(pollChassis, ending || pause ? 250 : 850);
  }

  function setList(id, lines) {
    $(id).replaceChildren(...lines.map(text => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }));
  }

  async function loadCatalog() {
    $("catalog-refresh").disabled = true;
    $("catalog-state").textContent = "正在读取…";
    try {
      const response = await fetch("/api/mapping/catalog", {signal: AbortSignal.timeout(4500)});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "无法读取地图目录");
      $("catalog-state").textContent = data.maps.length + " 张地图 · " + data.markers.length + " 个点位";
      $("catalog-map").textContent = "当前地图 " + (data.current.map_name || "—")
        + " / 楼层 " + (data.current.floor ?? "—");
      setList("catalog-maps", data.maps.map(row => row.name + " · 楼层 " + row.floors.join("、")));
      setList("catalog-markers", data.markers.map(row => row.name + " · " + (row.floor ?? "—") + " 层"
        + (Number.isFinite(row.x) && Number.isFinite(row.y) ? " · (" + row.x.toFixed(2)
          + ", " + row.y.toFixed(2) + ")" : "")));
      window.dispatchEvent(new CustomEvent("mapping-catalog", {detail: data}));
    } catch (error) {
      $("catalog-state").textContent = error.message;
    } finally {
      $("catalog-refresh").disabled = false;
    }
  }

  $("chassis-catalog").addEventListener("toggle", event => {
    if (event.currentTarget.open) loadCatalog();
  });
  $("catalog-refresh").addEventListener("click", loadCatalog);
  pollChassis();
})();

