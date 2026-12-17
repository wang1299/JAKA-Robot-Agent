"use strict";

function makeMapAnnotations({redraw, target}) {
  const colors = {point: "#096baf", wall: "#c53939", zone: "#a36b0a", route: "#6d45b4"};
  const labels = {
    point: [["normal", "普通点位"], ["charge", "充电点"], ["lift_out", "电梯外"], ["lift_in", "电梯内"],
      ["lift_wait", "候梯点"], ["door", "门禁点"], ["slow", "减速点"]],
    wall: [["wall", "禁行线"]],
    zone: [["slow", "减速区"], ["keepout", "禁止进入"], ["slope", "坡道"], ["drop", "跌落风险"],
      ["lift", "电梯范围"], ["note", "一般区域"]],
    route: [["two_way", "双向"], ["one_way", "单向"]],
  };
  const minVertices = {point: 1, wall: 2, zone: 3, route: 2};
  let batch, data, draft = [], selected = "", editing = false, locked = false, busy = false, loadId = 0;
  let insertBefore = false;
  const kind = () => $("annotation-kind").value;
  const item = () => data?.items.find(row => row.id === selected);
  const feedback = (text = "", error = false) => {
    $("annotation-status").textContent = text;
    $("annotation-status").dataset.error = String(error);
  };

  function fields(row) {
    selected = row?.id || "";
    $("annotation-name").value = row?.name || "";
    $("annotation-note").value = row?.note || "";
    $("annotation-type").replaceChildren(...labels[kind()].map(([value, label]) => new Option(label, value)));
    if (row) $("annotation-type").value = row.subtype;
    $("annotation-yaw").value = ((row?.yaw || 0) * 180 / Math.PI).toFixed(1);
    $("annotation-ratio").value = (row?.ratio || .60) * 100;
    draft = row?.vertices.map(pair => [...pair]) || [];
    $("annotation-vertices").value = "";
    insertBefore = false;
    update();
  }

  function update() {
    $("review-annotation-panel").hidden = !editing;
    const next = $("annotation-vertices").value;
    $("annotation-vertices").replaceChildren(new Option(kind() === "point" ? "在图中选位置" : "追加顶点", ""),
      ...draft.map(([x, y], i) => new Option((i + 1) + " · " + x.toFixed(2) + ", " + y.toFixed(2), String(i))));
    if (next !== "" && Number(next) < draft.length) $("annotation-vertices").value = next;
    $("annotation-list").replaceChildren(new Option("新建", ""),
      ...(data?.items || []).filter(row => row.kind === kind()).map(row => new Option(row.name, row.id)));
    $("annotation-list").value = selected;
    $("annotation-yaw-field").hidden = kind() !== "point";
    $("annotation-ratio-field").hidden = kind() !== "zone" || $("annotation-type").value !== "slow";
    const row = item();
    const disabled = locked || busy || !data;
    const current = batch?.publication?.revision === batch?.revision;
    const subtype = $("annotation-type").value;
    const supported = kind() === "wall" || kind() === "route" || (kind() === "point" && subtype === "normal")
      || (kind() === "zone" && subtype === "slow");
    $("annotation-save").textContent = row ? "更新" : {point:"添加点位",wall:"添加线",zone:"添加区域",route:"添加路径"}[kind()];
    $("annotation-save").disabled = disabled || draft.length < minVertices[kind()];
    $("mark-duplicate").disabled = disabled || !row;
    $("annotation-delete").disabled = disabled || !row || !!row.native;
    $("annotation-target").hidden = kind() !== "point";
    $("annotation-target").disabled = disabled || !draft.length || !batch?.localized;
    $("annotation-publish").disabled = disabled || !row || !current || !supported;
    $("annotation-unpublish").disabled = disabled || !row?.native || !batch?.publication;
    $("annotation-remove-vertex").disabled = disabled || $("annotation-vertices").value === "";
    $("annotation-insert-vertex").disabled = disabled || kind() === "point" || $("annotation-vertices").value === "";
    $("annotation-insert-vertex").setAttribute("aria-pressed", String(insertBefore));
  }

  function renderPublication() {
    const state = item()?.native;
    feedback(state ? (state.dirty ? "底盘上是上一版。保存后可重新发布。" : "已发布到 " + state.map_name + " · " + state.floor + " 层。")
      : "标注保存在当前批次。普通点、禁行线、减速区和路径可发布到底盘。");
  }

  function showBatch(next) {
    const changed = batch?.id !== next?.id;
    batch = next;
    if (!next) { loadId++;data=null;fields();update();return; }
    if (!changed) { update(); return; }
    data = null;
    fields();
    const requestId = ++loadId;
    fetch("/api/mapping/archive/" + next.id + "/annotations", {cache: "no-store", signal: AbortSignal.timeout(6000)})
      .then(async response => {
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        if (requestId !== loadId) return;
        data = result;
        update();
        renderPublication();
        redraw();
      })
      .catch(error => { if (requestId === loadId) feedback(error.message || "无法读取标注", true); });
  }

  function draw(ctx, project, showLayers) {
    const entries = (showLayers ? data?.items || [] : []).filter(row => !editing || row.id !== selected);
    const rows = editing && draft.length ? entries.concat([{kind: kind(), vertices: draft, name: $("annotation-name").value,
      yaw: $("annotation-yaw").valueAsNumber * Math.PI / 180, draft: true}]) : entries;
    for (const row of rows) {
      const vertices = row.vertices.map(project);
      if (!vertices.length) continue;
      const [x, y] = vertices[0], color = colors[row.kind];
      ctx.save();
      ctx.lineWidth = row.draft ? 3 : 2;
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.beginPath();
      if (row.kind === "point") {
        ctx.arc(x, y, row.draft ? 6 : 4, 0, Math.PI * 2);
        ctx.fill();
        if (Number.isFinite(row.yaw)) {
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x + Math.cos(row.yaw) * 15, y - Math.sin(row.yaw) * 15);
          ctx.stroke();
        }
      } else {
        vertices.forEach(([px, py], i) => i ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
        if (row.kind === "zone" && vertices.length >= 3) {
          ctx.closePath();
          ctx.globalAlpha = .18;
          ctx.fill();
          ctx.globalAlpha = 1;
        }
        ctx.stroke();
        for (const [index, [px, py]] of vertices.entries()) {
          ctx.beginPath();
          const active = row.draft && $("annotation-vertices").value === String(index);
          ctx.arc(px, py, active ? 6 : row.draft ? 3.5 : 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if (row.name) {
        ctx.font = "12px sans-serif";
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 3.5;
        ctx.strokeText(row.name, x + 8, y - 8);
        ctx.fillText(row.name, x + 8, y - 8);
      }
      ctx.restore();
    }
  }

  function place(position) {
    if (locked || busy || !data) return;
    const value = $("annotation-vertices").value;
    if (kind() === "point") draft = [position];
    else if (value === "") {
      if (draft.length >= 96) { feedback("一条标注最多 96 个顶点", true); return; }
      draft.push(position);
    } else if (insertBefore) {
      if (draft.length >= 96) { feedback("一条标注最多 96 个顶点", true); return; }
      draft.splice(Number(value), 0, position);
      insertBefore = false;
    } else draft[Number(value)] = position;
    update();
    redraw();
  }

  async function change(operation) {
    if (!batch || busy || !data || locked) return;
    const row = item();
    const currentId = batch.id;
    const settings = {id: row?.id || null, operation, revision: data.revision};
    if (operation === "save") {
      for (const id of ["annotation-name", ...(kind() === "point" ? ["annotation-yaw"] : []),
        ...(kind() === "zone" && $("annotation-type").value === "slow" ? ["annotation-ratio"] : [])])
        if (!$(id).reportValidity()) return;
      settings.item = {name: $("annotation-name").value, kind: kind(), subtype: $("annotation-type").value,
        note: $("annotation-note").value, vertices: draft, yaw: $("annotation-yaw").valueAsNumber * Math.PI / 180,
        ratio: $("annotation-ratio").valueAsNumber / 100};
    } else if (!row) return;
    if (operation === "publish" && !confirm("将已保存的标注写入当前底盘地图？")) return;
    if (operation === "unpublish" && !confirm("从底盘地图撤回此标注？")) return;
    if (operation === "delete" && !confirm("删除当前批次中的这条标注？")) return;
    busy = true;
    update();
    feedback("正在处理…");
    try {
      const response = await fetch("/api/mapping/archive/" + currentId + "/annotations", {
        method: "POST", headers: {"Content-Type": "application/json", "X-Collector-Token": token},
        body: JSON.stringify(settings), signal: AbortSignal.timeout(30000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      if (batch?.id !== currentId) return;
      const oldIds = new Set(data.items.map(value => value.id));
      data = result;
      fields(result.items.find(value => value.id === row?.id) ||
        (operation === "save" ? result.items.find(value => !oldIds.has(value.id)) : undefined));
      renderPublication();
    } catch (error) { feedback(error.message || "操作失败", true); }
    finally { busy = false; update(); redraw(); }
  }

  $("mark-duplicate").onclick = () => {
    if (!item() || locked || busy) return;
    const original = item();
    fields({...original, id:"", name:original.name.slice(0,34)+" 副本"});
    feedback("已复制为草稿，请调整名称和坐标后保存。");
    redraw();
  };
  $("annotation-kind").addEventListener("change", () => { fields(); renderPublication(); redraw(); });
  $("annotation-list").addEventListener("change", event => {
    fields(data.items.find(row => row.id === event.target.value));
    renderPublication(); redraw();
  });
  $("annotation-type").addEventListener("change", update);
  $("annotation-vertices").addEventListener("change", () => { insertBefore = false; update(); redraw(); });
  $("annotation-insert-vertex").addEventListener("click", () => {
    insertBefore = !insertBefore; update();
    if (insertBefore) feedback("点击地图，在所选顶点之前插入新顶点");
  });
  $("annotation-remove-vertex").addEventListener("click", () => {
    draft.splice(Number($("annotation-vertices").value), 1);
    $("annotation-vertices").value = ""; update(); redraw();
  });
  $("annotation-clear").addEventListener("click", () => { fields(); renderPublication(); redraw(); });
  for (const id of ["annotation-name", "annotation-yaw"]) $(id).addEventListener("input", redraw);
  for (const action of ["save", "delete", "publish", "unpublish"])
    $("annotation-" + action).addEventListener("click", () => change(action));
  $("annotation-target").addEventListener("click", () => {
    if (draft.length) target([...draft[0], $("annotation-yaw").valueAsNumber * Math.PI / 180]);
  });
  fields();
  return {place, draw, showBatch, setMode(active, disabled) {
    if (editing === active && locked === disabled) return;
    editing = active; locked = disabled; update();
  }};
}
