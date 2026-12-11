"use strict";

(() => {
  const image = $("camera-live-image");
  const previewButton = $("camera-live-toggle");
  const recordButton = $("camera-video-toggle");
  let wanted = false, pending = null, timer = null, objectUrl = null, videoBusy = false;
  let archive = null, shownCurrent = "", shownArchive = "";
  const fileNames = {"rgb.mp4": "彩色视频", "depth.zip": "16 位深度", "frames.jsonl": "时间戳和位姿",
    "manifest.json": "录像清单"};

  function showRecordings(element, batch, rows, signature) {
    const key = JSON.stringify([batch, rows]);
    if (key === signature) return key;
    element.replaceChildren();
    for (const row of rows || []) {
      const group = document.createElement("div");
      const count = document.createElement("span");
      count.textContent = row.frames + " 帧" + (row.dropped ? " · 丢弃 " + row.dropped + " 帧" : "");
      group.append(count);
      const files = row.files?.length ? row.files : ["manifest.json"];
      for (const file of files) {
        if (!fileNames[file]) continue;
        const link = document.createElement("a");
        link.href = "/api/mapping/video/" + encodeURIComponent(batch) + "/" + encodeURIComponent(row.id)
          + "/" + encodeURIComponent(file);
        link.textContent = fileNames[file];
        group.append(link);
      }
      if (row.error) {
        const error = document.createElement("span");
        error.textContent = row.error;
        group.append(error);
      }
      element.append(group);
    }
    return key;
  }

  function update() {
    $("camera-live-tools").hidden = !state.remote_rgbd;
    previewButton.disabled = !token || (!state.camera_available && !wanted);
    previewButton.setAttribute("aria-pressed", String(wanted));
    previewButton.textContent = wanted ? "关闭实时预览" : "实时预览";
    const clip = state.video_clip;
    recordButton.textContent = clip ? (clip.state === "stopping" ? "正在结束录制" : "停止录制") : "录制 RGB-D";
    recordButton.disabled = videoBusy || !token || state.status !== "recording"
      || (clip ? clip.state === "stopping" : !state.camera_available);
    $("image-labels").hidden = image.hidden && !state.preview_available;
    $("camera-video-status").textContent = state.video_error || (clip
      ? "录像 " + clip.frames + " 帧" + (clip.dropped ? " · 丢弃 " + clip.dropped + " 帧" : "")
      : state.status === "idle" ? "开始建图采集后可录制" : "");
    shownCurrent = showRecordings($("camera-recordings"), state.id, state.recordings, shownCurrent);
    if (archive) shownArchive = showRecordings($("review-recordings"), archive.id, archive.recordings, shownArchive);
  }

  function clearPreview() {
    clearTimeout(timer);
    pending?.abort();
    image.parentElement.dataset.live = "false";
    image.hidden = true;
    image.removeAttribute("src");
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    $("camera-live-status").textContent = "";
  }

  async function nextFrame() {
    if (!wanted || document.hidden || pending) return;
    const fetchController = new AbortController();
    pending = fetchController;
    try {
      const response = await fetch("/api/mapping/camera/live", {
        headers: {"X-Collector-Token": token}, cache: "no-store",
        signal: AbortSignal.any([fetchController.signal, AbortSignal.timeout(5000)]),
      });
      if (!response.ok) throw new Error((await response.json()).error || "实时画面不可用");
      const data = await response.blob();
      if (!wanted || fetchController.signal.aborted) return;
      const old = objectUrl;
      objectUrl = URL.createObjectURL(data);
      image.src = objectUrl;
      image.hidden = false;
      $("image-labels").hidden = false;
      image.parentElement.dataset.live = "true";
      if (old) URL.revokeObjectURL(old);
      $("camera-live-status").textContent = "树莓派实时画面";
    } catch (error) {
      if (wanted && !fetchController.signal.aborted) {
        image.hidden = true;
        $("image-labels").hidden = !state.preview_available;
        image.parentElement.dataset.live = "false";
        $("camera-live-status").textContent = error.message;
      }
    } finally {
      pending = null;
      if (wanted && !document.hidden) timer = setTimeout(nextFrame, 180);
    }
  }

  function setPreview(enabled) {
    wanted = enabled;
    if (enabled) {
      $("camera-live-status").textContent = "正在连接树莓派相机…";
      nextFrame();
    } else {
      clearPreview();
    }
    update();
  }

  previewButton.addEventListener("click", () => setPreview(!wanted));
  recordButton.addEventListener("click", async () => {
    if (videoBusy) return;
    const stop = Boolean(state.video_clip);
    videoBusy = true;
    update();
    try {
      const response = await fetch("/api/mapping/video/" + (stop ? "stop" : "start"), {
        method: "POST", headers: {"X-Collector-Token": token}, signal: AbortSignal.timeout(10000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "录像操作失败");
      if (!stop && !wanted) setPreview(true);
      await refresh();
    } catch (error) {
      $("camera-live-status").textContent = error.message;
    } finally {
      videoBusy = false;
      update();
    }
  });
  window.addEventListener("mapping-state", update);
  window.addEventListener("mapping-archive", event => { archive = event.detail; update(); });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearPreview();
    else if (wanted) nextFrame();
  });
  window.addEventListener("pagehide", clearPreview);
  update();
})();
