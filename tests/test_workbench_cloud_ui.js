// Run with node tests/test_workbench_cloud_ui.js. No network, DOM or robot required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// A dense cloud with one visible point that the old 1-in-7 sampling skipped.
const n = 1738724;
const pos = new Int16Array(n * 3), rgb = new Uint8Array(n * 3);
pos.fill(20000);
pos.set([0, 0, 1100], 3);
rgb.set([22, 110, 200], 3);
let pixels;
const context = {
  createImageData(w, h) { return {data: new Uint8ClampedArray(w * h * 4)}; },
  putImageData(image) { pixels = Uint8Array.from(image.data); },
  drawImage() {}
};
const element = {
  getContext(type) { return type === "2d" ? context : null; },
  addEventListener() {}
};
const env = {
  window: element, document: {createElement: () => element, querySelectorAll: () => []},
  $: () => element, ResizeObserver: class { observe() {} }, pos, rgb, n
};
const source = fs.readFileSync(path.join(__dirname, "../frontend/mapping/mapping-indoor.js"), "utf8");
vm.runInNewContext(source.replace(/\}\)\(\);\s*$/, `
  cloud = {pos, rgb, n};
  scene = {model:{spacing_m:.045, unit_m:.001}};
  window.paint = (active, scale) => {
    gesture = active ? {x:5,y:1} : null;
    renderCloud(64, 64, 32, 32, scale);
  };
})();`), env);
for (const scale of [16, 180]) {
  element.paint(false, scale);
  const still = pixels;
  assert.ok(still.includes(200));
  element.paint(true, scale);
  assert.deepEqual(pixels, still);
}
