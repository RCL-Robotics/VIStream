// Side-by-side comparison: the final maps of VIStream and the baselines in a 2 x 2 grid driven by one camera.
// Data per scene (static/compare/<id>/): compare.json + <method>.bin.gz (gzip-packed typed arrays, uint16 positions in
// one box shared by all methods). Baselines are Sim(3)-aligned to VIStream's trajectory, so one view fits all four.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

THREE.ColorManagement.enabled = false;

const root = document.getElementById("compare");
if (root) init(root);

function init(root) {
  const stage = root.querySelector(".compare-stage");
  const canvasWrap = root.querySelector(".compare-canvas");
  const sceneButtons = root.querySelectorAll("[data-compare]");
  const labels = root.querySelectorAll(".compare-label");
  const trajToggle = root.querySelector(".compare-traj");
  const resetBtn = root.querySelector(".viewer-reset");
  const status = root.querySelector(".viewer-status");
  const statusText = root.querySelector(".viewer-status-text");
  const statusBar = root.querySelector(".viewer-status-bar");

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setClearColor(0x0d1117, 1);
  renderer.setScissorTest(true);
  canvasWrap.appendChild(renderer.domElement);

  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 5000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;

  const material = new THREE.PointsMaterial({ size: 0.1, sizeAttenuation: true, vertexColors: true });
  const trajMat = new THREE.LineBasicMaterial({ color: 0x60a5fa, depthTest: false });

  let panels = [];       // one { scene, points, traj } per method, in grid order
  let meta = null;
  let loadToken = 0;
  let visible = false;

  async function fetchBuffer(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) return res.arrayBuffer();
    const reader = res.body.getReader();
    const out = new Uint8Array(total);
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      out.set(value, got);
      got += value.length;
      onProgress(got / total);
    }
    return out.buffer;
  }

  async function fetchPacked(url, entry, onProgress) {
    const packed = await fetchBuffer(url, onProgress);
    const raw = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    const types = { "<u2": Uint16Array, "|u1": Uint8Array, "<f4": Float32Array };
    const out = {};
    for (const [name, a] of Object.entries(entry.arrays)) out[name] = new types[a.dtype](raw, a.offset, a.bytes / types[a.dtype].BYTES_PER_ELEMENT);
    return out;
  }

  function dequantise(q, bounds) {
    const lo = bounds.min, hi = bounds.max;
    const step = [0, 1, 2].map((i) => (hi[i] - lo[i]) / 65535);
    const out = new Float32Array(q.length);
    for (let i = 0; i < q.length; i += 3) {
      out[i] = lo[0] + q[i] * step[0];
      out[i + 1] = lo[1] + q[i + 1] * step[1];
      out[i + 2] = lo[2] + q[i + 2] * step[2];
    }
    return out;
  }

  function showStatus(text, frac) {
    status.hidden = false;
    statusText.textContent = text;
    statusBar.style.transform = `scaleX(${frac ?? 0})`;
  }

  function dispose() {
    panels.forEach((p) => {
      p.points.geometry.dispose();
      p.traj.geometry.dispose();
    });
    panels = [];
  }

  async function loadScene(id) {
    const token = ++loadToken;
    sceneButtons.forEach((b) => {
      b.classList.toggle("is-active", b.dataset.compare === id);
      b.setAttribute("aria-selected", b.dataset.compare === id ? "true" : "false");
    });
    showStatus("Loading comparison…", 0);
    try {
      const base = `static/compare/${id}/`;
      const m = await (await fetch(base + "compare.json", { cache: "no-cache" })).json();
      if (token !== loadToken) return;
      const total = m.methods.reduce((s, e) => s + e.encoded_bytes, 0);
      const got = m.methods.map(() => 0);
      const progress = (i) => (f) => {
        got[i] = f * m.methods[i].encoded_bytes;
        showStatus("Loading four point clouds…", got.reduce((a, b) => a + b, 0) / total);
      };
      const arrays = await Promise.all(m.methods.map((e, i) =>
        fetchPacked(base + e.file + "?v=" + e.sha256.slice(0, 12), e, progress(i))));
      if (token !== loadToken) return;
      dispose();
      meta = m;
      panels = m.methods.map((e, i) => {
        const scene = new THREE.Scene();
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(dequantise(arrays[i].position, m.bounds), 3));
        g.setAttribute("color", new THREE.BufferAttribute(arrays[i].color, 3, true));
        const points = new THREE.Points(g, material);
        points.frustumCulled = false;
        const tg = new THREE.BufferGeometry();
        tg.setAttribute("position", new THREE.BufferAttribute(arrays[i].trajectory, 3));
        const traj = new THREE.Line(tg, trajMat);
        traj.frustumCulled = false;
        traj.renderOrder = 1;
        traj.visible = trajToggle.checked;
        scene.add(points, traj);
        labels[i].textContent = e.label;
        labels[i].classList.toggle("is-ours", e.id === "vistream");
        return { scene, points, traj };
      });
      // Voxel centroids sit about one voxel apart; slightly larger points keep surfaces closed.
      material.size = 1.5 * m.voxel_m;
      frameView();
      status.hidden = true;
    } catch (err) {
      if (token === loadToken) showStatus(`Could not load comparison (${err.message})`, 0);
    }
  }

  function frameView() {
    if (!meta) return;
    const lo = meta["p0.5"], hi = meta["p99.5"];
    const extent = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    const horiz = Math.hypot(hi[0] - lo[0], hi[1] - lo[1]);
    const flat = (hi[2] - lo[2]) / Math.max(horiz, 1e-6) < 0.12;
    const dir = (flat ? new THREE.Vector3(-0.25, -0.45, 1.0) : new THREE.Vector3(-0.55, -0.75, 0.75)).normalize();
    const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const fit = Math.min(1, camera.aspect);
    const dist = ((extent * 0.5) / Math.tan(halfFov)) / fit * (flat ? 0.95 : 0.8);
    camera.position.copy(c).addScaledVector(dir, dist);
    camera.near = extent / 2000;
    camera.far = extent * 20;
    camera.updateProjectionMatrix();
    controls.target.copy(c);
    controls.update();
  }

  // Grid cell of panel i in CSS pixels, origin bottom-left as WebGL expects.
  function cell(i, w, h) {
    const cw = w / 2, ch = h / 2;
    const col = i % 2, row = i >> 1;
    return [col * cw, (1 - row) * ch, cw, ch];
  }

  function resize() {
    const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }

  function tick() {
    requestAnimationFrame(tick);
    if (!visible) return;
    controls.update();
    const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
    renderer.setScissor(0, 0, w, h);
    renderer.setViewport(0, 0, w, h);
    renderer.clear();
    panels.forEach((p, i) => {
      const [x, y, cw, ch] = cell(i, w, h);
      // 1 px gutter between the cells
      renderer.setViewport(x + 1, y + 1, cw - 2, ch - 2);
      renderer.setScissor(x + 1, y + 1, cw - 2, ch - 2);
      renderer.render(p.scene, camera);
    });
  }

  sceneButtons.forEach((b) => b.addEventListener("click", () => loadScene(b.dataset.compare)));
  trajToggle.addEventListener("change", () => panels.forEach((p) => { p.traj.visible = trajToggle.checked; }));
  resetBtn.addEventListener("click", frameView);
  window.addEventListener("resize", resize);

  let started = false;
  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    if (visible && !started) {
      started = true;
      resize();
      loadScene(sceneButtons[0].dataset.compare);
    }
  }, { rootMargin: "200px" }).observe(stage);

  resize();
  requestAnimationFrame(tick);
}
