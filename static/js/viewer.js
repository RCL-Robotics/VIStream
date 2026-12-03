// Streaming point-cloud player: replays the map growing frame by frame.
// Data per scene (static/scenes/<id>/): scene.json + cloud.ply, or, for schema 2, scene.json + scene.bin.gz
// (gzip-packed typed arrays, uint16 positions). The page shows only the final map after loop closure.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// PLY colours are sRGB bytes; pass them through unchanged instead of treating them as linear.
THREE.ColorManagement.enabled = false;

const root = document.getElementById("viewer");
if (root) init(root);

function init(root) {
  const canvasWrap = root.querySelector(".viewer-canvas");
  const sceneButtons = root.querySelectorAll("[data-scene]");
  const playBtn = root.querySelector(".viewer-play");
  const slider = root.querySelector(".viewer-time");
  const timeLabel = root.querySelector(".viewer-clock");
  const speedSel = root.querySelector(".viewer-speed");
  const resetBtn = root.querySelector(".viewer-reset");
  const status = root.querySelector(".viewer-status");
  const statusText = root.querySelector(".viewer-status-text");
  const statusBar = root.querySelector(".viewer-status-bar");
  const hud = root.querySelector(".viewer-hud");
  const modeButtons = root.querySelectorAll("[data-mode]");
  const modeGroup = root.querySelector(".viewer-mode");
  const video = root.querySelector(".viewer-video");
  const controlsBlock = root.querySelectorAll(".viewer-bar");
  let mode = "3d";

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setClearColor(0x0d1117, 1);
  canvasWrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 5000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;

  const material = new THREE.PointsMaterial({ size: 0.1, sizeAttenuation: true, vertexColors: true });
  let baseSize = 0.1;
  const trajMat = new THREE.LineBasicMaterial({ color: 0x60a5fa, depthTest: false });
  const frustumMat = new THREE.LineBasicMaterial({ color: 0xfbbf24, depthTest: false });

  let state = null;        // current scene state
  let currentId = null;
  let loadToken = 0;
  let playing = true;
  let simTime = 0;
  let lastTick = performance.now();
  let visible = false;

  // ---------- loading ----------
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

  // Binary little-endian PLY with float x y z + uchar red green blue (15 bytes per vertex).
  function parsePly(buffer) {
    const bytes = new Uint8Array(buffer);
    const head = new TextDecoder().decode(bytes.subarray(0, Math.min(2048, bytes.length)));
    const end = head.indexOf("end_header\n");
    const n = Number(/element vertex (\d+)/.exec(head)[1]);
    const offset = end + "end_header\n".length;
    const view = new DataView(buffer, offset);
    const positions = new Float32Array(n * 3);
    const colors = new Uint8Array(n * 3);
    for (let i = 0, o = 0; i < n; i++, o += 15) {
      positions[3 * i] = view.getFloat32(o, true);
      positions[3 * i + 1] = view.getFloat32(o + 4, true);
      positions[3 * i + 2] = view.getFloat32(o + 8, true);
      colors[3 * i] = view.getUint8(o + 12);
      colors[3 * i + 1] = view.getUint8(o + 13);
      colors[3 * i + 2] = view.getUint8(o + 14);
    }
    return { positions, colors, n };
  }

  // Schema 2: one gzip binary of little-endian typed arrays listed in the manifest (offsets into the raw bytes).
  async function fetchPacked(url, data, onProgress) {
    const packed = await fetchBuffer(url, onProgress);
    const raw = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    const types = { "<u2": Uint16Array, "|u1": Uint8Array, "<u4": Uint32Array, "<f4": Float32Array };
    const out = {};
    for (const [name, a] of Object.entries(data.arrays)) {
      const Type = types[a.dtype];
      if (!Type) throw new Error(`unsupported dtype ${a.dtype}`);
      out[name] = new Type(raw, a.offset, a.bytes / Type.BYTES_PER_ELEMENT);
    }
    return out;
  }

  function dequantise(position, meta) {
    if (position instanceof Float32Array) return position;
    const lo = meta.bounds.min, hi = meta.bounds.max;
    const step = [0, 1, 2].map((i) => (hi[i] - lo[i]) / 65535);
    const out = new Float32Array(position.length);
    for (let i = 0; i < position.length; i += 3) {
      out[i] = lo[0] + position[i] * step[0];
      out[i + 1] = lo[1] + position[i + 1] * step[1];
      out[i + 2] = lo[2] + position[i + 2] * step[2];
    }
    return out;
  }

  // Schema-2 arrays as the per-frame list the player uses (start 0, count = points of the map after the frame).
  function framesFromArrays(arr) {
    const frames = [];
    for (let k = 0; k < arr.frame_end.length; k++) {
      frames.push({
        t: arr.frame_time[k], start: 0, count: arr.frame_end[k],
        position: Array.from(arr.camera_position.subarray(3 * k, 3 * k + 3)),
        quaternion: Array.from(arr.camera_quaternion.subarray(4 * k, 4 * k + 4)),
      });
    }
    return frames;
  }

  // Typical point spacing from the number of occupied 1 m voxels (surface area / point count).
  function estimateSpacing(positions, n) {
    const v = 1.0;
    const occupied = new Set();
    for (let i = 0; i < n; i++) {
      const x = Math.floor(positions[3 * i] / v), y = Math.floor(positions[3 * i + 1] / v), z = Math.floor(positions[3 * i + 2] / v);
      occupied.add(((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0);
    }
    return Math.min(Math.max(Math.sqrt((occupied.size * v * v) / n), 0.02), 0.6);
  }

  function applySize() { material.size = baseSize; }

  function showStatus(text, frac) {
    status.hidden = false;
    statusText.textContent = text;
    statusBar.style.transform = `scaleX(${frac ?? 0})`;
  }

  async function loadScene(id) {
    const token = ++loadToken;
    currentId = id;
    sceneButtons.forEach((b) => {
      b.classList.toggle("is-active", b.dataset.scene === id);
      b.setAttribute("aria-selected", b.dataset.scene === id ? "true" : "false");
    });
    // A card marked data-video="false" has no video: show its 3D model only.
    const card = root.querySelector(`[data-scene="${id}"]`);
    const withVideo = card?.dataset.video !== "false";
    // Each scene starts at its own default speed (long KITTI-360 drives play faster).
    speedSel.value = card?.dataset.speed || "8";
    modeGroup.hidden = !withVideo;
    if (mode === "video" && !withVideo) setMode("3d");
    if (mode === "video") showVideo(id);
    showStatus("Loading scene…", 0);
    try {
      const base = `static/scenes/${id}/`;
      // Revalidate the manifest every time, and key the binary by its hash, so a re-export never meets a stale cache.
      const meta = await (await fetch(base + "scene.json", { cache: "no-cache" })).json();
      if (token !== loadToken) return;
      const progress = (f) => showStatus(`Loading ${meta.points.toLocaleString()} points…`, f);
      let cloud;
      if (meta.schema_version === 2) {
        const version = meta.data.sha256 ? "?v=" + meta.data.sha256.slice(0, 12) : "";
        const arr = await fetchPacked(base + meta.data.file + version, meta.data, progress);
        if (token !== loadToken) return;
        cloud = { positions: dequantise(arr.position, meta), colors: arr.color, n: meta.points };
        meta.frames = framesFromArrays(arr);
      } else {
        const buf = await fetchBuffer(base + meta.files.cloud.path, progress);
        if (token !== loadToken) return;
        cloud = parsePly(buf);
      }
      disposeState();
      state = buildState(id, meta, cloud);
      baseSize = 1.6 * estimateSpacing(cloud.positions, cloud.n);
      applySize();
      if (mode === "video") showVideo(id);
      frameView();
      simTime = 0;
      playing = true;
      updatePlayIcon();
      status.hidden = true;
    } catch (err) {
      if (token === loadToken) showStatus(`Could not load scene (${err.message})`, 0);
    }
  }

  function buildState(id, meta, cloud) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(cloud.colors, 3, true));
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    scene.add(points);

    const frames = meta.frames;
    const times = Float64Array.from(frames, (f) => f.t);
    const ends = Uint32Array.from(frames, (f) => f.start + f.count);
    // Float32 frame times can round just past the stored duration; the replay must still reach the last frame.
    meta.duration_s = Math.max(meta.duration_s, times[times.length - 1]);

    const traj = makeTrajectory(frames, "position");
    scene.add(traj);

    const lo = meta.bounds["p0.5"], hi = meta.bounds["p99.5"];
    const extent = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const frustum = makeFrustum(meta.intrinsics, extent * 0.03);
    scene.add(frustum);

    return {
      id, meta, geometry, points, frames, times, ends, traj, frustum, extent,
      lo, hi,
    };
  }

  // Only the travelled part of the path is drawn; the replay extends it frame by frame.
  function makeTrajectory(frames, key) {
    const arr = new Float32Array(frames.length * 3);
    frames.forEach((f, i) => arr.set(f[key] || f.position, 3 * i));
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    g.setDrawRange(0, 0);
    const line = new THREE.Line(g, trajMat);
    line.frustumCulled = false;
    line.renderOrder = 2;
    return line;
  }

  function makeFrustum(intr, depth) {
    const w = intr ? intr.width : 1408, h = intr ? intr.height : 376;
    const fx = intr ? intr.fx : 552, fy = intr ? intr.fy : 552;
    const x = (w / 2 / fx) * depth, y = (h / 2 / fy) * depth, z = depth;
    const c = [[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]];
    const v = [];
    c.forEach((p) => v.push(0, 0, 0, ...p));
    for (let i = 0; i < 4; i++) v.push(...c[i], ...c[(i + 1) % 4]);
    v.push(-x * 0.4, -y, z, 0, -y * 1.5, z, 0, -y * 1.5, z, x * 0.4, -y, z); // "up" marker (camera -Y)
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    const seg = new THREE.LineSegments(g, frustumMat);
    seg.frustumCulled = false;
    seg.renderOrder = 3;
    seg.visible = true;
    return seg;
  }

  function disposeState() {
    if (!state) return;
    scene.remove(state.points, state.frustum);
    scene.remove(state.traj);
    state.traj.geometry.dispose();
    state.geometry.dispose();
    state.frustum.geometry.dispose();
    state = null;
  }

  function frameView() {
    const { lo, hi, extent } = state;
    const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    // Flat driving routes get a steeper, more top-down view than building-scale scenes.
    const horiz = Math.hypot(hi[0] - lo[0], hi[1] - lo[1]);
    const flat = (hi[2] - lo[2]) / Math.max(horiz, 1e-6) < 0.12;
    const dir = (flat ? new THREE.Vector3(-0.25, -0.45, 1.0) : new THREE.Vector3(-0.55, -0.75, 0.75)).normalize();
    const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const fit = Math.min(1, camera.aspect); // narrow screens need more distance
    const dist = ((extent * 0.5) / Math.tan(halfFov)) / fit * (flat ? 0.95 : 0.8);
    camera.position.copy(c).addScaledVector(dir, dist);
    camera.near = extent / 2000;
    camera.far = extent * 20;
    camera.updateProjectionMatrix();
    controls.target.copy(c);
    controls.update();
  }

  // ---------- playback ----------
  function frameAt(t) {
    const times = state.times;
    let lo = 0, hi = times.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (times[mid] <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  function applyFrame() {
    const s = state;
    const duration = s.meta.duration_s;
    const k = frameAt(simTime);
    s.geometry.setDrawRange(0, s.ends[k]);
    s.traj.geometry.setDrawRange(0, k + 1);
    const f = s.frames[k];
    const p = f.position, q = f.quaternion;
    s.frustum.position.set(p[0], p[1], p[2]);
    s.frustum.quaternion.set(q[0], q[1], q[2], q[3]);
    slider.value = String(Math.round((simTime / duration) * 1000));
    timeLabel.textContent = `${fmt(simTime)} / ${fmt(duration)}`;
    hud.textContent = `${s.ends[k].toLocaleString()} points · frame ${k + 1} / ${s.frames.length}`;
  }

  function fmt(sec) {
    const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function updatePlayIcon() {
    playBtn.classList.toggle("is-playing", playing);
    playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
  }

  // ---------- render loop ----------
  function resize() {
    const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min((now - lastTick) / 1000, 0.1);
    lastTick = now;
    if (!visible || mode === "video") return;
    if (state) {
      if (playing) {
        simTime += dt * Number(speedSel.value);
        if (simTime > state.meta.duration_s) simTime = state.meta.duration_s, playing = false, updatePlayIcon();
      }
      applyFrame();
    }
    controls.update();
    renderer.render(scene, camera);
  }

  // ---------- 3D / video mode ----------
  function showVideo(id) {
    const src = `static/videos/${id}.mp4`;
    if (!video.src.endsWith(src)) {
      video.poster = `static/videos/${id}-poster.webp`;
      video.src = src;
    }
    const p = video.play();
    if (p && p.catch) p.catch(() => {});
  }

  function setMode(next) {
    mode = next;
    modeButtons.forEach((b) => b.classList.toggle("is-active", b.dataset.mode === mode));
    root.classList.toggle("is-video", mode === "video");
    controlsBlock.forEach((el) => { el.hidden = mode === "video"; });
    if (mode === "video") {
      showVideo(currentId);
    } else {
      video.pause();
      resize();
    }
  }

  // ---------- events ----------
  modeButtons.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  sceneButtons.forEach((b) => b.addEventListener("click", () => loadScene(b.dataset.scene)));
  playBtn.addEventListener("click", () => {
    if (!state) return;
    if (!playing && simTime >= state.meta.duration_s) simTime = 0;
    playing = !playing;
    updatePlayIcon();
  });
  slider.addEventListener("input", () => {
    if (!state) return;
    simTime = (Number(slider.value) / 1000) * state.meta.duration_s;
    playing = false;
    updatePlayIcon();
  });
  resetBtn.addEventListener("click", () => state && frameView());
  window.addEventListener("resize", resize);

  // Load the first scene only when the viewer comes into view.
  let started = false;
  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    if (!visible) video.pause();
    else if (mode === "video") showVideo(currentId);
    if (visible && !started) {
      started = true;
      resize();
      loadScene(sceneButtons[0].dataset.scene);
    }
  }, { rootMargin: "200px" }).observe(root);

  resize();
  requestAnimationFrame(tick);
}
