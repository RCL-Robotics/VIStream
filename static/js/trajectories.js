// Animated top-view trajectories: the paper's eight trajectory panels, replayed together in a loop.
// Data: static/trajectories/index.json and static/trajectories/<seq>/data.json (packed from the figure export).
(function () {
  "use strict";

  var root = document.querySelector(".traj");
  if (!root) return;
  var base = "static/trajectories/";
  var version = root.getAttribute("data-version") || "";
  var grid = root.querySelector(".traj-grid");
  var legendEl = root.querySelector(".traj-legend");

  // The paper figure's colours and drawing order (VIStream drawn last, on top).
  var COLOR = { "VIStream": "#0077BB", "OpenVINS": "#EE7733", "sqrtVINS": "#009988", "ORB-SLAM3": "#EE3377",
    "LingBot-Map": "#33BBEE", "HorizonStream": "#CC3311" };
  var DRAW = ["HorizonStream", "LingBot-Map", "ORB-SLAM3", "sqrtVINS", "OpenVINS", "VIStream"];
  var LIST = ["VIStream", "OpenVINS", "sqrtVINS", "ORB-SLAM3", "LingBot-Map", "HorizonStream"];
  var REPLAY_S = 10; // every panel runs from start to end in this time

  var panels = [], progress = 0, visible = false, started = false, last = 0;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function upto(t, time) {
    if (time < t[0]) return -1;
    var lo = 0, hi = t.length - 1;
    while (lo < hi) {
      var mid = (lo + hi + 1) >> 1;
      if (t[mid] <= time) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  function buildLegend() {
    legendEl.innerHTML = "";
    var gt = el("span", "traj-key");
    gt.appendChild(el("i", "traj-swatch dashed"));
    gt.appendChild(document.createTextNode("Ground truth"));
    legendEl.appendChild(gt);
    LIST.forEach(function (m) {
      var k = el("span", "traj-key" + (m === "VIStream" ? " is-ours" : ""));
      var sw = el("i", "traj-swatch");
      sw.style.background = COLOR[m];
      k.appendChild(sw);
      k.appendChild(document.createTextNode(m === "VIStream" ? "VIStream (ours)" : m));
      legendEl.appendChild(k);
    });
  }

  function buildGrid(seqs) {
    grid.innerHTML = "";
    ["Oxford Spires", "UMA-VI"].forEach(function (ds) {
      grid.appendChild(el("p", "traj-row-label", ds));
      seqs.filter(function (s) { return s.dataset === ds; }).forEach(function (s) {
        var fig = el("figure", "traj-panel");
        var c = el("canvas");
        c.setAttribute("aria-label", s.title + " trajectories");
        fig.appendChild(c);
        fig.appendChild(el("figcaption", null, s.title));
        grid.appendChild(fig);
        var p = { id: s.id, canvas: c, ctx: c.getContext("2d"), data: null, bg: null };
        panels.push(p);
        fetch(base + s.id + "/data.json" + version)
          .then(function (r) { return r.json(); })
          .then(function (d) {
            p.data = d;
            if (d.background) {
              var img = new Image();
              img.onload = function () { p.bg = img; draw(p); };
              img.src = base + s.id + "/" + d.background.file + version;
            }
            size(p);
          });
      });
    });
  }

  function size(p) {
    var w = p.canvas.clientWidth, dpr = Math.min(window.devicePixelRatio || 1, 2);
    p.canvas.width = Math.round(w * dpr);
    p.canvas.height = Math.round(w * dpr);
    draw(p);
  }

  function draw(p) {
    var d = p.data;
    if (!d) return;
    var ctx = p.ctx, W = p.canvas.width, H = p.canvas.height, dpr = W / Math.max(1, p.canvas.clientWidth);
    var e = d.extent, s = Math.min(W / (e[1] - e[0]), H / (e[3] - e[2]));
    var ox = (W - (e[1] - e[0]) * s) / 2, oy = (H - (e[3] - e[2]) * s) / 2;
    function X(x) { return ox + (x - e[0]) * s; }
    function Y(y) { return H - oy - (y - e[2]) * s; }
    function poly(xs, ys, n) {
      ctx.beginPath();
      for (var i = 0; i < n; i++) { if (i) ctx.lineTo(X(xs[i]), Y(ys[i])); else ctx.moveTo(X(xs[i]), Y(ys[i])); }
    }
    var now = progress * d.duration;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, W, H);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    if (p.bg) {
      var b = d.background.extent;
      ctx.drawImage(p.bg, X(b[0]), Y(b[3]), (b[1] - b[0]) * s, (b[3] - b[2]) * s);
    }

    ctx.strokeStyle = "rgba(17,17,17,0.8)";
    if (d.gt) {
      ctx.setLineDash([3 * dpr, 2.5 * dpr]);
      ctx.lineWidth = 0.9 * dpr;
      poly(d.gt.x, d.gt.y, d.gt.x.length);
      ctx.stroke();
    } else {
      ctx.setLineDash([]);
      ctx.lineWidth = 2 * dpr;
      poly(d.gt_start.x, d.gt_start.y, d.gt_start.x.length);
      ctx.stroke();
      ctx.setLineDash([3 * dpr, 2.5 * dpr]);
      ctx.lineWidth = 1.1 * dpr;
      poly(d.gt_end.x, d.gt_end.y, d.gt_end.x.length);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    DRAW.forEach(function (m) {
      var tr = d.tracks[m];
      if (!tr) return;
      var i = upto(tr.t, now);
      if (i < 0) return;
      var ours = m === "VIStream";
      ctx.globalAlpha = ours ? 1 : 0.8;
      ctx.strokeStyle = COLOR[m];
      ctx.lineWidth = (ours ? 2 : 1.1) * dpr;
      poly(tr.x, tr.y, i + 1);
      var hx = tr.x[i], hy = tr.y[i];
      if (i + 1 < tr.t.length) {
        var a = (now - tr.t[i]) / Math.max(1e-6, tr.t[i + 1] - tr.t[i]);
        hx += (tr.x[i + 1] - tr.x[i]) * a;
        hy += (tr.y[i + 1] - tr.y[i]) * a;
      }
      ctx.lineTo(X(hx), Y(hy));
      ctx.stroke();
      ctx.globalAlpha = 1;
    });
  }

  function drawAll() { panels.forEach(draw); }

  // Loop forever while on screen: grow for REPLAY_S, hold the finished panels briefly, then start over.
  var HOLD_S = 1.5, hold = 0;
  function tick(ts) {
    var dt = last ? Math.min(0.1, (ts - last) / 1000) : 0;
    last = ts;
    if (visible && panels.length) {
      if (progress < 1) {
        progress = Math.min(1, progress + dt / REPLAY_S);
      } else if ((hold += dt) >= HOLD_S) {
        hold = 0;
        progress = 0;
      }
      drawAll();
    }
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", function () { panels.forEach(size); });

  function start() {
    if (started) return;
    started = true;
    fetch(base + "index.json" + version)
      .then(function (r) { return r.json(); })
      .then(function (idx) { buildGrid(idx.sequences); });
  }

  buildLegend();
  if ("IntersectionObserver" in window) {
    // Load when the section approaches; play while it is on screen.
    new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { if (en.isIntersecting) start(); });
    }, { rootMargin: "600px 0px" }).observe(root);
    new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { visible = en.isIntersecting; });
    }, { threshold: 0.25 }).observe(grid);
  } else {
    visible = true;
    start();
  }
  requestAnimationFrame(tick);
})();
