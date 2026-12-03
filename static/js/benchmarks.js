// Benchmark table: one row per method, one bar column per metric, each column on its own scale.
// Odometry shows translation and rotation side by side; reconstruction shows one metric at a time.
// Data: static/data/benchmarks.json, generated from the manuscript's tables.
(function () {
  "use strict";

  var root = document.querySelector(".bench");
  if (!root) return;
  var tabs = root.querySelector(".bench-tabs");
  var metricsEl = root.querySelector(".bench-metrics");
  var chart = root.querySelector(".bench-chart");
  var title = root.querySelector(".bench-title");
  var note = root.querySelector(".bench-note");
  var tip = root.querySelector(".bench-tip");

  var GROUP = { vi: "Visual-inertial", recon: "Reconstruction" };
  var data, views, view = 0, sortCol = -1, metric = 2; // sortCol -1: overall score

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // Decimals follow the paper's tables.
  function fmt(v, unit, d) {
    if (v == null) return "×";
    return v.toFixed(d) + (unit ? (unit === "%" || unit.charAt(0) === "°" ? "" : " ") + unit : "");
  }

  function buildViews() {
    views = data.odometry.map(function (t) {
      return {
        label: t.dataset,
        title: t.dataset === "KITTI-360" ? "Relative error" : t.dataset === "UMA-VI" ? "Endpoint drift" : "ATE RMSE",
        metrics: t.dataset === "KITTI-360" ? ["Translation", "Rotation"]
          : t.dataset === "UMA-VI" ? ["Translation", "Rotation"] : ["Position", "Attitude"],
        units: t.unit,
        lower: [true, true],
        decimals: t.dataset === "KITTI-360" ? [2, 2] : [2, 1],
        countLabel: "Success",
        note: t.dataset === "KITTI-360"
          ? "Relative error over 100–800 m segments. A drive fails above 10 % translation error; means exclude failed drives."
          : t.dataset === "UMA-VI"
          ? "Drift between the start and end poses, averaged over each scenario's sessions. Means exclude failed sessions."
          : "ATE RMSE after alignment, averaged over each site's sessions. Means exclude failed sessions.",
        // Footnote marks per method name (the user, 2026-11-24).
        marks: t.dataset === "UMA-VI"
          ? { "LingBot-Map": "LingBot-Map closes loops implicitly: its attention keeps a long-term memory of earlier frames." }
          : {},
        methods: t.methods.map(function (m) {
          return {
            name: m.name, ours: m.ours, group: m.group, count: m.success,
            value: function (k) { return m.mean[k]; },
            rows: m.rows,
          };
        }),
      };
    });
    var r = data.reconstruction;
    views.push({
      label: "Reconstruction",
      title: null,
      metrics: r.metrics,
      units: r.units,
      lower: r.lower_is_better,
      decimals: [2, 2, 2, 2, 2],
      countLabel: "Maps",
      pick: true, // one metric at a time, chosen with the metric buttons
      marks: {},
      note: "Oxford Spires, 12 sessions, scored against the terrestrial laser scans within 15 m of the trajectory. " +
        "Results average the sessions with an evaluable map.",
      methods: r.methods.map(function (m) {
        return {
          name: m.name, ours: m.ours, group: m.group, count: m.sessions,
          value: function (k) { return m.values[k]; },
          rows: null,
        };
      }),
    });
  }

  function seg(container, labels, active, onPick) {
    container.innerHTML = "";
    labels.forEach(function (label, i) {
      var b = el("button", "seg" + (i === active ? " is-active" : ""), label);
      b.type = "button";
      b.setAttribute("aria-pressed", i === active ? "true" : "false");
      b.addEventListener("click", function () { onPick(i); });
      container.appendChild(b);
    });
  }

  function render() {
    var v = views[view];
    seg(tabs, views.map(function (x) { return x.label; }), view, function (i) { view = i; sortCol = -1; render(); });

    // Columns shown together: both odometry metrics, or the one chosen reconstruction metric.
    var cols = v.pick ? [metric] : v.metrics.map(function (_, k) { return k; });
    metricsEl.hidden = !v.pick;
    if (v.pick) seg(metricsEl, v.metrics, metric, function (i) { metric = i; render(); });
    var key = v.pick ? metric : sortCol < 0 ? null : cols[sortCol];

    // Overall score: each column rescaled to 0 (best) – 1 (worst) over the methods with a result, then averaged.
    var range = cols.map(function (k) {
      var vals = v.methods.map(function (m) { return m.value(k); }).filter(function (x) { return x != null; });
      return [Math.min.apply(null, vals), Math.max.apply(null, vals)];
    });
    function overall(m) {
      var sum = 0;
      for (var c = 0; c < cols.length; c++) {
        var x = m.value(cols[c]);
        if (x == null) return null;
        var t = (x - range[c][0]) / (range[c][1] - range[c][0] || 1);
        sum += v.lower[cols[c]] ? t : 1 - t;
      }
      return sum / cols.length;
    }
    function score(m) { return key == null ? overall(m) : m.value(key); }
    var lowerKey = key == null ? true : v.lower[key];

    title.textContent = v.pick ? "Oxford Spires reconstruction" : v.title;

    var ok = v.methods.filter(function (m) { return score(m) != null; });
    var failed = v.methods.filter(function (m) { return score(m) == null; });
    ok.sort(function (a, b) {
      if (a.ours !== b.ours) return a.ours ? -1 : 1; // VIStream always leads (the user, 2026-11-24)
      return lowerKey ? score(a) - score(b) : score(b) - score(a);
    });
    var max = cols.map(function (k) {
      var mx = Math.max.apply(null, v.methods.map(function (m) { return m.value(k) == null ? 0 : m.value(k); }));
      return !v.lower[k] && mx < 1 ? 1 : mx; // F1 is a fraction: keep the full 0–1 scale
    });

    chart.innerHTML = "";
    chart.style.setProperty("--n", cols.length);
    var anyFailed = false;

    var head = el("div", "bench-row bench-head-row");
    if (v.pick) {
      head.appendChild(el("div", "bench-colhead bench-col-name", "Method"));
    } else {
      var ob = el("button", "bench-colhead bench-col-name bench-sort" + (sortCol < 0 ? " is-sorted" : ""), "Method · overall ↓");
      ob.type = "button";
      ob.title = "Sort by the overall score";
      ob.setAttribute("aria-pressed", sortCol < 0 ? "true" : "false");
      ob.addEventListener("click", function () { sortCol = -1; render(); });
      head.appendChild(ob);
    }
    cols.forEach(function (k, c) {
      var label = v.metrics[k] + (v.units[k] ? " [" + v.units[k] + "]" : "") + (v.lower[k] ? " ↓" : " ↑");
      if (v.pick) {
        head.appendChild(el("div", "bench-colhead bench-col-track", label));
      } else {
        var b = el("button", "bench-colhead bench-col-track bench-sort" + (c === sortCol ? " is-sorted" : ""), label);
        b.type = "button";
        b.title = "Sort by " + v.metrics[k].toLowerCase();
        b.setAttribute("aria-pressed", c === sortCol ? "true" : "false");
        b.addEventListener("click", function () { sortCol = c; render(); });
        head.appendChild(b);
      }
    });
    head.appendChild(el("div", "bench-colhead bench-count", v.countLabel));
    chart.appendChild(head);

    ok.concat(failed).forEach(function (m) {
      var allFailed = cols.every(function (k) { return m.value(k) == null; });
      if (allFailed) anyFailed = true;
      var row = el("div", "bench-row" + (m.ours ? " is-ours" : "") + (allFailed ? " is-failed" : ""));
      row.setAttribute("role", "listitem");
      row.tabIndex = 0;
      var name = el("div", "bench-name");
      var method = el("span", "bench-method", m.name);
      if (v.marks[m.name]) method.appendChild(el("sup", "bench-mark", "†"));
      name.appendChild(method);
      name.appendChild(el("span", "bench-group", GROUP[m.group]));
      row.appendChild(name);

      if (allFailed) {
        var fail = el("div", "bench-track bench-track-fail");
        fail.appendChild(el("span", "bench-x", "×"));
        fail.setAttribute("aria-label", "Failed on every sequence");
        row.appendChild(fail);
      } else {
        cols.forEach(function (k, c) {
          var track = el("div", "bench-track");
          var val = m.value(k);
          if (val == null) {
            track.appendChild(el("span", "bench-fail", "×"));
          } else {
            var bar = el("span", "bench-bar");
            // Leave room for the value label so every bar keeps its true length.
            bar.style.width = "calc((100% - var(--label-room)) * " + Math.max(0.006, val / max[c]).toFixed(4) + ")";
            track.appendChild(bar);
            track.appendChild(el("span", "bench-value", fmt(val, v.units[k], v.decimals[k])));
          }
          row.appendChild(track);
        });
      }
      row.appendChild(el("div", "bench-count", m.count));

      row.addEventListener("mouseenter", function () { showTip(m, v, row); });
      row.addEventListener("focus", function () { showTip(m, v, row); });
      row.addEventListener("mouseleave", hideTip);
      row.addEventListener("blur", hideTip);
      chart.appendChild(row);
    });

    note.innerHTML = "";
    note.appendChild(el("span", null, v.note));
    if (!v.pick) note.appendChild(el("span", "bench-note-item",
      "Overall: each error rescaled to 0 (best) – 1 (worst) across methods, then averaged. Click a column title to sort by it."));
    if (anyFailed) {
      var f = el("span", "bench-note-item");
      f.appendChild(el("i", "sw failed"));
      f.appendChild(document.createTextNode("Failed on every sequence"));
      note.appendChild(f);
    }
    Object.keys(v.marks).forEach(function (name) {
      note.appendChild(el("span", "bench-note-item", "† " + v.marks[name]));
    });
    hideTip();
  }

  function showTip(m, v, row) {
    tip.innerHTML = "";
    tip.appendChild(el("p", "bench-tip-title", m.name));
    var list = el("dl");
    if (m.rows) {
      m.rows.forEach(function (d) {
        list.appendChild(el("dt", null, d.label));
        var text = d.a == null ? "failed"
          : fmt(d.a, v.units[0], v.decimals[0]) + " · " + fmt(d.b, v.units[1], v.decimals[1]) + (d.failed ? " (failed)" : "");
        if (d.succ) text += " · " + d.succ + " ok";
        list.appendChild(el("dd", d.failed || d.a == null ? "is-failed" : null, text));
      });
    } else {
      v.metrics.forEach(function (name, k) {
        list.appendChild(el("dt", null, name));
        list.appendChild(el("dd", null, fmt(m.value(k), v.units[k], v.decimals[k])));
      });
    }
    tip.appendChild(list);
    tip.hidden = false;
    var box = root.getBoundingClientRect(), r = row.getBoundingClientRect();
    var left = Math.min(r.left - box.left + 12, box.width - tip.offsetWidth - 8);
    tip.style.top = (r.bottom - box.top + 6) + "px";
    tip.style.left = Math.max(8, left) + "px";
  }

  function hideTip() { tip.hidden = true; }

  fetch(root.getAttribute("data-src"))
    .then(function (r) { return r.json(); })
    .then(function (json) { data = json; buildViews(); render(); })
    .catch(function () { chart.textContent = "Could not load the benchmark data."; });
})();
