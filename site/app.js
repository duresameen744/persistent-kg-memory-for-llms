// Charts for the results page. All numbers are copied from results/tables/ALL_RESULTS.md.
(function () {
  "use strict";

  var SYSTEMS = [
    { id: "vanilla", name: "No memory", cls: "1" },
    { id: "rag", name: "Vector RAG", cls: "2" },
    { id: "kg_basic", name: "KG basic", cls: "3" },
    { id: "kg_enhanced", name: "KG enhanced", cls: "4" },
    { id: "kg_hybrid", name: "KG hybrid", cls: "5" }
  ];

  // accuracy (contains) [lo, hi] of the 95% bootstrap CI
  var ACC = [
    { name: "Synthetic", n: 458, max: 0.8, step: 0.2, v: {
      vanilla: [0.162, 0.129, 0.194], rag: [0.474, 0.428, 0.517], kg_basic: [0.622, 0.579, 0.666],
      kg_enhanced: [0.688, 0.642, 0.729], kg_hybrid: [0.697, 0.653, 0.738] } },
    { name: "HotpotQA", n: 300, max: 0.4, step: 0.1, v: {
      vanilla: [0.163, 0.120, 0.207], rag: [0.307, 0.257, 0.360], kg_basic: [0.260, 0.213, 0.310],
      kg_enhanced: [0.260, 0.210, 0.313], kg_hybrid: [0.257, 0.210, 0.303] } },
    { name: "LoCoMo", n: 1540, max: 0.12, step: 0.03, v: {
      vanilla: [0.006, 0.003, 0.011], rag: [0.090, 0.075, 0.105], kg_basic: [0.044, 0.035, 0.055],
      kg_enhanced: [0.032, 0.024, 0.042], kg_hybrid: [0.085, 0.071, 0.101] } },
    { name: "LongMemEval (15-question subset)", n: 15, max: 0.4, step: 0.1, v: {
      vanilla: [0.067, 0.0, 0.2], rag: [0.067, 0.0, 0.2], kg_basic: [0.133, 0.0, 0.333],
      kg_enhanced: [0.133, 0.0, 0.333], kg_hybrid: [0.067, 0.0, 0.2] } }
  ];

  // synthetic accuracy by question type
  var CATS = [
    { name: "Current value", n: 70, v: { vanilla: 0.329, rag: 0.214, kg_basic: 0.614, kg_enhanced: 0.900, kg_hybrid: 0.929 } },
    { name: "Past value", n: 70, v: { vanilla: 0.143, rag: 0.629, kg_basic: 0.771, kg_enhanced: 0.900, kg_hybrid: 0.914 } },
    { name: "When it changed", n: 50, v: { vanilla: 0.000, rag: 0.440, kg_basic: 0.500, kg_enhanced: 0.520, kg_hybrid: 0.540 } },
    { name: "Single-fact recall", n: 130, v: { vanilla: 0.062, rag: 0.715, kg_basic: 0.954, kg_enhanced: 0.946, kg_hybrid: 0.954 } },
    { name: "Contradiction", n: 30, v: { vanilla: 0.433, rag: 0.933, kg_basic: 1.000, kg_enhanced: 1.000, kg_hybrid: 1.000 } },
    { name: "Multi-hop", n: 108, v: { vanilla: 0.185, rag: 0.139, kg_basic: 0.083, kg_enhanced: 0.093, kg_hybrid: 0.083 } }
  ];
  var CAT_SYSTEMS = ["rag", "kg_basic", "kg_enhanced"];

  var NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, attrs) {
    var t = el("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function f3(x) { return x.toFixed(3); }
  function sys(id) { return SYSTEMS.filter(function (s) { return s.id === id; })[0]; }

  // a horizontal bar whose data end (right) is rounded and whose baseline end is square
  function barPath(x0, x1, y, h, r) {
    var w = x1 - x0;
    if (w <= 0) return "";
    r = Math.min(r, w, h / 2);
    return "M" + x0 + "," + y + "H" + (x1 - r) + "Q" + x1 + "," + y + " " + x1 + "," + (y + r) +
      "V" + (y + h - r) + "Q" + x1 + "," + (y + h) + " " + (x1 - r) + "," + (y + h) + "H" + x0 + "Z";
  }

  // ---------------------------------------------------------------- tooltip
  var tip = document.getElementById("tip");
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    var pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    var x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tip.hidden = true; }

  function legend(id, ids) {
    var box = document.getElementById(id);
    ids.forEach(function (sid) {
      var s = sys(sid);
      var span = document.createElement("span");
      span.innerHTML = '<i class="sw s' + s.cls + '"></i>' + s.name;
      box.appendChild(span);
    });
  }

  function axis(svg, L, W, R, yTop, yBottom, max, step) {
    var g = el("g", { class: "axis" }, svg);
    var x = function (v) { return L + (v / max) * (W - L - R); };
    for (var v = 0; v <= max + 1e-9; v += step) {
      var xv = x(v);
      el("line", { class: v === 0 ? "baseline" : "gridline", x1: xv, x2: xv, y1: yTop, y2: yBottom }, g);
      txt(g, xv, yBottom + 14, v === 0 ? "0" : String(parseFloat(v.toFixed(2))).replace(/^0/, ""), { "text-anchor": "middle" });
    }
    return x;
  }

  // ---------------------------------------------------------------- accuracy small multiples
  function drawAccuracy() {
    var host = document.getElementById("chart-acc");
    host.innerHTML = "";
    ACC.forEach(function (d) {
      var panel = document.createElement("div");
      panel.className = "panel";
      panel.innerHTML = "<h3>" + d.name + "</h3><p class='n'>" + d.n.toLocaleString("en") + " questions</p>";
      host.appendChild(panel);

      var W = Math.max(280, Math.round(panel.clientWidth)), L = 92, R = 44, top = 6, rowH = 28, barH = 14;
      var H = top + SYSTEMS.length * rowH + 22;
      var svg = el("svg", { class: "chart", viewBox: "0 0 " + W + " " + H, "aria-hidden": "true" }, panel);
      var yBottom = top + SYSTEMS.length * rowH;
      var x = axis(svg, L, W, R, top - 4, yBottom, d.max, d.step);
      var rows = [];

      SYSTEMS.forEach(function (s, i) {
        var v = d.v[s.id], y = top + i * rowH + (rowH - barH) / 2, cy = y + barH / 2;
        var g = el("g", { class: "row" }, svg);
        rows.push(g);
        txt(g, L - 8, cy + 4, s.name, { "text-anchor": "end" });
        el("path", { class: "bar f" + s.cls, d: barPath(x(0), x(v[0]), y, barH, 4) }, g);
        var lo = x(v[1]), hi = x(v[2]);
        el("line", { class: "ci", x1: lo, x2: hi, y1: cy, y2: cy }, g);
        el("line", { class: "ci", x1: lo, x2: lo, y1: cy - 4, y2: cy + 4 }, g);
        el("line", { class: "ci", x1: hi, x2: hi, y1: cy - 4, y2: cy + 4 }, g);
        txt(g, Math.max(x(v[0]), hi) + 6, cy + 4, f3(v[0]));
        var hit = el("rect", { class: "hit", x: 0, y: top + i * rowH, width: W, height: rowH }, g);
        var html = "<b>" + s.name + " · " + d.name + "</b>Accuracy " + f3(v[0]) +
          "<br><span class='k'>95% CI</span> " + f3(v[1]) + " – " + f3(v[2]) +
          "<br><span class='k'>n =</span> " + d.n.toLocaleString("en");
        ["mouseover", "mousemove"].forEach(function (ev) { hit.addEventListener(ev, function (e) {
          rows.forEach(function (r) { r.classList.toggle("dim", r !== g); });
          showTip(e, html);
        }); });
        hit.addEventListener("mouseleave", function () {
          rows.forEach(function (r) { r.classList.remove("dim"); });
          hideTip();
        });
      });
    });

    var t = document.getElementById("table-acc");
    var head = "<thead><tr><th scope='col'>System</th>" + ACC.map(function (d) {
      return "<th scope='col'>" + d.name + " (n = " + d.n.toLocaleString("en") + ")</th>";
    }).join("") + "</tr></thead>";
    var body = "<tbody>" + SYSTEMS.map(function (s) {
      return "<tr><th scope='row'>" + s.name + "</th>" + ACC.map(function (d) {
        var v = d.v[s.id];
        return "<td>" + f3(v[0]) + " [" + f3(v[1]) + ", " + f3(v[2]) + "]</td>";
      }).join("") + "</tr>";
    }).join("") + "</tbody>";
    t.innerHTML = head + body;
  }

  // ---------------------------------------------------------------- synthetic categories
  function drawCategories() {
    var host = document.getElementById("chart-cat");
    host.innerHTML = "";
    var W = Math.max(280, Math.round(host.clientWidth));
    var L = W < 500 ? 122 : 150, R = 44, top = 6, barH = 12, gap = 2, groupGap = 18;
    var groupH = CAT_SYSTEMS.length * barH + (CAT_SYSTEMS.length - 1) * gap;
    var H = top + CATS.length * (groupH + groupGap) - groupGap + 24;
    var svg = el("svg", { class: "chart", viewBox: "0 0 " + W + " " + H, "aria-hidden": "true" }, host);
    var yBottom = H - 24 + 4;
    var x = axis(svg, L, W, R, top - 4, yBottom, 1, 0.25);
    var bars = [];

    CATS.forEach(function (c, ci) {
      var gy = top + ci * (groupH + groupGap);
      txt(svg, L - 10, gy + groupH / 2 + 4, c.name, { "text-anchor": "end", class: "cat-label" });
      CAT_SYSTEMS.forEach(function (sid, si) {
        var s = sys(sid), v = c.v[sid], y = gy + si * (barH + gap);
        var g = el("g", { class: "row" }, svg);
        bars.push(g);
        el("path", { class: "bar f" + s.cls, d: barPath(x(0), x(v), y, barH, 4) }, g);
        txt(g, x(v) + 6, y + barH - 2, f3(v), { "font-size": "11" });
        var hit = el("rect", { class: "hit", x: L, y: y - gap / 2, width: W - L, height: barH + gap }, g);
        var html = "<b>" + c.name + "</b>" + s.name + ": " + f3(v) + "<br><span class='k'>n =</span> " + c.n;
        ["mouseover", "mousemove"].forEach(function (ev) { hit.addEventListener(ev, function (e) {
          bars.forEach(function (r) { r.classList.toggle("dim", r !== g); });
          showTip(e, html);
        }); });
        hit.addEventListener("mouseleave", function () {
          bars.forEach(function (r) { r.classList.remove("dim"); });
          hideTip();
        });
      });
    });

    var t = document.getElementById("table-cat");
    t.innerHTML = "<thead><tr><th scope='col'>Question type</th>" + SYSTEMS.map(function (s) {
      return "<th scope='col'>" + s.name + "</th>";
    }).join("") + "<th scope='col'>n</th></tr></thead><tbody>" + CATS.map(function (c) {
      return "<tr><th scope='row'>" + c.name + "</th>" + SYSTEMS.map(function (s) {
        return "<td>" + f3(c.v[s.id]) + "</td>";
      }).join("") + "<td>" + c.n + "</td></tr>";
    }).join("") + "</tbody>";
  }

  legend("legend-acc", SYSTEMS.map(function (s) { return s.id; }));
  legend("legend-cat", CAT_SYSTEMS);
  function drawAll() { drawAccuracy(); drawCategories(); }
  drawAll();
  var lastW = window.innerWidth, timer = null;
  window.addEventListener("resize", function () {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(timer);
    timer = setTimeout(drawAll, 150);
  });
  window.addEventListener("scroll", hideTip, { passive: true });
})();
