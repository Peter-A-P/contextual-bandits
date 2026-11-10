/* The page's charts, drawn from data.json and nothing else.
 *
 * data.json is written by `fairshare report` from the same results/ that fill the README's
 * tables, so the page and the repository cannot disagree. Every mean and interval here was
 * computed there; this file only places them.
 *
 * No framework and no charting library: every chart is SVG built with the DOM API, so the
 * content security policy can forbid inline scripts and styles outright. Colours live in
 * style.css, never here, which is what lets one palette follow the page into dark mode.
 * Text from data reaches the page only through textContent.
 */
"use strict";

(function () {
  var NS = "http://www.w3.org/2000/svg";
  var WIDTH = 880; /* 440 on a narrow screen, set by size() before each drawing */
  var FAMILY_LABEL = { lightgbm: "LightGBM model", logistic: "logistic model" };
  var state = { family: "lightgbm", campaign: 0 };
  var DATA = null;

  /* Small DOM helpers ---------------------------------------------------------- */

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) { for (var key in attrs) { node.setAttribute(key, attrs[key]); } }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function svg(tag, attrs, text) {
    var node = document.createElementNS(NS, tag);
    if (attrs) { for (var key in attrs) { node.setAttribute(key, String(attrs[key])); } }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function byId(id) { return document.getElementById(id); }

  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } return node; }

  function isNumber(value) { return typeof value === "number" && isFinite(value); }

  /* Formatting ----------------------------------------------------------------- */

  function count(v) { return isNumber(v) ? Math.round(v).toLocaleString("en-CA") : "n/a"; }
  function signedPct(v, d) { return isNumber(v) ? (Math.abs(v) < 1e-9 ? "" : v > 0 ? "+" : "") + (v * 100).toFixed(d === undefined ? 0 : d) + "%" : "n/a"; }
  function pct(v, d) { return isNumber(v) ? (v * 100).toFixed(d === undefined ? 1 : d) + "%" : "n/a"; }
  function points(v) { return (Math.abs(v) < 1e-9 ? "" : v > 0 ? "+" : "") + v.toFixed(2); }
  function ratio(v) { return v.toFixed(2); }

  /* Scales ---------------------------------------------------------------------- */

  function linear(domain, range) {
    var f = function (v) { return range[0] + (v - domain[0]) / (domain[1] - domain[0]) * (range[1] - range[0]); };
    f.domain = domain;
    f.range = range;
    return f;
  }

  function ticks(lo, hi, wanted) {
    var span = hi - lo;
    var step = Math.pow(10, Math.floor(Math.log(span / wanted) / Math.LN10));
    var err = span / wanted / step;
    if (err >= 7.5) { step *= 10; } else if (err >= 3.5) { step *= 5; } else if (err >= 1.5) { step *= 2; }
    var out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) { out.push(Math.round(v * 1e9) / 1e9); }
    return out;
  }

  /* The chart's name is aria-label on role="img"; no SVG <title>, which would follow the
     pointer over the whole chart. */
  function frame(height, title) {
    return svg("svg", { viewBox: "0 0 " + WIDTH + " " + height, role: "img", "aria-label": title, preserveAspectRatio: "xMidYMid meet" });
  }

  function legend(target, items) {
    var node = clear(byId(target));
    items.forEach(function (item) {
      var entry = el("span", { "class": "legend-item" });
      entry.appendChild(el("span", { "class": "swatch " + item[0], "aria-hidden": "true" }));
      entry.appendChild(document.createTextNode(item[1]));
      node.appendChild(entry);
    });
  }

  function hover(mark, readout, text) {
    var show = function () { byId(readout).textContent = text; };
    mark.setAttribute("tabindex", "0");
    mark.setAttribute("aria-label", text);
    mark.addEventListener("mouseenter", show);
    mark.addEventListener("focus", show);
    mark.addEventListener("click", show);
  }

  /* One row per item, each with one or more dots and their interval whiskers, against an
     axis with optional reference lines. Rows: {label, marks: [{mean, low, high, cls}], note,
     text}. The whole row is a hover target, wider than the dots. On a narrow screen the label
     sits above its row, so the plot keeps the full width and the type stays readable. */
  function dotRows(target, readout, rows, opts) {
    var narrow = WIDTH < 600;
    var lift = narrow ? 18 : 0;
    var rowH = (opts.rowH || 30) + lift, top = 18;
    var left = narrow ? 14 : (opts.left || 230);
    var right = WIDTH - (narrow ? 14 : (opts.rightPad || 24));
    var height = top + rows.length * rowH + 34;
    var x = linear(opts.domain, [left, right]);
    var root = frame(height, opts.title);
    rows.forEach(function (r, i) {
      if (i % 2 === 1) { root.appendChild(svg("rect", { x: 0, y: top + i * rowH, width: WIDTH, height: rowH, "class": "row-stripe" })); }
    });
    ticks(opts.domain[0], opts.domain[1], narrow ? 4 : (opts.ticks || 6)).forEach(function (v) {
      root.appendChild(svg("line", { x1: x(v), x2: x(v), y1: top - 6, y2: height - 26, "class": "gridline" }));
      root.appendChild(svg("text", { x: x(v), y: height - 10, "text-anchor": "middle", "class": "tick" }, opts.tick(v)));
    });
    (opts.bands || []).forEach(function (b) {
      root.appendChild(svg("rect", { x: x(b.low), y: top - 6, width: Math.max(1, x(b.high) - x(b.low)), height: height - 20 - top, "class": "band truth-band" }));
      root.appendChild(svg("line", { x1: x(b.mean), x2: x(b.mean), y1: top - 6, y2: height - 26, "class": "truth-line" }));
    });
    (opts.refs || []).forEach(function (ref) {
      root.appendChild(svg("line", { x1: x(ref.value), x2: x(ref.value), y1: top - 10, y2: height - 26, "class": ref.cls || "nominal" }));
      if (ref.label) {
        root.appendChild(svg("text", { x: x(ref.value) + 5, y: top - 2, "class": "zero-label halo" }, ref.label));
      }
    });
    rows.forEach(function (r, i) {
      var rowTop = top + i * rowH;
      var y = rowTop + lift + (rowH - lift) / 2;
      if (narrow) {
        root.appendChild(svg("text", { x: left, y: rowTop + 15, "class": "row-label halo" + (r.strong ? "" : " faint") }, r.label));
      } else {
        root.appendChild(svg("text", { x: left - 12, y: y + 4, "text-anchor": "end", "class": "row-label" + (r.strong ? "" : " faint") }, r.label));
      }
      var n = r.marks.length;
      r.marks.forEach(function (m, k) {
        var dy = n > 1 ? (k - (n - 1) / 2) * 7 : 0;
        if (isNumber(m.low) && isNumber(m.high)) {
          root.appendChild(svg("line", { x1: x(m.low), x2: x(m.high), y1: y + dy, y2: y + dy, "class": "whisker " + (m.cls || "") }));
        }
        if (isNumber(m.mean)) {
          root.appendChild(svg("circle", { cx: x(m.mean), cy: y + dy, r: 5, "class": "dot " + (m.cls || "") }));
        }
      });
      if (r.note) {
        if (narrow) {
          root.appendChild(svg("text", { x: r.noteAt === "left" ? left : right, y: r.noteAt === "left" ? y + 4 : rowTop + 15, "text-anchor": r.noteAt === "left" ? "start" : "end", "class": "row-note halo" }, r.note));
        } else {
          root.appendChild(svg("text", { x: r.noteAt === "left" ? left + 6 : right + 10, y: y + 4, "class": "row-note halo" }, r.note));
        }
      }
      var hit = svg("rect", { x: 0, y: rowTop, width: WIDTH, height: rowH, "class": "catcher row-hit" });
      root.appendChild(hit);
      hover(hit, readout, r.text);
    });
    clear(byId(target)).appendChild(root);
  }

  function extent(values, pad) {
    var lo = Math.min.apply(null, values), hi = Math.max.apply(null, values);
    var p = (hi - lo) * (pad || 0.06);
    return [lo - p, hi + p];
  }

  /* Switches -------------------------------------------------------------------- */

  function seg(node, options, current, onPick) {
    clear(node);
    options.forEach(function (o) {
      var b = el("button", { type: "button", "aria-pressed": String(o[0] === current) }, o[1]);
      b.addEventListener("click", function () { onPick(o[0]); });
      node.appendChild(b);
    });
  }

  function modelSwitches() {
    var nodes = document.querySelectorAll(".model-switch");
    for (var i = 0; i < nodes.length; i++) {
      seg(nodes[i], [["lightgbm", "LightGBM outcome model"], ["logistic", "Logistic outcome model"]], state.family, function (f) {
        state.family = f;
        modelSwitches();
        drawModelCharts();
      });
    }
  }

  /* The charts -------------------------------------------------------------------- */

  function drawOpe() {
    var panels = DATA.ope;
    seg(byId("ope-campaign"), panels.map(function (p, i) { return [i, p.campaign + " campaign"]; }), state.campaign, function (i) {
      state.campaign = i;
      drawOpe();
    });
    var p = panels[state.campaign];
    var all = [0];
    panels.forEach(function (q) {
      all.push(q.truth.low, q.truth.high);
      q.estimators.forEach(function (e) { all.push(e.low, e.high); });
    });
    var rows = p.estimators.map(function (e) {
      return {
        label: e.label,
        marks: [{ mean: e.mean, low: e.low, high: e.high, cls: "s0" }],
        text: p.campaign + ", " + e.label + ": estimated gain " + signedPct(e.mean) + " (95% interval " + signedPct(e.low) + " to " + signedPct(e.high) + "); true gain " + signedPct(p.truth.mean)
      };
    });
    dotRows("ope-chart", "ope-readout", rows, {
      title: "Each estimator's estimated gain of Thompson sampling over random recommendation, " + p.campaign + " campaign, against the true gain",
      domain: extent(all, 0.04), left: 130, tick: function (v) { return signedPct(v); },
      refs: [{ value: 0, cls: "nominal", label: "no gain" }],
      bands: [p.truth]
    });
    legend("ope-legend", [["solid sw-s0", "estimated gain, with its interval"], ["block sw-band", "true gain, with its interval"], ["dashed sw-faint", "no gain"]]);
  }

  function drawRace() {
    var race = DATA.race[state.family];
    var rounds = race.rounds;
    var CLS = { "linear-thompson": "s0", "thompson": "s2", "neural-linear": "s1" };
    var narrow = WIDTH < 600;
    var left = narrow ? 44 : 70, right = WIDTH - (narrow ? 12 : 24), top = 20, height = narrow ? 300 : 330, bottom = height - 34;
    var vals = [0];
    race.series.forEach(function (s) { vals = vals.concat(s.low, s.high); });
    var y = linear(extent(vals, 0.05), [bottom, top]);
    var x = linear([0, rounds[rounds.length - 1]], [left, right]);
    var root = frame(height, "Visits each learner has earned above the fixed test, by send, " + FAMILY_LABEL[state.family]);
    ticks(y.domain[0], y.domain[1], 6).forEach(function (v) {
      root.appendChild(svg("line", { x1: left, x2: right, y1: y(v), y2: y(v), "class": "gridline" }));
      root.appendChild(svg("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end", "class": "tick" }, count(v)));
    });
    ticks(0, rounds[rounds.length - 1], narrow ? 4 : 5).forEach(function (v) {
      root.appendChild(svg("text", { x: x(v), y: height - 12, "text-anchor": x(v) > right - 12 ? "end" : "middle", "class": "tick" }, v === 0 ? "0" : count(v / 1000) + "k"));
    });
    root.appendChild(svg("text", { x: left, y: 12, "class": "axis-title" }, "Visits ahead of the fixed test"));
    root.appendChild(svg("line", { x1: left, x2: right, y1: y(0), y2: y(0), "class": "zero" }));
    root.appendChild(svg("text", { x: right - 4, y: y(0) - 6, "text-anchor": "end", "class": "zero-label halo" }, "level with the fixed test"));
    race.series.forEach(function (s) {
      var band = "";
      for (var i = 0; i < rounds.length; i++) { band += (i ? "L" : "M") + x(rounds[i]).toFixed(1) + "," + y(s.high[i]).toFixed(1); }
      for (var j = rounds.length - 1; j >= 0; j--) { band += "L" + x(rounds[j]).toFixed(1) + "," + y(s.low[j]).toFixed(1); }
      root.appendChild(svg("path", { d: band + "Z", "class": "band " + CLS[s.policy] }));
    });
    race.series.forEach(function (s) {
      var d = "";
      for (var i = 0; i < rounds.length; i++) { d += (i ? "L" : "M") + x(rounds[i]).toFixed(1) + "," + y(s.mean[i]).toFixed(1); }
      root.appendChild(svg("path", { d: d, "class": "series " + CLS[s.policy] }));
    });
    var cursor = svg("line", { x1: 0, x2: 0, y1: top, y2: bottom, "class": "cursor", visibility: "hidden" });
    root.appendChild(cursor);
    var catcher = svg("rect", { x: left, y: top, width: right - left, height: bottom - top, "class": "catcher", fill: "transparent", tabindex: "0", "aria-label": "Move along the chart to read each learner's lead" });
    root.appendChild(catcher);
    function show(i) {
      i = Math.max(0, Math.min(rounds.length - 1, i));
      cursor.setAttribute("x1", x(rounds[i]));
      cursor.setAttribute("x2", x(rounds[i]));
      cursor.setAttribute("visibility", "visible");
      var out = clear(byId("race-readout"));
      out.appendChild(el("span", { "class": "when" }, "After " + count(rounds[i]) + " sends"));
      race.series.forEach(function (s) {
        var pair = el("span", { "class": "pair" });
        pair.appendChild(el("span", { "class": "key" }, s.label + " "));
        pair.appendChild(document.createTextNode(count(s.mean[i]) + " (" + count(s.low[i]) + " to " + count(s.high[i]) + ")"));
        out.appendChild(pair);
      });
      state.raceAt = i;
    }
    function at(evt) {
      var box = root.getBoundingClientRect();
      var px = (evt.clientX - box.left) / box.width * WIDTH;
      var r = (px - left) / (right - left) * rounds[rounds.length - 1];
      var best = 0;
      for (var i = 0; i < rounds.length; i++) { if (Math.abs(rounds[i] - r) < Math.abs(rounds[best] - r)) { best = i; } }
      show(best);
    }
    catcher.addEventListener("mousemove", at);
    catcher.addEventListener("click", at);
    catcher.addEventListener("keydown", function (e) {
      var i = state.raceAt === undefined ? 0 : state.raceAt;
      if (e.key === "ArrowRight") { show(i + 1); e.preventDefault(); }
      if (e.key === "ArrowLeft") { show(i - 1); e.preventDefault(); }
    });
    catcher.addEventListener("focus", function () { show(state.raceAt === undefined ? rounds.length - 1 : state.raceAt); });
    clear(byId("race-chart")).appendChild(root);
    legend("race-legend", race.series.map(function (s) { return ["solid sw-" + CLS[s.policy], s.label]; }));
  }

  function drawRegret() {
    var rows = DATA.regret[state.family].filter(function (r) { return r.policy !== "uniform"; });
    var fixed = rows.filter(function (r) { return r.policy === "fixed-test"; })[0];
    var vals = [0];
    rows.forEach(function (r) { vals.push(r.high); });
    dotRows("regret-chart", "regret-readout", rows.map(function (r) {
      return {
        label: r.label, strong: r.policy === "fixed-test" || r.policy === "linear-thompson",
        marks: [{ mean: r.mean, low: r.low, high: r.high, cls: r.policy === "fixed-test" ? "ref" : "s0" }],
        text: r.label + ", " + FAMILY_LABEL[state.family] + ": " + count(r.mean) + " visits lost (95% interval " + count(r.low) + " to " + count(r.high) + ")"
      };
    }), {
      title: "Visits lost over the whole run by each policy, " + FAMILY_LABEL[state.family],
      domain: [0, Math.max.apply(null, vals) * 1.05], tick: count,
      refs: [{ value: fixed.mean, cls: "nominal", label: "fixed test" }]
    });
  }

  function drawReplay() {
    var vals = [];
    DATA.replay.forEach(function (r) { vals.push(r.replay.low, r.replay.high, r.lightgbm.low, r.lightgbm.high, r.logistic.low, r.logistic.high); });
    dotRows("replay-chart", "replay-readout", DATA.replay.map(function (r) {
      return {
        label: r.label, rowH: 34,
        marks: [
          { mean: r.replay.mean, low: r.replay.low, high: r.replay.high, cls: "ink" },
          { mean: r.lightgbm.mean, low: r.lightgbm.low, high: r.lightgbm.high, cls: "s0" },
          { mean: r.logistic.mean, low: r.logistic.low, high: r.logistic.high, cls: "s2" }
        ],
        text: r.label + ": real responses " + pct(r.replay.mean, 2) + ", simulator " + pct(r.lightgbm.mean, 2) + " (LightGBM) and " + pct(r.logistic.mean, 2) + " (logistic)"
      };
    }), {
      title: "Visit rate per policy on real responses and in the simulator under each outcome model",
      domain: extent(vals, 0.05), rowH: 34, tick: function (v) { return pct(v, 1); }
    });
    legend("replay-legend", [["solid sw-ink", "real responses (replay)"], ["solid sw-s0", "simulator, LightGBM model"], ["solid sw-s2", "simulator, logistic model"]]);
  }

  function drawObd() {
    var rows = DATA.obd;
    var uniform = rows.filter(function (r) { return r.policy === "uniform"; })[0];
    var vals = [0];
    rows.forEach(function (r) { vals.push(r.high); });
    dotRows("obd-chart", "obd-readout", rows.map(function (r) {
      return {
        label: r.label, strong: r.policy === "linucb",
        marks: [{ mean: r.mean, low: r.low, high: r.high, cls: r.policy === "uniform" ? "ref" : "s0" }],
        text: r.label + ": " + pct(r.mean, 3) + " clicks per impression (95% interval " + pct(r.low, 3) + " to " + pct(r.high, 3) + ")"
      };
    }), {
      title: "Replay click rate per policy on the Open Bandit Dataset",
      domain: [0, Math.max.apply(null, vals) * 1.08], tick: function (v) { return pct(v, 1); },
      refs: [{ value: uniform.mean, cls: "nominal", label: "random" }]
    });
  }

  function drawBurden() {
    var rows = DATA.burden[state.family];
    var vals = [0.4, 1.0];
    rows.forEach(function (r) { vals.push(r.low, r.high); });
    dotRows("burden-chart", "burden-readout", rows.map(function (r) {
      return {
        label: r.label, strong: r.policy === "linear-thompson",
        marks: [{ mean: r.mean, low: r.low, high: r.high, cls: r.mean > 1 ? "s1" : "s0" }],
        text: r.label + ", " + FAMILY_LABEL[state.family] + ": rural burden " + ratio(r.mean) + " (95% interval " + ratio(r.low) + " to " + ratio(r.high) + ")"
      };
    }), {
      title: "Rural customers' burden ratio under each policy, " + FAMILY_LABEL[state.family],
      domain: extent(vals, 0.04), tick: function (v) { return v.toFixed(1); },
      refs: [{ value: 1, cls: "nominal", label: "fair share" }]
    });
  }

  function drawFixes() {
    var rows = DATA.fixes[state.family];
    var vals = [1.0];
    rows.forEach(function (r) { vals.push(r.low, r.high); });
    dotRows("fixes-chart", "fixes-readout", rows.map(function (r) {
      var cost = r.cost ? "+" + count(r.cost.mean) + " visits" : "the baseline";
      return {
        label: r.label, strong: r.kind === "simulate",
        marks: [{ mean: r.mean, low: r.low, high: r.high, cls: r.kind === "simulate" ? "ref" : "s1" }],
        note: cost,
        text: r.label + ", " + FAMILY_LABEL[state.family] + ": rural burden " + ratio(r.mean) + " (95% interval " + ratio(r.low) + " to " + ratio(r.high) + ")" + (r.cost ? "; cost " + count(r.cost.mean) + " visits (" + count(r.cost.low) + " to " + count(r.cost.high) + ")" : "")
      };
    }), {
      title: "Rural burden ratio under each fix tried, and what each cost, " + FAMILY_LABEL[state.family],
      domain: extent(vals, 0.06), left: 270, rightPad: 120, tick: function (v) { return v.toFixed(1); },
      refs: [{ value: 1, cls: "nominal", label: "fair share" }]
    });
  }

  function drawShifts() {
    var rows = DATA.shifts[state.family];
    var vals = [0];
    rows.forEach(function (r) { if (isNumber(r.fatigue.high)) { vals.push(r.fatigue.high); } });
    dotRows("shift-chart", "shift-readout", rows.map(function (r) {
      var f = r.fatigue;
      var never = f.median === null;
      return {
        label: r.label, strong: r.policy === "change-detect-thompson",
        marks: never ? [] : [{ mean: f.median, low: f.low, high: f.high, cls: r.policy === "linear-thompson" ? "ref" : "s0" }],
        note: never ? "never noticed, on every run" : f.censored_text + " never",
        noteAt: never ? "left" : "right",
        text: r.label + ", " + FAMILY_LABEL[state.family] + ": " + (never ? "never noticed the fatigue" : "median lag " + count(f.median) + " sends (95% interval " + count(f.low) + " to " + count(f.high) + "); never noticed on " + f.censored_text + " of runs")
      };
    }), {
      title: "Sends until most affected customers get the new best email, per policy, " + FAMILY_LABEL[state.family],
      domain: [0, Math.max.apply(null, vals) * 1.05], left: 330, rightPad: 90, tick: function (v) { return v === 0 ? "0" : count(v / 1000) + "k"; }
    });
  }

  function drawGate() {
    var g = DATA.gate;
    var vals = [g.margin, 0];
    g.rows.forEach(function (r) { vals.push(r.gate.high, r.seeds.high, r.seeds.low); });
    dotRows("gate-chart", "gate-readout", g.rows.map(function (r) {
      return {
        label: r.label + ", " + (r.family === "lightgbm" ? "LightGBM" : "logistic"),
        marks: [
          { mean: r.gate.mean, low: r.gate.low, high: r.gate.high, cls: "s2" },
          { mean: r.seeds.mean, low: r.seeds.low, high: r.seeds.high, cls: "s0 thick" }
        ],
        note: r.verdict,
        text: r.label + ", " + FAMILY_LABEL[r.family] + ": " + points(r.seeds.mean) + " points (over runs " + points(r.seeds.low) + " to " + points(r.seeds.high) + "; gate " + points(r.gate.low) + " to " + points(r.gate.high) + "): " + r.verdict
      };
    }), {
      title: "Each learner's visit rate minus the fixed test's, with the gate's interval and the interval over runs",
      domain: extent(vals, 0.08), left: 290, rightPad: 60, rowH: 36, tick: function (v) { return points(v).replace(/0$/, ""); },
      refs: [{ value: g.margin, cls: "margin", label: "margin" }, { value: 0, cls: "nominal", label: "" }]
    });
    legend("gate-legend", [["solid sw-s2", "the gate's interval, by contact"], ["solid sw-s0", "interval over runs"], ["dashed sw-warn", "the margin"]]);
  }

  function drawModelCharts() {
    drawRace();
    drawRegret();
    drawBurden();
    drawFixes();
    drawShifts();
  }

  /* Loading ------------------------------------------------------------------------ */

  function fail(message) {
    var box = byId("failure");
    if (box) { box.textContent = message; box.hidden = false; }
  }

  function size() {
    var main = document.querySelector("main");
    WIDTH = main && main.clientWidth < 600 ? 440 : 880;
  }

  function drawAll() {
    size();
    modelSwitches();
    drawOpe();
    drawModelCharts();
    drawReplay();
    drawObd();
    drawGate();
  }

  function draw(data) {
    DATA = data;
    drawAll();
    var last = WIDTH, timer = null;
    window.addEventListener("resize", function () {
      clearTimeout(timer);
      timer = setTimeout(function () {
        size();
        if (WIDTH !== last) { last = WIDTH; drawAll(); }
      }, 150);
    });
  }

  fetch("data.json", { cache: "no-cache" })
    .then(function (response) {
      if (!response.ok) { throw new Error("data.json: HTTP " + response.status); }
      return response.json();
    })
    .then(draw)
    .catch(function (error) {
      fail("The charts could not load (" + error.message + "). Every number is also in the repository's README.");
    });
})();
