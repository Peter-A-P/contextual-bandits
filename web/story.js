/* The front page: a small game, and five plain charts drawn from data.json.
 *
 * The game is an illustration on made-up response rates and says so on the page. Every chart
 * is drawn from data.json, which `fairshare report` writes from the committed results; this
 * file places numbers and computes none of the project's. The full results page has its own
 * script, app.js. Colours live in style.css, and text reaches the page through textContent.
 */
"use strict";

(function () {
  var NS = "http://www.w3.org/2000/svg";
  var WIDTH = 880; /* 440 on a narrow screen */

  function byId(id) { return document.getElementById(id); }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } return node; }
  function put(node, attrs, text) {
    for (var key in attrs) { node.setAttribute(key, String(attrs[key])); }
    if (text !== undefined) { node.textContent = String(text); }
    return node;
  }
  function el(tag, attrs, text) { return put(document.createElement(tag), attrs || {}, text); }
  function svg(tag, attrs, text) { return put(document.createElementNS(NS, tag), attrs || {}, text); }
  function count(v) { return Math.round(v).toLocaleString("en-CA"); }
  function pct(v) { return Math.round(v * 100) + "%"; }

  /* ------------------------------------------------------------------ the game */

  var NAMES = ["A", "B", "C"];
  var RATES = [0.08, 0.12, 0.18]; /* made up; shuffled for every game */
  var BATCH = 100, BATCHES = 20, TEST_EACH = 2;
  var game = null;

  function shuffled(list) {
    var a = list.slice();
    for (var i = a.length - 1; i > 0; i--) {
      var j = Math.floor(Math.random() * (i + 1)), t = a[i];
      a[i] = a[j];
      a[j] = t;
    }
    return a;
  }

  /* A customer visits when their draw is under the email's rate, so every player who sends the
     same customer the same email gets the same answer. */
  function customers() {
    var out = [];
    for (var i = 0; i < BATCH * BATCHES; i++) { out.push(Math.random()); }
    return out;
  }

  function best(sent, hits) {
    var top = 0;
    for (var k = 1; k < 3; k++) {
      if (hits[k] / Math.max(1, sent[k]) > hits[top] / Math.max(1, sent[top])) { top = k; }
    }
    return top;
  }

  /* Blocks are [emails A, emails B, emails C] for each hundred, for the picture. */
  function playTest(rates, people) {
    var sent = [0, 0, 0], hits = [0, 0, 0], blocks = [], total = 0, winner = null;
    for (var b = 0; b < BATCHES; b++) {
      if (b === 3 * TEST_EACH) { winner = best(sent, hits); }
      var block = [0, 0, 0];
      for (var i = 0; i < BATCH; i++) {
        var k = winner === null ? i % 3 : winner;
        var hit = people[b * BATCH + i] < rates[k] ? 1 : 0;
        block[k]++;
        sent[k]++;
        hits[k] += hit;
        total += hit;
      }
      blocks.push(block);
    }
    return { visits: total, blocks: blocks };
  }

  /* A draw from a gamma distribution with a whole-number shape, and from it a beta draw. */
  function gamma(shape) {
    var sum = 0;
    for (var i = 0; i < shape; i++) { sum -= Math.log(1 - Math.random()); }
    return sum;
  }
  function normal() {
    return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  }
  function belief(hits, misses) {
    var a = hits + 1, b = misses + 1, n = a + b, mean = a / n;
    if (a > 25 && b > 25) { return mean + normal() * Math.sqrt(mean * (1 - mean) / (n + 1)); }
    var x = gamma(a), y = gamma(b);
    return x / (x + y);
  }

  /* Thompson sampling: for each customer, imagine a plausible rate for each email given the
     replies so far, and send the one that comes out highest. */
  function playLearner(rates, people) {
    var sent = [0, 0, 0], hits = [0, 0, 0], blocks = [], total = 0;
    for (var b = 0; b < BATCHES; b++) {
      var block = [0, 0, 0], won = [0, 0, 0];
      for (var i = 0; i < BATCH; i++) {
        var pick = 0, top = -1;
        for (var k = 0; k < 3; k++) {
          var guess = belief(hits[k], sent[k] - hits[k]);
          if (guess > top) { top = guess; pick = k; }
        }
        block[pick]++;
        if (people[b * BATCH + i] < rates[pick]) { won[pick]++; }
      }
      for (var j = 0; j < 3; j++) {
        sent[j] += block[j];
        hits[j] += won[j];
        total += won[j];
      }
      blocks.push(block);
    }
    return { visits: total, blocks: blocks };
  }

  function playPerfect(rates, people) {
    var top = rates.indexOf(Math.max.apply(null, rates));
    var total = 0, blocks = [];
    people.forEach(function (p) { if (p < rates[top]) { total++; } });
    for (var b = 0; b < BATCHES; b++) {
      var block = [0, 0, 0];
      block[top] = BATCH;
      blocks.push(block);
    }
    return { visits: total, blocks: blocks };
  }

  function strip(node, blocks) {
    clear(node);
    for (var b = 0; b < BATCHES; b++) {
      var cell = svg("svg", { viewBox: "0 0 10 30", preserveAspectRatio: "none", "class": "game-cell" });
      cell.appendChild(svg("rect", { x: 0, y: 0, width: 10, height: 30, "class": "cell-empty" }));
      if (blocks[b]) {
        var y = 0;
        for (var k = 0; k < 3; k++) {
          var h = blocks[b][k] / BATCH * 30;
          if (h) { cell.appendChild(svg("rect", { x: 0, y: y, width: 10, height: h, "class": "cell e" + k })); }
          y += h;
        }
      }
      node.appendChild(cell);
    }
  }

  function newGame() {
    game = { rates: shuffled(RATES), people: customers(), sent: [0, 0, 0], hits: [0, 0, 0], last: null, blocks: [] };
    byId("game-end").hidden = true;
    byId("game-again").hidden = true;
    byId("game-many").hidden = true;
    clear(byId("game-average"));
    clear(byId("game-emails"));
    game.cards = NAMES.map(function (name, k) {
      var card = el("div", { "class": "game-email e" + k });
      card.appendChild(el("p", { "class": "game-name" }, "Email " + name));
      var rate = el("p", { "class": "game-rate" }, "?");
      var detail = el("p", { "class": "game-detail" }, "Not sent yet");
      var button = el("button", { type: "button", "class": "button" }, "Send " + name + " to 100 people");
      button.addEventListener("click", function () { send(k); });
      [rate, detail, button].forEach(function (n) { card.appendChild(n); });
      byId("game-emails").appendChild(card);
      return { rate: rate, detail: detail, button: button };
    });
    strip(byId("game-track"), game.blocks);
    byId("game-status").textContent = count(BATCH * BATCHES) + " customers to email. Pick an email to send first.";
  }

  function send(k) {
    var b = game.blocks.length;
    if (b >= BATCHES) { return; }
    var visits = 0, block = [0, 0, 0];
    for (var i = 0; i < BATCH; i++) { if (game.people[b * BATCH + i] < game.rates[k]) { visits++; } }
    block[k] = BATCH;
    game.blocks.push(block);
    game.sent[k] += BATCH;
    game.hits[k] += visits;
    var card = game.cards[k];
    card.rate.textContent = pct(game.hits[k] / game.sent[k]);
    card.detail.textContent = "visited so far (" + game.hits[k] + " of " + count(game.sent[k]) + ")";
    strip(byId("game-track"), game.blocks);
    var left = BATCHES - game.blocks.length;
    var total = game.hits[0] + game.hits[1] + game.hits[2];
    byId("game-status").textContent = visits + " of those 100 people visited. " + total + " visitors so far, " + (left ? count(left * BATCH) + " customers left." : "and everyone has been emailed.");
    if (!left) { finish(total); }
  }

  function finish(total) {
    var test = playTest(game.rates, game.people), learner = playLearner(game.rates, game.people), perfect = playPerfect(game.rates, game.people);
    var winner = game.rates.indexOf(Math.max.apply(null, game.rates));
    var rival = Math.max(test.visits, learner.visits);
    game.cards.forEach(function (card, k) {
      card.button.disabled = true;
      card.detail.textContent = "is its true rate" + (k === winner ? ": the best one" : "");
      card.rate.textContent = pct(game.rates[k]);
    });
    byId("game-headline").textContent = total > rival ? "You beat them both." : total === rival ? "You tied for first." : total > Math.min(test.visits, learner.visits) ? "You came second." : total === Math.min(test.visits, learner.visits) ? "You tied for last." : "They both beat you this time.";
    byId("game-story").textContent = "Email " + NAMES[winner] + " was the best one. You sent it to " + count(game.sent[winner]) + " of your 2,000 customers. Here is how you did beside an A/B test and a piece of learning software, on the same customers.";
    var players = clear(byId("game-players"));
    [["You", { visits: total, blocks: game.blocks }], ["A/B test", test], ["Learning software", learner], ["If you had known all along", perfect]].forEach(function (row) {
      var line = el("div", { "class": "game-player" });
      line.appendChild(el("span", { "class": "game-who" }, row[0]));
      var track = el("div", { "class": "game-track", "aria-hidden": "true" });
      strip(track, row[1].blocks);
      line.appendChild(track);
      line.appendChild(el("span", { "class": "game-score" }, row[1].visits + " visitors"));
      players.appendChild(line);
    });
    byId("game-end").hidden = false;
    byId("game-again").hidden = false;
    byId("game-many").hidden = false;
  }

  function playMany() {
    var games = 500, played = 0, test = 0, learner = 0, ahead = 0;
    var button = byId("game-many"), run = game;
    button.disabled = true;
    byId("game-average").textContent = "Playing 500 games...";
    /* In short slices, so the page keeps answering on a slow phone. */
    (function slice() {
      if (game !== run) { button.disabled = false; return; }
      var until = performance.now() + 30;
      while (played < games && performance.now() < until) {
        var rates = shuffled(RATES), people = customers();
        var t = playTest(rates, people).visits, l = playLearner(rates, people).visits;
        test += t;
        learner += l;
        if (l > t) { ahead++; }
        played++;
      }
      if (played < games) { window.setTimeout(slice, 0); return; }
      button.disabled = false;
      report();
    })();
    function report() {
      byId("game-average").textContent = "Over 500 more games, the learning software averaged " + count(learner / games) + " visitors and the A/B test " + count(test / games) + ". The software came out ahead in " + ahead + " of the 500.";
    }
  }

  function startGame() {
    byId("game").hidden = false;
    byId("game-again").addEventListener("click", function () {
      newGame();
      game.cards[0].button.focus();
    });
    byId("game-many").addEventListener("click", playMany);
    newGame();
  }

  /* ----------------------------------------------------------------- the charts */

  function frame(height, title) {
    return svg("svg", { viewBox: "0 0 " + WIDTH + " " + height, role: "img", "aria-label": title });
  }

  function hover(mark, readout, text) {
    var show = function () { byId(readout).textContent = text; };
    put(mark, { tabindex: "0", "aria-label": text });
    ["mouseenter", "focus", "click"].forEach(function (e) { mark.addEventListener(e, show); });
  }

  /* Labelled bars, the name above each bar so it can be a whole phrase. Rows: {name, value,
     low, high, cls, text, note}; a row with only a heading starts a group. */
  function bars(target, readout, rows, title) {
    var ROW = 50, HEAD = 34, top = 4, right = WIDTH - 90;
    var max = Math.max.apply(null, rows.map(function (r) { return r.high || 0; }));
    var height = top + rows.reduce(function (sum, r) { return sum + (r.heading ? HEAD : ROW); }, 0) + 6;
    var root = frame(height, title), y = top;
    rows.forEach(function (r) {
      if (r.heading) {
        root.appendChild(svg("text", { x: 0, y: y + 22, "class": "plain-heading" }, r.heading));
        y += HEAD;
        return;
      }
      root.appendChild(svg("text", { x: 0, y: y + 14, "class": "plain-label" }, r.name));
      if (r.value === null) {
        root.appendChild(svg("text", { x: 0, y: y + 36, "class": "plain-never" }, r.note));
      } else {
        var w = r.value / max * right;
        root.appendChild(svg("rect", { x: 0, y: y + 21, width: w, height: 18, rx: 2, "class": "plain-bar " + r.cls }));
        root.appendChild(svg("line", { x1: r.low / max * right, x2: r.high / max * right, y1: y + 30, y2: y + 30, "class": "plain-margin" }));
        root.appendChild(svg("text", { x: r.high / max * right + 8, y: y + 35, "class": "plain-value" }, count(r.value)));
      }
      var hit = svg("rect", { x: 0, y: y, width: WIDTH, height: ROW - 4, "class": "catcher row-hit" });
      root.appendChild(hit);
      hover(hit, readout, r.text);
      y += ROW;
    });
    clear(byId(target)).appendChild(root);
  }

  function margin(r) { return " (margin of error " + count(r.low) + " to " + count(r.high) + ")"; }

  function drawWin(shops) {
    var CLS = { best: "good", test: "neutral", worst: "warn" };
    var rows = [];
    shops.forEach(function (s) {
      rows.push({ heading: "Simulated shop, version " + s.shop });
      s.rows.forEach(function (r) {
        rows.push({ name: r.label, value: r.mean, low: r.low, high: r.high, cls: CLS[r.kind], text: r.label + ", version " + s.shop + " of the shop: " + count(r.mean) + " missed visits" + margin(r) });
      });
    });
    bars("win-chart", "win-readout", rows, "Missed visits for the best learning method, the A/B test and the worst learning method, in both versions of the simulated shop");
  }

  function drawWear(rows) {
    var NAME = {
      "change-detect-thompson": "Has an alarm for drops",
      "sliding-window-ucb": "Only looks at recent replies",
      "discounted-thompson": "Lets old replies fade",
      "linear-thompson": "Knows the customer",
      "thompson": "Never forgets old replies"
    };
    var order = Object.keys(NAME);
    var sorted = rows.slice().sort(function (a, b) { return order.indexOf(a.policy) - order.indexOf(b.policy); });
    bars("wear-chart", "wear-readout", sorted.map(function (r) {
      var f = r.fatigue, name = NAME[r.policy], often = f.censored >= 0.5;
      if (f.median === null) {
        return { name: name, value: null, note: "Never switched, in any run", text: name + ": never switched, in any run" };
      }
      return {
        name: name + (often ? " (switched in " + pct(1 - f.censored) + " of runs)" : ""),
        value: f.median, low: f.low, high: f.high, cls: r.policy === order[0] ? "good" : often ? "warn" : "neutral",
        text: name + ": typically " + count(f.median) + " emails" + margin(f) + (often ? ", in the runs where it switched at all" : "")
      };
    }), "Emails sent before each method switched away from the fading email");
  }

  function drawForecast(panels) {
    var narrow = WIDTH < 600, ROW = narrow ? 66 : 56, top = 8, left = narrow ? 8 : 170, right = WIDTH - 20;
    var NAME = { "All": "Whole site", "Men's": "Men's clothing", "Women's": "Women's clothing" };
    var max = 0;
    panels.forEach(function (p) { max = Math.max(max, p.truth.high); });
    max = Math.ceil(max * 10) / 10;
    var height = top + panels.length * ROW + 30;
    var x = function (v) { return left + v / max * (right - left); };
    var root = frame(height, "Promised and real extra clicks in three campaigns");
    for (var t = 0; t <= max + 1e-9; t += 0.1) {
      root.appendChild(svg("line", { x1: x(t), x2: x(t), y1: top, y2: height - 26, "class": "gridline" }));
      root.appendChild(svg("text", { x: x(t), y: height - 8, "text-anchor": t > max - 0.05 ? "end" : t < 0.05 && narrow ? "start" : "middle", "class": "plain-tick" }, (t > 0 ? "+" : "") + pct(t)));
    }
    panels.forEach(function (p, i) {
      var y = top + i * ROW, mid = y + (narrow ? 42 : ROW / 2), name = NAME[p.campaign] || p.campaign;
      var values = p.estimators.map(function (e) { return e.mean; });
      var low = Math.min.apply(null, values), high = Math.max.apply(null, values);
      root.appendChild(svg("text", { x: narrow ? left : left - 14, y: narrow ? y + 18 : mid + 5, "text-anchor": narrow ? "start" : "end", "class": "plain-label halo" }, name));
      root.appendChild(svg("rect", { x: x(low) - 3, y: mid - 14, width: x(high) - x(low) + 6, height: 12, rx: 3, "class": "plain-bar violet" }));
      root.appendChild(svg("line", { x1: x(p.truth.low), x2: x(p.truth.high), y1: mid + 8, y2: mid + 8, "class": "plain-truth" }));
      root.appendChild(svg("circle", { cx: x(p.truth.mean), cy: mid + 8, r: 7, "class": "plain-dot" }));
      var hit = svg("rect", { x: 0, y: y, width: WIDTH, height: ROW, "class": "catcher row-hit" });
      root.appendChild(hit);
      hover(hit, "forecast-readout", name + ": forecasts promised " + pct(low) + " to " + pct(high) + " more clicks. The real figure was " + pct(p.truth.mean) + " (margin of error " + pct(p.truth.low) + " to " + pct(p.truth.high) + ").");
    });
    clear(byId("forecast-chart")).appendChild(root);
  }

  function drawRural(rural) {
    var narrow = WIDTH < 600, cell = narrow ? 17 : 24, gap = 3, side = 10 * (cell + gap) - gap;
    var gutter = narrow ? 30 : 110, start = (WIDTH - 2 * side - gutter) / 2, top = 6;
    var root = frame(top + side + 56, rural.customers + " of every 100 customers were rural, and " + rural.cost + " of every 100 missed visits fell on them");
    [[rural.customers, "customers"], [rural.cost, "missed visits"]].forEach(function (panel, p) {
      var x0 = start + p * (side + gutter);
      for (var i = 0; i < 100; i++) {
        root.appendChild(svg("rect", { x: x0 + (i % 10) * (cell + gap), y: top + Math.floor(i / 10) * (cell + gap), width: cell, height: cell, rx: 3, "class": "square" + (i < panel[0] ? (p ? " warn" : " accent") : "") }));
      }
      root.appendChild(svg("text", { x: x0 + side / 2, y: top + side + 28, "text-anchor": "middle", "class": "plain-heading" }, panel[0] + " in 100"));
      root.appendChild(svg("text", { x: x0 + side / 2, y: top + side + 48, "text-anchor": "middle", "class": "plain-label" }, panel[1]));
    });
    clear(byId("rural-chart")).appendChild(root);
  }

  function drawAll(data) {
    drawWin(data.plain.shops);
    drawForecast(data.ope);
    drawRural(data.plain.rural);
    drawWear(data.shifts.lightgbm);
  }

  function size() {
    WIDTH = document.querySelector("main").clientWidth < 600 ? 440 : 880;
  }

  /* Links made before the full results moved to their own page. */
  function forward() {
    var moved = ["picture", "truth", "gate", "loop", "sealed", "rejected", "limits"];
    var id = window.location.hash.slice(1);
    if (moved.indexOf(id) >= 0) { window.location.replace("details.html#" + id); }
  }

  forward();
  startGame();
  fetch("data.json", { cache: "no-cache" })
    .then(function (response) {
      if (!response.ok) { throw new Error("data.json: HTTP " + response.status); }
      return response.json();
    })
    .then(function (data) {
      size();
      drawAll(data);
      window.addEventListener("resize", function () {
        var last = WIDTH;
        size();
        if (WIDTH !== last) { drawAll(data); }
      });
    })
    .catch(function (error) {
      byId("failure").textContent = "The charts could not load (" + error.message + "). Every number is also in the repository's README.";
      byId("failure").hidden = false;
    });
})();
