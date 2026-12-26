(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const text = (id, v) => {
    $(id).textContent = v;
  };
  const nodes = [...document.querySelectorAll("[data-zh]")].map((el) => [el, el.textContent]);
  const prefersQuiet = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let zh = navigator.language.toLowerCase().startsWith("zh");
  const tr = (en, cn) => (zh ? cn : en);
  const name = (key) =>
    ({
      neural: tr("Neural", "神经网络"),
      linear: tr("Linear", "线性模型"),
      keep: tr("Momentum", "保持朝向"),
      lane: tr("Lane rule", "交替车道"),
      plain: tr("Plain PIBT", "原始 PIBT"),
      pibt: "PIBT",
      memoryless: tr("No traffic field", "关闭交通场"),
      undrained: tr("Neural, no drain", "神经网络，不疏通"),
    })[key];
  const number = (n) => n.toLocaleString(zh ? "zh-CN" : "en-US");
  const signed = (v, places = 1) => (v > 0 ? "+" : "") + v.toFixed(places) + "%";
  const bytes = Uint8Array.from(atob(BUNDLE.wasm), (c) => c.charCodeAt(0));
  const C = 26,
    R = 16,
    T = 640;
  const wall = "#",
    free = ".",
    dock = "o";
  const shell = $("map"),
    context = shell.getContext("2d");
  const cache = document.createElement("canvas");
  const chart = $("chart"),
    plot = chart.getContext("2d");
  let drawBox,
    backgroundDirty = true,
    worker,
    req,
    active,
    running = false,
    lastFrame = 0;
  let position = 96,
    custom,
    draft = null,
    brush = wall,
    strokes = [],
    stroke,
    painting = false;
  let frameId,
    drawTick = -1,
    seq = 0,
    errorKey = "",
    resumeEditor = false;
  let route = [],
    routeKey = "";
  const TINY = 1e-6;
  const buffer = new TextEncoder();
  const isStudy = () => location.hash === "#study";
  const keyOf = (x, y) => y * C + x;
  const at = (frames, tick, robot, n) => frames[2 * (tick * n + robot)];

  function preset(kind) {
    if (kind === "custom") return custom.slice();
    const rows = [];
    for (let y = 0; y < R; y++) {
      let row = "";
      for (let x = 0; x < C; x++) {
        let tile = free;
        if (kind === "racks" || kind === "docks") {
          const col = x >= 2 && x < 24 && (x - 2) % 8 < 6;
          if (col && y >= 1 && y < 15 && (y - 1) % 4 < 2) tile = wall;
          if (kind === "docks" && (x === 0 || x === C - 1)) tile = dock;
        }
        if (kind === "gates") {
          if ((x === 8 || x === 17) && ![2, 3, 8, 12, 13].includes(y)) tile = wall;
          if ((x === 12 || x === 13) && y > 3 && y < 12) tile = wall;
        }
        if (kind === "alleys") {
          if (y >= 2 && y <= 13 && (y <= 6 || y >= 9) && x >= 2 && x < 24) {
            if (y === 2 || y === 13 || x % 3 !== 0) tile = wall;
          }
        }
        row += tile;
      }
      rows.push(row);
    }
    return rows;
  }

  function fail(key) {
    errorKey = key;
    const message = {
      layout: tr("Leave at least two open tiles.", "请至少保留两个可通行格。"),
      disconnected: tr(
        "The floor is disconnected. Open a passage and apply again.",
        "有区域无法到达。请留出相连通道，再应用布局。"
      ),
      stations: tr(
        "Place at least two docks, or remove all docks.",
        "请放置至少两个站点，或清空全部站点。"
      ),
      robots: tr(
        "Reduce the fleet to fit on the open tiles.",
        "可用格不足，请减少机器人数量或移除部分货架。"
      ),
      settings: tr(
        "Enter a whole fleet size and job seed within the allowed range.",
        "请在范围内输入整数机器人数量和订单种子。"
      ),
    };
    text(
      "error",
      !key
        ? ""
        : message[key] ||
            tr(
              "Planner failed. Try a recent browser with WebAssembly SIMD support.",
              "规划器运行失败。请用支持 WebAssembly SIMD 的较新浏览器。"
            )
    );
    $("error").hidden = !key;
  }

  function synchronize() {
    const locked = Boolean(req) || !active;
    $("busy").hidden = !req;
    $("settings").hidden = !!draft;
    $("tools").hidden = !draft;
    $("legend").hidden = !!draft;
    $("paintHelp").hidden = !draft;
    shell.classList.toggle("editing", !!draft);
    $("edit").disabled = !!draft || locked;
    $("heat").disabled = !!draft || locked;
    $("explain").disabled = !!draft || locked;
    $("save").disabled = !!draft || locked;
    for (const item of document.querySelectorAll(".timeline>*:not(output),.arrows button")) {
      item.disabled = !!draft || locked;
    }
    for (const item of document.querySelectorAll("#tools button")) item.disabled = !!req;
    $("undo").disabled = !strokes.length || !!req;
    $("status").classList.toggle("paused", !running || !!draft || !!req);
    text(
      "status",
      draft
        ? tr("Edit floor", "编辑布局")
        : req
          ? tr("Planning", "规划中")
          : running
            ? tr("Running", "运行中")
            : position >= T
              ? tr("Complete", "已完成")
              : tr("Paused", "已暂停")
    );
    $("toggle")
      .querySelector("use")
      .setAttribute("href", running ? "#pause" : "#play");
  }

  function startWorker() {
    const url = URL.createObjectURL(new Blob([BUNDLE.worker], { type: "text/javascript" }));
    worker = new Worker(url);
    URL.revokeObjectURL(url);
    worker.onmessage = ({ data }) => {
      if (!req || data.id !== req.id) return;
      const pending = req;
      req = null;
      if (data.error) {
        fail(data.error);
        running = false;
        if (!draft && active) applySettings();
      } else {
        fail("");
        active = { ...pending, current: data.current, other: data.other || active.other };
        if (!pending.followOnly) position = pending.start;
        if (draft) {
          custom = draft.slice();
          $("layout").querySelector('[value="custom"]').hidden = false;
          draft = null;
          strokes = [];
        }
        running = pending.resume && position < T;
        applySettings();
      }
      backgroundDirty = true;
      heatTick = -1;
      routeKey = "";
      drawTick = -1;
      synchronize();
      paint();
      animate();
    };
    worker.onerror = () => {
      req = null;
      running = false;
      fail("worker");
      synchronize();
    };
  }

  function applySettings() {
    const { kind, spec } = active;
    $("layout").value = kind;
    $("robots").value = spec.robots;
    $("policy").value = spec.policy;
    $("seed").value = spec.seed;
    $("drain").checked = spec.drain;
    $("robots").max = Math.min(256, active.rows.join("").replaceAll(wall, "").length);
  }

  function launch(follow = null) {
    const followOnly = follow !== null;
    if (followOnly && (!active || draft || req)) return;
    const kind = draft ? "custom" : $("layout").value;
    const rows = draft ? draft.slice() : preset(kind);
    const n = $("robots").valueAsNumber;
    const seed = $("seed").valueAsNumber;
    if (
      !Number.isInteger(n) ||
      n < 1 ||
      n > 256 ||
      !Number.isInteger(seed) ||
      seed < 0 ||
      seed > 4294967295
    ) {
      fail("settings");
      return;
    }
    if (n > rows.join("").replaceAll(wall, "").length) {
      fail("robots");
      return;
    }
    const policy = $("policy").value;
    const watch = followOnly ? follow : Math.min(n - 1, active?.spec.watch ?? 6);
    const spec = {
      robots: n,
      seed,
      ticks: T,
      watch,
      drain: $("drain").checked,
      policy,
      reference: policy === "pibt" ? "neural" : "pibt",
    };
    const resume = draft ? resumeEditor : (req?.resume ?? (active ? running : !prefersQuiet));
    req = {
      id: ++seq,
      kind,
      rows,
      spec,
      resume,
      followOnly,
      start: active ? Math.min($("time").valueAsNumber, T) : position,
    };
    running = false;
    animate();
    synchronize();
    worker.postMessage({ id: req.id, rows, spec, followOnly, bytes, models: BUNDLE.models });
  }

  function size(canvas) {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(box.width * dpr));
    const h = Math.max(1, Math.round(box.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      return true;
    }
    return false;
  }

  function round(c, x, y, w, h, r, fill, stroke = null) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    if (stroke) {
      c.strokeStyle = stroke;
      c.stroke();
    }
  }

  function geometry() {
    const w = shell.width,
      h = shell.height;
    const sx = Math.min(w / (C + 1.35), h / ((R + 1) * 0.785));
    const sy = Math.min(sx, h / (R + 1.05));
    return { sx, sy, x: (w - C * sx) / 2, y: (h - R * sy) / 2 + sy * 0.1 };
  }

  function center(index) {
    const { x, y, sx, sy } = drawBox;
    return [x + ((index % C) + 0.5) * sx, y + (Math.floor(index / C) + 0.5) * sy];
  }

  function staticFloor(rows) {
    const w = (cache.width = shell.width),
      h = (cache.height = shell.height);
    const c = cache.getContext("2d");
    const { x, y, sx: u, sy: v } = (drawBox = geometry());
    c.lineWidth = Math.max(1, u * 0.026);
    round(
      c,
      x - u * 0.13,
      y - v * 0.16,
      C * u + u * 0.26,
      R * v + v * 0.42,
      0.22 * u,
      "#0a1420",
      "#3d5872"
    );
    const grad = c.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#223950");
    grad.addColorStop(0.6, "#1c3248");
    grad.addColorStop(1, "#192c42");
    round(c, x, y, C * u, R * v, 0.07 * u, grad);
    for (let j = 0; j < R; j++)
      for (let i = 0; i < C; i++) {
        const X = x + i * u,
          Y = y + j * v,
          tile = rows[j][i];
        c.strokeStyle = "#90aff223";
        c.strokeRect(X, Y, u, v);
        if (tile === dock) {
          round(c, X + 0.08 * u, Y + 0.1 * v, u * 0.84, v * 0.8, 0.12 * u, "#3a5376", "#91aef8");
          c.fillStyle = "#cbdaff";
          c.fillRect(X + 0.23 * u, Y + 0.28 * v, u * 0.54, v * 0.09);
          c.fillRect(X + 0.23 * u, Y + 0.6 * v, u * 0.54, v * 0.09);
        }
      }
    for (let j = 0; j < R; j++)
      for (let i = 0; i < C; i++) {
        if (rows[j][i] !== wall) continue;
        const X = x + i * u,
          Y = y + j * v,
          top = Y - v * 0.1;
        c.fillStyle = "#050d1a64";
        c.fillRect(X + u * 0.1, Y + v * 0.15, u, v);
        c.lineWidth = Math.max(1, u * 0.03);
        round(
          c,
          X + 0.025 * u,
          top + 0.19 * v,
          0.95 * u,
          0.93 * v,
          u * 0.085,
          "#293e57",
          "#0b1c2e"
        );
        round(c, X + 0.022 * u, top, 0.956 * u, v * 0.94, u * 0.085, "#516782", "#7a90a8");
        round(
          c,
          X + 0.135 * u,
          top + 0.13 * v,
          0.73 * u,
          0.62 * v,
          u * 0.045,
          "#455b75",
          "#354d69"
        );
        c.fillStyle = "#5d7490";
        c.fillRect(X + 0.17 * u, top + 0.17 * v, u * 0.66, v * 0.52);
        c.fillStyle = "#415876";
        c.fillRect(X + 0.46 * u, top + 0.17 * v, 0.08 * u, v * 0.52);
        c.fillStyle = "#8ca2b7";
        c.fillRect(X + 0.18 * u, top + 0.16 * v, u * 0.64, v * 0.048);
        c.fillStyle =
          rows[j][i + 1] !== wall || !i || rows[j][i - 1] !== wall ? "#ffb769" : "#7990aa";
        c.fillRect(X + 0.16 * u, top + 0.96 * v, u * 0.31, v * 0.062);
      }
    backgroundDirty = false;
  }

  function shortest(src, dest, rows) {
    // The dashed line is a static shortest path. It can disagree with execution.
    const parent = new Int32Array(C * R).fill(-1);
    const queue = [src];
    parent[src] = src;
    for (let head = 0; head < queue.length && parent[dest] < 0; ++head) {
      const a = queue[head];
      for (const b of [a - C, a + 1, a + C, a - 1]) {
        if (b < 0 || b >= C * R || parent[b] >= 0 || Math.abs((b % C) - (a % C)) > 1) continue;
        if (rows[Math.floor(b / C)][b % C] === wall) continue;
        queue.push(b);
        parent[b] = a;
      }
    }
    if (parent[dest] < 0) return [];
    const path = [];
    for (let b = dest; b !== src; b = parent[b]) path.push(b);
    return path.reverse();
  }

  function marker(x, y, u, v, angle, selected, motion, delivered) {
    const c = context;
    const color = selected ? "#ff7842" : "#5bdfcc";
    const edge = selected ? "#ab3d19" : "#14756e";
    c.save();
    c.translate(x, y);
    if (delivered > 0) {
      c.globalAlpha = delivered;
      c.beginPath();
      c.arc(0, 0, u * (0.44 + 0.3 * (1 - delivered)), 0, Math.PI * 2);
      c.lineWidth = 0.06 * u;
      c.strokeStyle = "#dbfff3";
      c.stroke();
    }
    c.globalAlpha = 1;
    if (selected) {
      c.beginPath();
      c.arc(0, 0, u * 0.52, 0, Math.PI * 2);
      c.fillStyle = "#ff764535";
      c.fill();
      c.strokeStyle = "#ffad77";
      c.lineWidth = u * 0.054;
      c.stroke();
    }
    round(c, -u * 0.35, -v * 0.21, u * 0.72, v * 0.69, 0.2 * v, "#050f1fa6");
    round(c, -u * 0.33, -v * 0.27, u * 0.66, v * 0.66, 0.16 * v, edge);
    c.lineWidth = Math.max(0.75, 0.025 * u);
    round(
      c,
      -u * 0.33,
      -v * 0.36,
      u * 0.66,
      v * 0.64,
      0.15 * v,
      color,
      selected ? "#ffdab1" : "#b5f7e5"
    );
    c.rotate(angle);
    if (motion) {
      c.beginPath();
      c.moveTo(-0.115 * u, -0.155 * v);
      c.lineTo(0.13 * u, -0.03 * v);
      c.lineTo(-0.115 * u, 0.1 * v);
      c.lineCap = "round";
      c.lineJoin = "round";
      c.lineWidth = 0.081 * u;
      c.strokeStyle = selected ? "#692810" : "#115354";
      c.stroke();
    } else {
      c.fillStyle = selected ? "#702d18" : "#15585a";
      c.fillRect(-0.11 * u, -0.145 * v, 0.07 * u, 0.218 * v);
      c.fillRect(0.035 * u, -0.145 * v, 0.07 * u, 0.218 * v);
    }
    c.restore();
  }

  let showHeat = false,
    heatTick = -1,
    visits;
  function traffic(t) {
    if (!showHeat || !t) return;
    const counts = active.spec.robots,
      start = Math.max(0, t - 32);
    if (heatTick !== t) {
      visits = new Uint8Array(C * R);
      for (let k = start; k < t; k++)
        for (let a = 0; a < counts; a++) {
          ++visits[at(active.current.frames, k, a, counts)];
        }
      heatTick = t;
    }
    const { x, y, sx, sy } = drawBox;
    for (let i = 0; i < visits.length; i++) {
      if (!visits[i]) continue;
      const value = visits[i] / (t - start);
      context.fillStyle = `rgba(255,${Math.floor(60 + 135 * value)},64,${0.07 + 0.63 * value})`;
      context.fillRect(x + (i % C) * sx, y + Math.floor(i / C) * sy, sx, sy);
    }
  }
  function setHeat() {
    $("heat").setAttribute("aria-pressed", String(showHeat));
    $("legend").classList.toggle("showHeat", showHeat);
    text(
      "legendHint",
      showHeat
        ? tr("Occupancy · last 32 ticks", "过去 32 步的占用率")
        : tr("Pick a robot to inspect", "点击机器人查看决策")
    );
  }

  function renderFloor() {
    if (!active || isStudy()) return;
    if (size(shell)) backgroundDirty = true;
    if (backgroundDirty) staticFloor(draft || active.rows);
    const c = context;
    c.clearRect(0, 0, shell.width, shell.height);
    c.drawImage(cache, 0, 0);
    if (draft) return;
    const { spec, current, rows } = active;
    const n = spec.robots,
      watch = spec.watch,
      { frames } = current,
      t = Math.floor(position);
    const fraction = position - t,
      phase = fraction * fraction * (3 - 2 * fraction);
    traffic(t);
    const { sx: u, sy: v } = drawBox;
    const from = (id) => at(frames, t, id, n);
    const to = (id) => at(frames, Math.min(T, t + 1), id, n);
    const selected = from(watch),
      goal = frames[(t * n + watch) * 2 + 1];
    const point = (id) => {
      const [a, b] = center(from(id)),
        [x, y] = center(to(id));
      return [a + (x - a) * phase, b + (y - b) * phase];
    };
    const key = selected + "-" + goal;
    if (routeKey !== key) {
      route = shortest(selected, goal, rows);
      routeKey = key;
    }
    c.lineJoin = "round";
    c.lineCap = "round";
    c.beginPath();
    c.moveTo(...point(watch));
    for (const b of route) c.lineTo(...center(b));
    c.strokeStyle = "#ffac70";
    c.lineWidth = 0.072 * u;
    c.setLineDash([0.12 * u, 0.19 * u]);
    c.stroke();
    c.setLineDash([]);
    c.beginPath();
    for (let k = Math.max(0, t - 6); k <= t; k++) c.lineTo(...center(at(frames, k, watch, n)));
    c.lineTo(...point(watch));
    c.strokeStyle = "#ff81498c";
    c.lineWidth = 0.12 * u;
    c.stroke();
    for (let id = 0; id < n; id++) {
      if (id === watch) continue;
      const a = from(id),
        b = to(id);
      const delivered = t && a === frames[((t - 1) * n + id) * 2 + 1] ? 1 - fraction : 0;
      marker(
        ...point(id),
        u,
        v,
        Math.atan2(Math.floor(b / C) - Math.floor(a / C), (b % C) - (a % C)),
        false,
        a !== b,
        delivered
      );
    }
    const [gx, gy] = center(goal);
    c.save();
    c.translate(gx, gy);
    c.rotate(Math.PI / 4);
    c.lineWidth = 0.067 * u;
    round(c, -0.32 * v, -0.32 * v, 0.64 * v, 0.64 * v, 0.08 * v, "#ff783553", "#ffaf7a");
    c.fillStyle = "#ff9d6b";
    c.fillRect(-0.105 * v, -0.105 * v, 0.21 * v, 0.21 * v);
    c.restore();
    const end = to(watch);
    marker(
      ...point(watch),
      u,
      v,
      Math.atan2(Math.floor(end / C) - Math.floor(selected / C), (end % C) - (selected % C)),
      true,
      selected !== end,
      0
    );
  }

  function renderChart(t) {
    size(chart);
    const h = chart.height,
      w = chart.width;
    const c = plot,
      scale = w / 300;
    const a = active.current.jobs,
      b = active.other.jobs;
    const max = Math.max(1, a[t], b[t]);
    const px = (k) => 4 * scale + (k / Math.max(t, 1)) * (w - 9 * scale);
    const py = (count) => h - 6 * scale - (count / max) * (h - 14 * scale);
    c.clearRect(0, 0, w, h);
    c.lineWidth = scale;
    c.setLineDash([4 * scale, 4 * scale]);
    c.strokeStyle = "#dde4e9";
    for (let j = 0; j < 3; j++) {
      c.beginPath();
      c.moveTo(0, py((j * max) / 2));
      c.lineTo(w, py((j * max) / 2));
      c.stroke();
    }
    c.setLineDash([]);
    function line(data, color, filled) {
      c.beginPath();
      c.moveTo(px(0), py(0));
      for (let k = 1; k <= t; k++) c.lineTo(px(k), py(data[k]));
      c.lineWidth = 2.3 * scale;
      c.lineJoin = "round";
      c.strokeStyle = color;
      c.stroke();
      if (filled) {
        c.lineTo(px(t), py(0));
        c.closePath();
        const fade = c.createLinearGradient(0, 0, 0, h);
        fade.addColorStop(0, "#009b8626");
        fade.addColorStop(1, "#009b8603");
        c.fillStyle = fade;
        c.fill();
      }
      c.beginPath();
      c.arc(px(t), py(data[t]), 3.5 * scale, 0, Math.PI * 2);
      c.fillStyle = color;
      c.fill();
    }
    line(b, "#8fa0b5", false);
    line(a, "#008274", true);
    const diff = b[t] ? 100 * (a[t] / b[t] - 1) : null;
    text("score", number(a[t]));
    text("other", number(b[t]));
    text("lift", diff === null ? "—" : signed(diff));
    $("lift").className =
      "pill" + (diff === null || diff === 0 ? " neutral" : diff < 0 ? " loss" : "");
    text("scoreName", name(active.spec.policy));
    text("refName", name(active.spec.reference));
    text("rate", t ? (a[t] / t).toFixed(2) : "—");
    text(
      "idle",
      t ? ((100 * active.current.waits[t]) / (active.spec.robots * t)).toFixed(1) + "%" : "—"
    );
  }

  function renderRanks(t) {
    const { spec, current } = active;
    const i = spec.watch,
      n = spec.robots;
    const q = 2 * (t * n + i);
    const pos = current.frames[q],
      goal = current.frames[q + 1];
    const coords = (k) => "(" + (k % C) + ", " + Math.floor(k / C) + ")";
    text("watchName", tr("Robot ", "机器人 ") + "#" + String(i + 1).padStart(3, "0"));
    text("route", coords(pos) + "  →  " + coords(goal));
    const actions = zh
      ? ["向北", "向东", "向南", "向西", "等待"]
      : ["North", "East", "South", "West", "Wait"];
    const icons = ["↑", "→", "↓", "←", "•"];
    const moves = [];
    const k = Math.min(t, T - 1);
    for (let d = 0; d < 5; d++) {
      const off = (5 * k + d) * 36;
      const [cell, open, raw, selected] = current.decisions.subarray(off, off + 4);
      const priority = Math.round(raw / 16777216);
      const score = (raw - priority * 16777216) / 8192;
      moves.push({ cell, open, score, selected, priority });
    }
    const low = Math.min(...moves.filter((m) => m.open).map((m) => m.score), 0);
    const high = Math.max(...moves.filter((m) => m.open).map((m) => m.score), 0);
    const box = $("ranks");
    box.replaceChildren();
    for (const [d, move] of moves.entries()) {
      const row = document.createElement("div");
      row.className = "rank" + (move.selected ? " active" : move.open ? "" : " blocked");
      const value = move.open
        ? move.score.toFixed(2)
        : move.cell < 0
          ? tr("Wall", "墙体")
          : tr("Blocked", "占用");
      const width = move.open ? 8 + (92 * (move.score - low)) / Math.max(TINY, high - low) : 0;
      row.innerHTML = `<span class="arrow">${icons[d]}</span><span>${actions[d]}</span><span class="track"><i style="width:${width}%"></i></span><strong>${value}</strong>`;
      if (move.selected) row.setAttribute("aria-current", "true");
      box.append(row);
    }
    const d = moves.findIndex((m) => m.selected);
    const m = moves[d];
    const message = !m.open
      ? tr("The push failed. This robot stays in place.", "推移失败，机器人退回原格等待。")
      : m.priority
        ? tr("A priority rule guides this move.", "优先级规则引导了此次移动。")
        : m.score < Math.max(...moves.filter((v) => v.open).map((v) => v.score))
          ? tr("The first choice was blocked downstream.", "首选方向在后续预约中受阻。")
          : tr("Best available score after reservations.", "在可预约方向中得分最高。");
    text(
      "decision",
      t === T
        ? tr("Final frame. Scores show the last decision.", "回放结束，显示最后一次决策。")
        : (zh ? "执行" + actions[d] + "。" : actions[d] + " selected. ") + message
    );
    text("dimensions", C + " × " + R + "  /  " + n + tr(" robots", " 台"));
    text(
      "verification",
      tr("All ", "已验算 ") + number(n * T) + tr(" moves verified locally", " 次移动")
    );
  }

  function paint() {
    if (!active || isStudy()) return;
    const t = Math.floor(position);
    renderFloor();
    if (drawTick !== t) {
      $("time").value = t;
      text("timeLabel", t + " / " + T);
      renderChart(t);
      renderRanks(t);
      drawTick = t;
    }
  }
  function refresh() {
    backgroundDirty = true;
    drawTick = -1;
    paint();
  }
  function animate() {
    cancelAnimationFrame(frameId);
    lastFrame = 0;
    if (!running || !active || isStudy() || document.hidden || draft || req) return;
    function frame(ts) {
      if (lastFrame && ts - lastFrame < 1000 / 48) {
        frameId = requestAnimationFrame(frame);
        return;
      }
      const dt = lastFrame ? Math.min(120, ts - lastFrame) : 0;
      lastFrame = ts;
      position = Math.min(T, position + (dt * Number($("speed").value)) / 1000);
      paint();
      if (position < T) frameId = requestAnimationFrame(frame);
      else {
        running = false;
        synchronize();
      }
    }
    frameId = requestAnimationFrame(frame);
  }
  function seek(t, play = false) {
    if (!active || req || draft) return;
    position = Math.max(0, Math.min(t, T));
    running = play && position < T;
    synchronize();
    paint();
    animate();
  }
  function toggle() {
    seek(position >= T ? 0 : running ? Math.floor(position) : position, !running);
  }
  function follow(idx) {
    if (!active || draft || req) return;
    const n = active.spec.robots;
    const robot = (idx + n) % n;
    if (robot !== active.spec.watch) launch(robot);
  }

  function save() {
    if (!active || draft || req) return;
    const { spec, rows, current } = active;
    const header =
      JSON.stringify({
        format: "aisleflux/1",
        rows,
        seed: spec.seed,
        policy: spec.policy,
        drain: spec.drain,
        ticks: T,
        robots: spec.robots,
      }) + "\n";
    const content = new Blob([buffer.encode(header), current.frames], {
      type: "application/octet-stream",
    });
    const url = URL.createObjectURL(content);
    const link = document.createElement("a");
    link.download = "run.aflux";
    link.href = url;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  function pixel(e) {
    const bounds = shell.getBoundingClientRect();
    return [
      ((e.clientX - bounds.left) * shell.width) / bounds.width,
      ((e.clientY - bounds.top) * shell.height) / bounds.height,
    ];
  }
  function pickRobot(e) {
    if (!active || draft || req || !drawBox) return;
    const [x, y] = pixel(e),
      { spec, current } = active;
    const t = Math.min(T, Math.round(position));
    let min = 1.38 * drawBox.sx,
      target = -1;
    for (let i = 0; i < spec.robots; i++) {
      const [a, b] = center(at(current.frames, t, i, spec.robots));
      const dist = Math.hypot(x - a, y - b);
      if (dist < min) {
        min = dist;
        target = i;
      }
    }
    if (target >= 0) follow(target);
  }
  function drawAt(e) {
    const [x, y] = pixel(e);
    const i = Math.floor((x - drawBox.x) / drawBox.sx);
    const j = Math.floor((y - drawBox.y) / drawBox.sy);
    if (i < 0 || j < 0 || i >= C || j >= R || draft[j][i] === brush) return;
    const row = draft[j];
    draft[j] = row.slice(0, i) + brush + row.slice(i + 1);
    if (stroke) {
      strokes.push(stroke);
      stroke = null;
    }
    backgroundDirty = true;
    fail("");
    synchronize();
    paint();
  }
  function endStroke() {
    painting = false;
    stroke = null;
  }
  function edit() {
    if (!active || req || draft) return;
    resumeEditor = running;
    draft = active.rows.slice();
    running = false;
    strokes = [];
    fail("");
    synchronize();
    refresh();
    animate();
  }
  function cancel() {
    if (req || !draft) return;
    endStroke();
    running = resumeEditor && position < T;
    draft = null;
    strokes = [];
    fail("");
    applySettings();
    synchronize();
    refresh();
    animate();
  }
  shell.addEventListener("pointerdown", (e) => {
    if (req || !active || e.button !== 0) return;
    if (!draft) {
      pickRobot(e);
      return;
    }
    painting = true;
    shell.setPointerCapture(e.pointerId);
    stroke = draft.slice();
    drawAt(e);
  });
  shell.addEventListener("pointermove", (e) => {
    if (draft && painting && !req) drawAt(e);
  });
  for (const en of ["pointerup", "pointercancel", "lostpointercapture"])
    shell.addEventListener(en, endStroke);
  for (const btn of document.querySelectorAll("[data-brush]"))
    btn.onclick = () => {
      brush = btn.dataset.brush;
      for (const x of document.querySelectorAll("[data-brush]")) {
        x.classList.toggle("selected", x === btn);
        x.setAttribute("aria-pressed", String(x === btn));
      }
    };
  $("undo").onclick = () => {
    if (strokes.length) {
      draft = strokes.pop();
      fail("");
      synchronize();
      refresh();
    }
  };
  $("edit").onclick = edit;
  $("cancel").onclick = cancel;
  $("apply").onclick = () => launch();
  $("toggle").onclick = toggle;
  $("once").onclick = () => seek(Math.floor(position) + 1);
  $("rewind").onclick = () => seek(0);
  $("nextBot").onclick = () => follow(active.spec.watch + 1);
  $("prevBot").onclick = () => follow(active.spec.watch - 1);
  $("save").onclick = save;
  $("time").oninput = () => seek($("time").valueAsNumber);
  $("shuffleBtn").onclick = () => {
    $("seed").value = String(Math.floor(Math.random() * 1000000));
    launch();
  };
  $("settings").onsubmit = (e) => {
    e.preventDefault();
    launch();
  };
  $("settings").onchange = (e) => {
    if (e.target.id !== "speed") launch();
  };
  document.addEventListener("keydown", (e) => {
    if (isStudy()) return;
    if (e.key === "Escape") cancel();
    if (e.target !== document.body && e.target !== shell) return;
    if (e.key === " ") {
      e.preventDefault();
      toggle();
    }
    if (e.key === "ArrowRight") seek(Math.floor(position) + 1);
    if (e.key === "ArrowLeft") seek(Math.ceil(position) - 1);
    if (e.target === shell && active && ["ArrowUp", "ArrowDown"].includes(e.key)) {
      e.preventDefault();
      follow(active.spec.watch + (e.key === "ArrowDown" ? 1 : -1));
    }
  });
  document.addEventListener("visibilitychange", animate);

  function explainMove(dir) {
    const { spec, current } = active;
    const tick = Math.min(T - 1, Math.floor(position));
    const q = tick * 180;
    const label = zh
      ? ["向北", "向东", "向南", "向西", "等待"]
      : ["North", "East", "South", "West", "Wait"];
    const picker = $("inspectDir");
    if (dir === undefined) {
      picker.replaceChildren();
      for (let d = 0; d < 5; d++) {
        if (current.decisions[q + 36 * d] === -1) continue;
        const chosen = current.decisions[q + 36 * d + 3];
        picker.add(new Option(label[d] + (chosen ? " ✓" : ""), d));
        if (chosen) dir = d;
      }
      picker.value = String(dir);
    }
    const start = q + 36 * dir;
    const [, open, total, used, ...f] = current.decisions.subarray(start, start + 36);
    const weight = BUNDLE.models[spec.policy];
    const bonus = Math.round(total / 16777216);
    const score = total - bonus * 16777216;
    const base = f[1] * 256;
    const skip = weight ? f.reduce((s, x, i) => s + x * weight[i], 0) : score - base;
    const units = Array.from({ length: 8 }, (_, j) => {
      if (spec.policy !== "neural") return 0;
      const z = f.reduce((s, x, i) => s + x * weight[32 + 8 * i + j], 0);
      return Math.max(0, Math.min(64, Math.floor(z / 256))) * weight[288 + j];
    });
    const hidden = units.reduce((s, x) => s + x, 0);
    if (base + skip + hidden !== score) throw new Error("Integer score mismatch");
    const scoreText = (x) => (x / 8192).toFixed(3);
    text(
      "tickInfo",
      name(spec.policy) +
        "  ·  #" +
        (spec.watch + 1) +
        tr("  ·  Tick ", "  ·  第 ") +
        tick +
        tr("", " 步")
    );
    const names = [
      tr("Progress", "路径进度"),
      weight ? tr("Linear", "线性项") : tr("Rule", "规则项"),
      tr("Hidden", "隐藏层"),
      tr("Score", "得分"),
    ];
    $("terms").innerHTML = [base, skip, hidden, score]
      .map((v, i) => `<div><span class="caption">${names[i]}</span><b>${scoreText(v)}</b></div>`)
      .join("");
    const status = !open
      ? used
        ? tr("The inherited push failed. This robot had to stay.", "推移未能通过，机器人被迫等待。")
        : tr("Unavailable when this robot proposed a move.", "轮到该机器人时，这个方向已不可用。")
      : used
        ? tr("Executed.", "已执行。")
        : tr("Available when ranked, not chosen.", "排序时可用，最终没有执行。");
    const reason =
      bonus > 0
        ? tr("Priority increases this move’s rank.", "优先级规则会提升该动作的排序。")
        : bonus < 0
          ? tr("The drain rule reduces this move’s rank.", "疏通规则会降低该动作的排序。")
          : tr("No priority adjustment.", "该动作没有额外优先级调整。");
    text(
      "ruleInfo",
      status +
        " " +
        reason +
        " " +
        tr("The displayed score excludes priority.", "显示的分数不含优先级调整。")
    );
    $("hiddenPanel").hidden = spec.policy !== "neural";
    $("inputPanel").hidden = !weight;
    const top = Math.max(1, ...units.map(Math.abs));
    $("units").innerHTML = units
      .map(
        (v, i) =>
          `<div>h${i + 1}<i><b style="${v >= 0 ? "bottom" : "top"}:50%;height:${(Math.abs(v) / top) * 46}%;background:${v >= 0 ? "#079a85" : "#e65c31"}"></b></i>${scoreText(v)}</div>`
      )
      .join("");
    const fields = zh
      ? [
          "偏置",
          "路径进度",
          "等待",
          "保持方向",
          "掉头",
          "到达目标",
          "距目标不超过 3 步",
          "继承优先级",
          "其他机器人占用",
          "对向需求",
          "跟车",
          "前车静止",
          "邻接数",
          "周围机器人",
          "缩短路径的出口",
          "未占用的捷径",
          "邻近需求",
          "前方无占用",
          "前方可缩短路径",
          "交替车道",
          "左侧墙",
          "右侧墙",
          "左侧有车",
          "右侧有车",
          "同向流量",
          "横向流量",
          "占用历史",
          "等待历史",
          "前方同向流量",
          "前方占用历史",
          "连续未前进",
          "当前距离",
        ]
      : [
          "Bias",
          "Progress",
          "Wait",
          "Keep heading",
          "U-turn",
          "Delivery",
          "Within three steps",
          "Inherited priority",
          "Occupied by peer",
          "Opposing demand",
          "Following",
          "Stationary peer",
          "Degree",
          "Occupied neighbors",
          "Shorter exits",
          "Free shorter exits",
          "Local demand",
          "Ahead clear",
          "Ahead shorter",
          "Alternating lane",
          "Wall on left",
          "Wall on right",
          "Robot on left",
          "Robot on right",
          "Along flow",
          "Cross flow",
          "Recent occupancy",
          "Recent waits",
          "Flow ahead",
          "Occupancy ahead",
          "No progress",
          "Distance",
        ];
    $("inputs").innerHTML = f
      .map((v, i) => `<div>${fields[i]}<strong>${v / 32}</strong></div>`)
      .join("");
  }

  $("inspectDir").onchange = () => explainMove(Number($("inspectDir").value));
  $("explain").onclick = () => {
    seek(Math.floor(position));
    explainMove();
    $("inspector").showModal();
    $("inspector").scrollTop = 0;
  };
  $("heat").onclick = () => {
    showHeat = !showHeat;
    setHeat();
    refresh();
  };

  function renderStudy() {
    const { neural_vs: vs, cells, policies } = BUNDLE.study;
    const base = $("baseline").value || "pibt";
    $("baseline").replaceChildren();
    for (const k of ["pibt", "plain", "keep", "lane", "linear", "memoryless", "undrained"]) {
      const label = k === "pibt" ? tr("PIBT + drain", "PIBT + 疏通") : name(k);
      $("baseline").add(new Option(label, k));
    }
    $("baseline").value = base;
    const a = vs[base],
      b = a.ci95_pct;
    const stats = [
      [tr("Median job change", "交单量变化中位数"), signed(a.median_pct, 2)],
      [tr("Paired 95% interval", "配对 95% 区间"), signed(b[0], 2) + " ~ " + signed(b[1], 2)],
      [tr("Map–fill wins", "胜出组合数"), a.wins + " / " + cells.length],
    ];
    $("overview").innerHTML = stats
      .map(
        ([label, value]) =>
          `<div class="card"><span class="caption">${label}</span><strong>${value}</strong></div>`
      )
      .join("");
    const grid = $("matrix");
    grid.replaceChildren();
    const item = (kind, text) => {
      const el = document.createElement("div");
      el.className = "cell " + kind;
      el.textContent = text;
      grid.append(el);
      return el;
    };
    item("mname", tr("Map / fill", "地图 / 密度"));
    for (const f of [10, 25, 40]) item("mhead", f + "%");
    cells.forEach(([map, fill], i) => {
      if (i % 3 === 0) item("mname", map);
      const v = a.per_cell_pct[i];
      const cell = item(v >= 0 ? "gain" : "loss", signed(v, 2));
      cell.style.setProperty("--a", String(0.07 + Math.min(0.34, (0.34 * Math.abs(v)) / 50)));
      const fmt = (k) => policies[k].jobs_per_tick_by_cell[i].toFixed(3);
      cell.title =
        map + " " + fill + "% · " + fmt(base) + " → " + fmt("neural") + tr(" jobs/tick", " 单/步");
    });
    const columns = zh
      ? ["策略", "交单/步", "路程/台步", "等待占比", "零交单", "P95 任务时长"]
      : ["Policy", "Jobs/tick", "Work/robot-tick", "Waiting", "Inactive", "P95 open age"];
    let html = `<table><thead><tr>${columns.map((x) => "<th>" + x + "</th>").join("")}</tr></thead><tbody>`;
    for (const k of ["neural", base, ...Object.keys(vs).filter((k) => k !== base)]) {
      const v = policies[k];
      const label = k === "pibt" ? tr("PIBT + drain", "PIBT + 疏通") : name(k);
      const pct = (x) => (100 * x).toFixed(2) + "%";
      const row = [
        label,
        v.mean_jobs_per_tick.toFixed(3),
        v.work_per_robot_tick.toFixed(3),
        pct(v.wait_rate),
        pct(v.inactive_rate),
        v.end_age_p95.toFixed(1),
      ];
      html +=
        "<tr" +
        (k === "neural" ? ' class="highlight"' : "") +
        ">" +
        row.map((x) => "<td>" + x + "</td>").join("") +
        "</tr>";
    }
    $("aggregate").innerHTML = html + "</tbody></table>";
    if (isStudy())
      text(
        "verification",
        tr("Verified transitions · ", "已验证动作 · ") + number(BUNDLE.study.verified_moves)
      );
  }

  function localize() {
    document.documentElement.lang = zh ? "zh-CN" : "en";
    document.title = tr("AisleFlux · Neural traffic lab", "AisleFlux · 仓库调度实验室");
    for (const [node, en] of nodes) node.textContent = tr(en, node.dataset.zh);
    text("language", tr("中文", "EN"));
    const labels = {
      toggle: ["Play or pause", "播放或暂停"],
      once: ["Step forward", "前进一步"],
      rewind: ["Back to start", "回到开始"],
      prevBot: ["Previous robot", "上一台机器人"],
      nextBot: ["Next robot", "下一台机器人"],
      shuffleBtn: ["Shuffle jobs", "更换订单"],
      map: ["Warehouse. Press up or down to switch robots.", "仓库俯视图。按上下键切换机器人。"],
      time: ["Tick", "当前步数"],
      speed: ["Playback speed", "播放倍速"],
      baseline: ["Benchmark baseline", "对比策略"],
      chart: ["Delivered jobs over time", "累计交单趋势"],
      brushes: ["Paint tools", "编辑工具"],
    };
    for (const [id, pair] of Object.entries(labels)) {
      const label = tr(...pair);
      if ($(id).tagName === "BUTTON") $(id).title = label;
      $(id).setAttribute("aria-label", label);
    }
    if (errorKey) fail(errorKey);
    renderStudy();
    setHeat();
    synchronize();
    refresh();
  }
  function navigate() {
    $("study").hidden = !isStudy();
    $("lab").hidden = isStudy();
    $("studyLink").classList.toggle("active", isStudy());
    $("labLink").classList.toggle("active", !isStudy());
    if (isStudy()) renderStudy();
    else refresh();
    animate();
    window.scrollTo(0, 0);
  }

  $("language").onclick = () => {
    zh = !zh;
    localize();
  };
  $("baseline").onchange = renderStudy;
  window.addEventListener("hashchange", navigate);
  new ResizeObserver(refresh).observe(shell);
  new ResizeObserver(refresh).observe(chart);
  navigate();
  localize();
  try {
    startWorker();
    launch();
  } catch {
    fail("worker");
    $("busy").hidden = true;
  }
})();
