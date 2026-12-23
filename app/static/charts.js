// Small SVG charts drawn from the JSON embedded in the page. No external library.
const data = JSON.parse(document.getElementById("chart-data").textContent);
const NS = "http://www.w3.org/2000/svg";
const W = 520, H = 290, M = { left: 46, right: 14, top: 14, bottom: 42 };

function el(name, attributes, parent, text) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
}

function legend(box, items) {
  const node = document.createElement("div");
  node.className = "legend";
  for (const [name, colour] of items) {
    const item = document.createElement("span"), key = document.createElement("i");
    key.style.background = colour;
    item.append(key, name);
    node.append(item);
  }
  box.append(node);
}

function hoverBox(box) {
  const node = document.createElement("div");
  node.className = "hover";
  node.hidden = true;
  box.append(node);
  return {
    show(lines, x, y) { // x and y are fractions of the plot
      node.replaceChildren(...lines.map((t) => Object.assign(document.createElement("div"), { textContent: t })));
      node.hidden = false;
      const svg = box.querySelector("svg");
      const left = x * svg.clientWidth, top = svg.offsetTop + y * svg.clientHeight;
      node.style.left = Math.max(0, left + (x > 0.55 ? -node.offsetWidth - 12 : 12)) + "px";
      node.style.top = Math.max(0, top - node.offsetHeight / 2) + "px";
    },
    hide() { node.hidden = true; },
  };
}

function frame(box, { x, y, xLabel, yLabel, xTicks, yTicks, format = String, xFormat = String, title }) {
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  const px = (v) => M.left + ((v - x[0]) / (x[1] - x[0])) * (W - M.left - M.right);
  const py = (v) => H - M.bottom - ((v - y[0]) / (y[1] - y[0])) * (H - M.top - M.bottom);
  for (const t of yTicks) {
    el("line", { class: "gridline", x1: M.left, x2: W - M.right, y1: py(t), y2: py(t) }, svg);
    el("text", { x: M.left - 8, y: py(t) + 4, "text-anchor": "end" }, svg, format(t));
  }
  for (const t of xTicks) el("text", { x: px(t), y: H - M.bottom + 18, "text-anchor": "middle" }, svg, xFormat(t));
  el("text", { x: (M.left + W - M.right) / 2, y: H - 4, "text-anchor": "middle" }, svg, xLabel);
  if (yLabel) el("text", { x: M.left, y: 6 }, svg, yLabel);
  box.append(svg);
  return { svg, px, py };
}

function lineChart(id, options) {
  const box = document.getElementById(id);
  if (!box) return;
  if (options.series.length > 1) legend(box, options.series.map((s) => [s.name, s.colour]));
  const { svg, px, py } = frame(box, options);
  options.before?.(svg, px, py);
  for (const s of options.series) {
    el("path", { d: "M" + s.points.map(([a, b]) => `${px(a)},${py(b)}`).join("L"), fill: "none", stroke: s.colour, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  }
  const guide = el("line", { class: "reference", y1: M.top, y2: H - M.bottom, visibility: "hidden" }, svg);
  const dots = options.series.map((s) => el("circle", { r: 5, fill: s.colour, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }, svg));
  options.after?.(svg, px, py);
  const tip = hoverBox(box);
  const hide = () => { tip.hide(); for (const n of [guide, ...dots]) n.setAttribute("visibility", "hidden"); };
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("pointermove", (event) => {
    const at = ((event.clientX - svg.getBoundingClientRect().left) / svg.clientWidth) * W;
    const base = options.series[0].points;
    const near = base.reduce((best, p) => (Math.abs(px(p[0]) - at) < Math.abs(px(best[0]) - at) ? p : best));
    const rows = options.series.map((s) => s.points.find((p) => p[0] === near[0]) ?? near);
    guide.setAttribute("x1", px(near[0])); guide.setAttribute("x2", px(near[0]));
    guide.setAttribute("visibility", "visible");
    rows.forEach((p, i) => { dots[i].setAttribute("cx", px(p[0])); dots[i].setAttribute("cy", py(p[1])); dots[i].setAttribute("visibility", "visible"); });
    tip.show(options.tooltip(near[0], rows.map((p) => p[1])), px(near[0]) / W, py(rows[0][1]) / H);
  });
}

function groupedColumns(id, { groups, series, xLabel, yLabel, title, max, ticks, labels, after }) {
  const box = document.getElementById(id);
  if (!box) return;
  legend(box, series.map((s) => [s.name, s.colour]));
  const { svg, py } = frame(box, { x: [0, 1], y: [0, max], xTicks: [], yTicks: ticks, xLabel, yLabel, title, format: (v) => v.toLocaleString() });
  const tip = hoverBox(box), band = (W - M.left - M.right) / groups.length;
  const width = Math.min(24, (band - 10) / series.length - 2);
  groups.forEach((group, g) => {
    const middle = M.left + band * (g + 0.5);
    if (group !== "") el("text", { x: middle, y: H - M.bottom + 18, "text-anchor": "middle" }, svg, group);
    series.forEach((s, i) => {
      const value = s.values[g], x = middle + (i - series.length / 2) * (width + 2) + 1, top = py(value), base = py(0);
      const r = Math.min(4, base - top);
      if (value) el("path", { d: `M${x},${base}V${top + r}Q${x},${top} ${x + r},${top}H${x + width - r}Q${x + width},${top} ${x + width},${top + r}V${base}Z`, fill: s.colour }, svg);
      if (labels) el("text", { class: "value", x: x + width / 2, y: top - 5, "text-anchor": "middle" }, svg, value.toLocaleString());
    });
    const hit = el("rect", { x: middle - band / 2, y: M.top, width: band, height: H - M.top - M.bottom, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", () => tip.show([s0(group, g), ...series.map((s) => `${s.name}: ${s.values[g].toLocaleString()}`)], middle / W, 0.3));
    hit.addEventListener("pointerleave", tip.hide);
  });
  function s0(group, g) { return data.histogram && id === "scores" ? `${g * 10}–${g * 10 + 10}% probability` : group; }
  after?.(svg, (v) => M.left + v * (W - M.left - M.right), py);
}

const niceMax = (v) => { const p = 10 ** Math.floor(Math.log10(v)); return [1, 2, 2.5, 5, 10].map((k) => k * p).find((k) => k >= v); };
const quarters = (max) => [0, 0.25, 0.5, 0.75, 1].map((f) => f * max);
const NORMAL = "var(--normal)", PNEUMONIA = "var(--pneumonia)";
const fifths = [0, 0.2, 0.4, 0.6, 0.8, 1], pct = (v) => Math.round(v * 100) + "%", fine = (v) => (v * 100).toFixed(1) + "%";

if (data.history) {
  const h = data.history, last = h.length, best = h.reduce((a, b) => (b.val_loss < a.val_loss ? b : a));
  const change = h.find((r) => r.stage === 2)?.epoch;
  for (const key of ["loss", "accuracy"]) {
    const values = h.flatMap((r) => [r["train_" + key], r["val_" + key]]);
    const low = key === "loss" ? 0 : Math.floor(Math.min(...values) * 20) / 20, high = key === "loss" ? niceMax(Math.max(...values)) : 1;
    lineChart("history-" + key, {
      title: `Training and validation ${key} by epoch`, x: [1, last], y: [low, high],
      xTicks: h.map((r) => r.epoch).filter((e) => last < 13 || e % 2 === 1), yTicks: [0, 1, 2, 3, 4].map((i) => low + (i * (high - low)) / 4),
      format: key === "loss" ? (v) => v.toFixed(2) : fine, xLabel: "Epoch",
      series: [{ name: "Training", colour: NORMAL, points: h.map((r) => [r.epoch, r["train_" + key]]) },
               { name: "Validation", colour: PNEUMONIA, points: h.map((r) => [r.epoch, r["val_" + key]]) }],
      before(svg, px) {
        if (!change) return;
        const at = px(change - 0.5);
        el("line", { class: "reference", x1: at, x2: at, y1: M.top, y2: H - M.bottom }, svg);
        el("text", { x: at + 6, y: key === "loss" ? M.top + 10 : H - M.bottom - 8 }, svg, "Stage 2 starts");
      },
      after(svg, px, py) { el("circle", { cx: px(best.epoch), cy: py(best["val_" + key]), r: 5, fill: PNEUMONIA, stroke: "var(--surface)", "stroke-width": 2 }, svg); },
      tooltip: (e, [a, b]) => [`Epoch ${e} (stage ${h[e - 1].stage})`, `Training: ${key === "loss" ? a.toFixed(4) : fine(a)}`, `Validation: ${key === "loss" ? b.toFixed(4) : fine(b)}`],
    });
  }
}
if (data.roc) {
  const point = (x, y) => (svg, px, py) => el("circle", { cx: px(x), cy: py(y), r: 6, fill: PNEUMONIA, stroke: "var(--surface)", "stroke-width": 2 }, svg);
  const dashed = (y0, y1) => (svg, px, py) => el("line", { class: "reference", x1: px(0), y1: py(y0), x2: px(1), y2: py(y1) }, svg);
  const m = data.metrics, share = data.positiveShare;
  lineChart("roc", { title: "ROC curve on the test set", x: [0, 1], y: [0, 1], xTicks: fifths, yTicks: fifths, format: pct, xFormat: pct,
    xLabel: "False-positive rate", series: [{ colour: NORMAL, points: data.roc }], before: dashed(0, 1), after: point(1 - m.specificity, m.recall),
    tooltip: (x, [y]) => [`False-positive rate: ${fine(x)}`, `Sensitivity: ${fine(y)}`] });
  lineChart("pr", { title: "Precision-recall curve on the test set", x: [0, 1], y: [0, 1], xTicks: fifths, yTicks: fifths, format: pct, xFormat: pct,
    xLabel: "Recall (sensitivity)", series: [{ colour: NORMAL, points: data.pr }], before: dashed(share, share), after: point(m.recall, m.precision),
    tooltip: (x, [y]) => [`Recall: ${fine(x)}`, `Precision: ${fine(y)}`] });
  const h = data.histogram, max = niceMax(Math.max(...h.normal, ...h.pneumonia));
  groupedColumns("scores", { title: "Predicted probabilities on the test set", groups: h.normal.map((_, i) => `${i * 10}%`), xLabel: "Predicted pneumonia probability (start of each 10-point bin)",
    max, ticks: quarters(max), series: [{ name: "Normal", colour: NORMAL, values: h.normal }, { name: "Pneumonia", colour: PNEUMONIA, values: h.pneumonia }] });
}
if (data.counts) {
  const splits = ["train", "val", "test"], max = niceMax(Math.max(...splits.flatMap((s) => Object.values(data.counts[s]))));
  groupedColumns("dataset", { title: "Images per published split and class", groups: ["Train", "Validation", "Test"], xLabel: "Published split", labels: true, max, ticks: quarters(max),
    series: [{ name: "Normal", colour: NORMAL, values: splits.map((s) => data.counts[s].normal) }, { name: "Pneumonia", colour: PNEUMONIA, values: splits.map((s) => data.counts[s].pneumonia) }] });
}
