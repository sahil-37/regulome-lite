/* Small SVG charts for the workbench: stacked genome-track panels and a line chart. No dependencies. */
"use strict";

const SVGNS = "http://www.w3.org/2000/svg";
const TRACK_ORDER = ["atac", "dnase", "ctcf", "gata1", "tal1", "polr2a", "h3k27ac", "h3k4me3"];
const TRACK_LABEL = {atac: "ATAC", dnase: "DNase", ctcf: "CTCF", gata1: "GATA1", tal1: "TAL1", polr2a: "Pol II",
                     h3k27ac: "H3K27ac", h3k4me3: "H3K4me3"};

/* Color follows the track, never its position in a bundle: a 4-track bundle keeps CTCF's color. */
function trackColor(name, i) {
  const k = TRACK_ORDER.indexOf(name);
  return `var(--s${(k >= 0 ? k : i) % 8 + 1})`;
}
const trackLabel = (n) => TRACK_LABEL[n] || n;

function el(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function fmtBp(x) { return Math.round(x).toLocaleString("en-US"); }
function fmtNum(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.001 || a >= 1e5)) return v.toExponential(1);
  return v.toFixed(a >= 100 ? 0 : a >= 10 ? 1 : d);
}
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= step0) || step0;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

const tooltip = () => document.getElementById("tooltip");
function showTip(html, x, y) {
  const t = tooltip();
  t.innerHTML = html;
  t.hidden = false;
  const r = t.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
  t.style.left = `${left}px`;
  t.style.top = `${top}px`;
}
function hideTip() { tooltip().hidden = true; }

/* Path through finite values; a gap (null) breaks the line. */
function linePath(vals, x, y) {
  let d = "", pen = false;
  vals.forEach((v, i) => {
    if (v === null || v === undefined || Number.isNaN(v)) { pen = false; return; }
    d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}
function bandPath(lo, hi, x, y) {
  const n = lo.length;
  let d = "";
  for (let i = 0; i < n; i++) d += `${i ? "L" : "M"}${x(i).toFixed(1)},${y(hi[i]).toFixed(1)}`;
  for (let i = n - 1; i >= 0; i--) d += `L${x(i).toFixed(1)},${y(lo[i]).toFixed(1)}`;
  return d + "Z";
}

/*
 * Stacked track panels sharing one genomic x axis.
 * spec = {start, binSize, n, panels: [{name, color, layers: [{kind: "line"|"band", values|lo,hi, color, dash,
 *         width, label}]}], marker: bin index or null, panelHeight}
 * Each panel has its own y scale (tracks are in different units); the scale's top is labelled.
 */
function trackPanels(container, spec) {
  container.innerHTML = "";
  const W = Math.max(container.clientWidth, 480), left = 92, right = 14, ph = spec.panelHeight || 62, gap = 12;
  const top = 6, axisH = 26, H = top + spec.panels.length * (ph + gap) + axisH;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
                         "aria-label": spec.aria || "predicted tracks"}, container);
  const pw = W - left - right, n = spec.n;
  const x = (i) => left + ((i + 0.5) / n) * pw;
  const scales = [];

  spec.panels.forEach((p, k) => {
    const y0 = top + k * (ph + gap);
    let ymax = 0;
    for (const L of p.layers) for (const v of (L.kind === "band" ? L.hi : L.values)) if (v > ymax) ymax = v;
    ymax = niceMax(ymax * 1.05);
    const y = (v) => y0 + ph - (Math.max(v, 0) / ymax) * ph;
    scales.push({y0, y, ymax});
    el("line", {x1: left, x2: left + pw, y1: y0, y2: y0, class: "grid"}, svg);
    el("line", {x1: left, x2: left + pw, y1: y0 + ph, y2: y0 + ph, class: "axis"}, svg);
    const lab = el("text", {x: left - 10, y: y0 + ph / 2 - 2, "text-anchor": "end", class: "label"}, svg);
    lab.textContent = p.label || trackLabel(p.name);
    const sw = el("rect", {x: left - 10 - 4 - 6, y: y0 + ph / 2 + 6, width: 6, height: 6, rx: 1.5, fill: p.color}, svg);
    sw.setAttribute("x", left - 16);
    const ym = el("text", {x: left - 10, y: y0 + 9, "text-anchor": "end"}, svg);
    ym.textContent = fmtNum(ymax, 2);
    const g = el("g", {}, svg);
    for (const L of p.layers) {
      if (L.kind === "band") {
        el("path", {d: bandPath(L.lo, L.hi, x, y), fill: L.color, "fill-opacity": 0.22, stroke: "none"}, g);
      } else {
        el("path", {d: linePath(L.values, x, y), fill: "none", stroke: L.color, "stroke-width": L.width || 2,
                    "stroke-dasharray": L.dash || null, "stroke-linejoin": "round", "stroke-linecap": "round"}, g);
      }
    }
  });

  // genomic axis
  const yA = top + spec.panels.length * (ph + gap) - gap + 4;
  const g0 = spec.start, g1 = spec.start + n * spec.binSize;
  for (const t of niceTicks(g0, g1, Math.max(3, Math.floor(pw / 140)))) {
    const xi = left + ((t - g0) / (g1 - g0)) * pw;
    el("line", {x1: xi, x2: xi, y1: yA, y2: yA + 4, class: "axis"}, svg);
    const tx = el("text", {x: xi, y: yA + 16, "text-anchor": "middle"}, svg);
    tx.textContent = fmtBp(t);
  }

  if (spec.marker !== null && spec.marker !== undefined) {
    const xm = x(spec.marker);
    el("line", {x1: xm, x2: xm, y1: top, y2: yA, class: "marker"}, svg);
  }

  // hover: one crosshair across every panel, values of every layer in the tooltip
  const cross = el("line", {x1: 0, x2: 0, y1: top, y2: yA, class: "cross", visibility: "hidden"}, svg);
  const hit = el("rect", {x: left, y: top, width: pw, height: yA - top, fill: "transparent"}, svg);
  const move = (ev) => {
    const r = svg.getBoundingClientRect(), sx = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.min(n - 1, Math.max(0, Math.floor(((sx - left) / pw) * n)));
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    cross.setAttribute("visibility", "visible");
    const pos = spec.start + i * spec.binSize;
    let html = `<div class="t-head">${spec.chrom ? spec.chrom + ":" : ""}${fmtBp(pos)}–${fmtBp(pos + spec.binSize)}</div>`;
    html += spec.tooltip ? spec.tooltip(i) : "";
    showTip(html, ev.clientX, ev.clientY);
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  return svg;
}

/*
 * Line chart with point markers. spec = {series: [{name, color, dash, points: [{x, y, ...}]}], xDomain, yMax,
 * xLabel, yLabel, xFmt, yFmt, tip(point, series), refX: {value, label}, title}
 */
function lineChart(container, spec) {
  container.innerHTML = "";
  const W = Math.max(container.clientWidth, 260), H = spec.height || 220;
  const m = {l: 44, r: spec.directLabels ? 118 : 14, t: spec.title ? 22 : 8, b: 36};
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": spec.title || "chart"},
                 container);
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const [x0, x1] = spec.xDomain;
  const ymax = spec.yMax;
  const x = (v) => m.l + ((v - x0) / (x1 - x0)) * pw;
  const y = (v) => m.t + ph - (v / ymax) * ph;
  if (spec.title) {
    const t = el("text", {x: m.l, y: 13, class: "label"}, svg);
    t.textContent = spec.title;
  }
  for (const t of niceTicks(0, ymax, 4)) {
    el("line", {x1: m.l, x2: m.l + pw, y1: y(t), y2: y(t), class: t === 0 ? "axis" : "grid"}, svg);
    const tx = el("text", {x: m.l - 6, y: y(t) + 4, "text-anchor": "end"}, svg);
    tx.textContent = spec.yFmt ? spec.yFmt(t) : t;
  }
  for (const t of spec.xTicks || niceTicks(x0, x1, 4)) {
    const tx = el("text", {x: x(t), y: m.t + ph + 16, "text-anchor": "middle"}, svg);
    tx.textContent = spec.xFmt ? spec.xFmt(t) : t;
  }
  if (spec.xLabel) {
    const t = el("text", {x: m.l + pw / 2, y: H - 3, "text-anchor": "middle"}, svg);
    t.textContent = spec.xLabel;
  }
  if (spec.refX) {
    el("line", {x1: x(spec.refX.value), x2: x(spec.refX.value), y1: m.t, y2: m.t + ph, class: "marker"}, svg);
  }
  const marks = [], labels = [];
  for (const s of spec.series) {
    const pts = [...s.points].sort((a, b) => a.x - b.x);
    if (s.band) {                                   // an interval: [{x, lo, hi}], filled under the line
      const b = [...s.band].sort((a, c) => a.x - c.x);
      const d = b.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.hi)}`).join("")
        + [...b].reverse().map((p) => `L${x(p.x)},${y(p.lo)}`).join("") + "Z";
      el("path", {d, fill: s.color, "fill-opacity": 0.15, stroke: "none"}, svg);
    }
    if (!s.noLine) {
      el("path", {d: pts.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.y)}`).join(""), fill: "none",
                  stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash || null, "stroke-linejoin": "round"}, svg);
    }
    for (const p of pts) {
      if (s.noMarkers) continue;
      const c = el("circle", {cx: x(p.x), cy: y(p.y), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2},
                   svg);
      marks.push({c, p, s});
    }
    if (spec.directLabels && pts.length) {
      const last = pts.reduce((a, b) => (spec.labelAt === "min" ? (b.x < a.x ? b : a) : (b.x > a.x ? b : a)));
      labels.push({name: s.name, y: y(last.y) + 4});
    }
  }
  // direct labels at the line ends, pushed apart so they never overlap
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 13);
  for (const L of labels) {
    const t = el("text", {x: m.l + pw + 6, y: L.y}, svg);
    t.textContent = L.name;
    t.style.fill = "var(--ink)";
  }
  // per-mark hover with hit targets larger than the mark
  for (const {c, p, s} of marks) {
    const hit = el("circle", {cx: c.getAttribute("cx"), cy: c.getAttribute("cy"), r: 11, fill: "transparent"}, svg);
    hit.addEventListener("pointermove", (ev) => {
      c.setAttribute("r", 6);
      showTip(spec.tip ? spec.tip(p, s) : `${s.name}: ${p.y}`, ev.clientX, ev.clientY);
    });
    hit.addEventListener("pointerleave", () => { c.setAttribute("r", 4); hideTip(); });
  }
  // crosshair for lines without markers: the nearest point of the first series, with spec.tip
  if (spec.crosshair && spec.series.length) {
    const s0 = spec.series[0], pts = [...s0.points].sort((a, b) => a.x - b.x);
    const vline = el("line", {y1: m.t, y2: m.t + ph, class: "marker", visibility: "hidden"}, svg);
    const dot = el("circle", {r: 5, fill: s0.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden"}, svg);
    const pad = el("rect", {x: m.l, y: m.t, width: pw, height: ph, fill: "transparent"}, svg);
    pad.addEventListener("pointermove", (ev) => {
      const r = svg.getBoundingClientRect();
      const vx = x0 + (((ev.clientX - r.left) * (W / r.width) - m.l) / pw) * (x1 - x0);
      const p = pts.reduce((a, b) => (Math.abs(b.x - vx) < Math.abs(a.x - vx) ? b : a));
      vline.setAttribute("x1", x(p.x)); vline.setAttribute("x2", x(p.x));
      dot.setAttribute("cx", x(p.x)); dot.setAttribute("cy", y(p.y));
      vline.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
      showTip(spec.tip ? spec.tip(p, s0) : `${p.x}: ${p.y}`, ev.clientX, ev.clientY);
    });
    pad.addEventListener("pointerleave", () => {
      vline.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); hideTip();
    });
  }
  return svg;
}
