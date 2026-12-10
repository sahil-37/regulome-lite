/* regulome workbench: page logic. Talks to the FastAPI server in regulome/web/server.py. */
"use strict";

const $ = (id) => document.getElementById(id);
const S = {config: null, bundles: {}, locusReq: null, varData: null, varView: [], evidence: null, selected: null};

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : (j.detail || []).map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
    } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return r;
}
const postJSON = (path, body) => api(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                            body: JSON.stringify(body)});
function busy(btn, on) { btn.disabled = on; btn.classList.toggle("busy", on); }
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[c]); }
function pct(v, d = 1) { return v === null || v === undefined ? "–" : `${(100 * v).toFixed(d)}%`; }
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

/* ------------------------------------------------------------------ tabs and theme */
const TABS = ["locus", "variants", "retrain"];
function showTab(name) {
  for (const t of TABS) {
    $(`t-${t}`).setAttribute("aria-selected", t === name);
    $(`tab-${t}`).hidden = t !== name;
  }
  history.replaceState(null, "", `#${name}`);
  if (name === "locus" && S.locusRes) renderLocus(S.locusRes);           // widths may have changed
  if (name === "variants") renderEvidence();
}
for (const t of TABS) $(`t-${t}`).addEventListener("click", () => showTab(t));

const savedTheme = localStorage.getItem("regulome-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("regulome-theme", document.documentElement.dataset.theme);
});

/* ------------------------------------------------------------------ bundles */
function bundleSummary(b) {
  const ev = b.evaluation || {};
  let evText = "";
  if (ev.chr8 && ev.chr8.r_32bp) evText = `chr8 r ${ev.chr8.r_32bp} at 32 bp; ${pct(avg(ev.chr8.ceiling_fraction_32bp), 0)} of the replicate ceiling`;
  else if (ev.pearson_mean_per_seed) evText = `chr8 mean r per seed ${ev.pearson_mean_per_seed.join(", ")}`;
  else if (ev.pearson_mean_chr8_chr9) evText = "held-out r " + Object.entries(ev.pearson_mean_chr8_chr9).map(([k, v]) => `${k} ${v}`).join(", ");
  return `<b>${esc(b.name)}</b> · ${b.kind === "dna+atac" ? "DNA + ATAC" : "sequence only"} · ${b.seeds} seed${b.seeds > 1 ? "s" : ""}
    · ${b.tracks.length} tracks<br>${esc(b.description)}${evText ? `<br>${esc(evText)}` : ""}`;
}
function avg(a) { return Array.isArray(a) ? a.reduce((x, y) => x + y, 0) / a.length : a; }

function fillBundles(select, filter, preferred) {
  select.innerHTML = "";
  for (const b of S.config.bundles.filter(filter)) {
    const o = new Option(`${b.name} (${b.kind === "dna+atac" ? "DNA + ATAC" : "sequence"}, ${b.seeds} seed${b.seeds > 1 ? "s" : ""})`, b.dir);
    select.add(o);
  }
  if ([...select.options].some((o) => o.value === preferred)) select.value = preferred;
}

/* ------------------------------------------------------------------ locus */
function onLocusBundle() {
  const b = S.bundles[$("locus-bundle").value];
  if (!b) return;
  $("locus-bundle-info").innerHTML = bundleSummary(b);
  const aux = b.kind === "dna+atac";
  $("atac-inputs").hidden = !aux;
  $("seq-len").textContent = `Exactly ${b.seq_len.toLocaleString()} bp; predictions cover the middle of it in ${b.bin_size} bp bins.`;
  if (aux && document.querySelector('input[name="mode"]:checked').value === "sequence") {
    document.querySelector('input[name="mode"][value="locus"]').checked = true;
    onMode();
  }
}
function onMode() {
  const seq = document.querySelector('input[name="mode"]:checked').value === "sequence";
  $("locus-inputs").hidden = seq;
  $("seq-inputs").hidden = !seq;
}

function locusRequest() {
  const req = {bundle: $("locus-bundle").value};
  const b = S.bundles[req.bundle];
  if (document.querySelector('input[name="mode"]:checked').value === "sequence") {
    req.sequence = $("locus-seq").value;
  } else {
    req.chrom = $("locus-chrom").value;
    req.center = parseInt($("locus-center").value.replace(/[,\s_]/g, ""), 10);
    if (!Number.isFinite(req.center)) throw new Error("enter a center position, e.g. 127,736,231");
  }
  if (b.kind === "dna+atac") {
    const v = $("locus-atac").value;
    req.atac = v === "__path" ? $("locus-atac-path").value.trim() : v;
    if (!req.atac) throw new Error("this bundle needs an ATAC input");
  }
  return req;
}

$("locus-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("locus-error").textContent = "";
  const btn = $("locus-go");
  try {
    const req = locusRequest();
    busy(btn, true);
    const res = await (await postJSON("/api/predict/locus", req)).json();
    S.locusReq = req;
    S.locusRes = res;
    renderLocus(res);
  } catch (err) {
    $("locus-error").textContent = err.message;
  } finally {
    busy(btn, false);
  }
});

function pearson(a, b) {
  const xs = [], ys = [];
  a.forEach((v, i) => { if (v !== null && b[i] !== null) { xs.push(Math.log1p(Math.max(v, 0))); ys.push(Math.log1p(Math.max(b[i], 0))); } });
  if (xs.length < 3) return null;
  const mx = avg(xs), my = avg(ys);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2; }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null;
}

function renderLocus(res) {
  $("locus-empty").hidden = true;
  $("locus-out").hidden = false;
  const n = res.mean[0].length;
  $("locus-title").textContent = res.chrom === "input" ? `Pasted sequence, ${res.tracks.length} tracks`
    : `${res.chrom}:${fmtBp(res.start)}–${fmtBp(res.end)}`;
  $("locus-sub").textContent = `${res.bundle} · ${res.seeds} seed${res.seeds > 1 ? "s" : ""} · ${n} bins of ${res.bin_size} bp · ${res.units}`
    + (res.aux ? ` · ATAC from ${res.aux}` : "");
  $("locus-split").textContent = res.split_note;
  const meas = res.measured;
  $("locus-legend").innerHTML = `<span><i style="background:var(--ink)"></i>Seed mean (track color)</span>`
    + (res.std ? `<span><i class="band" style="background:var(--ink)"></i>± 1 SD across seeds</span>` : "")
    + (meas ? `<span><i style="background:var(--ink-2);height:1.5px"></i>Measured, ${esc(S.config.measured)}</span>` : "");

  const panels = res.tracks.map((t, k) => {
    const color = trackColor(t, k), layers = [];
    const mean = res.mean[k];
    if (res.std) {
      const sd = res.std[k];
      layers.push({kind: "band", lo: mean.map((v, i) => Math.max(v - sd[i], 0)), hi: mean.map((v, i) => v + sd[i]), color});
    }
    if (meas && meas[t]) layers.push({kind: "line", values: meas[t], color: "var(--ink-2)", width: 1.5});
    layers.push({kind: "line", values: mean, color});
    return {name: t, color, layers};
  });
  trackPanels($("locus-chart"), {
    start: res.start, binSize: res.bin_size, n, chrom: res.chrom === "input" ? null : res.chrom, panels,
    aria: `Predicted tracks for ${res.chrom}:${res.start}-${res.end}`,
    tooltip: (i) => res.tracks.map((t, k) => {
      const sd = res.std ? ` ± ${fmtNum(res.std[k][i])}` : "";
      const m = meas && meas[t] ? ` <span style="color:var(--ink-2)">(${fmtNum(meas[t][i])})</span>` : "";
      return `<div class="t-row"><span><i style="background:${trackColor(t, k)}"></i>${trackLabel(t)}</span><span>${fmtNum(res.mean[k][i])}${sd}${m}</span></div>`;
    }).join("") + (meas ? `<div class="sub" style="margin-top:4px">(measured)</div>` : ""),
  });

  // table view: what the chart shows, in numbers
  let head = "<tr><th>Track</th><th>Mean</th><th>Max</th>" + (res.std ? "<th>Mean seed SD</th>" : "")
    + (meas ? "<th>Measured mean</th><th>Measured max</th><th>r with measured (log)</th>" : "") + "</tr>";
  const body = res.tracks.map((t, k) => {
    const m = res.mean[k], mm = meas && meas[t];
    const finite = mm ? mm.filter((v) => v !== null) : [];
    return `<tr><td>${trackLabel(t)}</td><td>${fmtNum(avg(m))}</td><td>${fmtNum(Math.max(...m))}</td>`
      + (res.std ? `<td>${fmtNum(avg(res.std[k]))}</td>` : "")
      + (meas ? (mm ? `<td>${fmtNum(avg(finite))}</td><td>${fmtNum(Math.max(...finite))}</td><td>${fmtNum(pearson(m, mm), 2)}</td>` : "<td>–</td><td>–</td><td>–</td>") : "")
      + "</tr>";
  }).join("");
  $("locus-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  $("locus-note").textContent = [res.note, meas ? "Measured values come from the local dataset (ENCODE bigWigs binned to 32 bp)." : ""].filter(Boolean).join(" ");
}

for (const b of document.querySelectorAll("[data-export]")) {
  b.addEventListener("click", async () => {
    if (!S.locusReq) return;
    busy(b, true);
    try {
      const r = await postJSON("/api/predict/locus/export", {...S.locusReq, format: b.dataset.export});
      const name = (r.headers.get("Content-Disposition") || "").match(/filename="(.+)"/)?.[1] || "prediction";
      download(await r.blob(), name);
    } catch (err) {
      $("locus-error").textContent = err.message;
    } finally {
      busy(b, false);
    }
  });
}

/* ------------------------------------------------------------------ variants */
const EXAMPLE_VARIANTS = `# K562 MPRA variants on chr9 (Siraj et al. 2024, hg38). The first four are measured
# allelic effects (emVars, largest |log2 skew|); the last three were tested and showed none.
chr9:86730359 C>G
chr9:93948994 C>G
chr9:115038138 T>A
chr9:38195759 T>C
chr9:127828824 G>C
chr9:97792625 C>G
chr9	226199	.	C	T`;
$("var-example").addEventListener("click", () => { $("var-text").value = EXAMPLE_VARIANTS; });

$("var-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("var-error").textContent = "";
  const btn = $("var-go");
  const fd = new FormData();
  fd.append("bundle", $("var-bundle").value);
  fd.append("text", $("var-text").value);
  fd.append("radius", $("var-radius").value);
  if ($("var-cell").value) { fd.append("cell_type", $("var-cell").value); fd.append("budget", $("var-budget").value || 50); }
  if ($("var-file").files[0]) fd.append("file", $("var-file").files[0]);
  busy(btn, true);
  try {
    S.varData = await (await api("/api/predict/variants", {method: "POST", body: fd})).json();
    S.selected = null;
    $("var-detail").hidden = true;
    setupVarFilters();
    renderVariants();
  } catch (err) {
    $("var-error").textContent = err.message;
  } finally {
    busy(btn, false);
  }
});

function tierBadge(t) {
  const cls = ["high", "review", "low"].includes(t) ? t : "other";
  const icon = {high: "▲", review: "◆", low: "○"}[t] || "";
  return `<span class="tier ${cls}">${icon ? icon + " " : ""}${esc(t ?? "–")}</span>`;
}
const keyTrack = () => (S.varData.tiers ? S.varData.tiers.track : null);
const absMu = (r) => { const v = S.varData.tiers ? r[`mu_${keyTrack()}`] : r.top_effect; return v === null ? null : Math.abs(v); };
const sdOf = (r) => (S.varData.tiers ? r[`sd_${keyTrack()}`] : null);

function setupVarFilters() {
  const rows = S.varData.rows;
  // sliders run 0-100% of the observed range; at 100% the spread filter is off (nothing is dropped)
  S.muMax = Math.max(0.05, ...rows.map(absMu).filter((v) => v !== null));
  const sds = rows.map(sdOf).filter((v) => v !== null && v !== undefined);
  S.sdMax = Math.max(0.01, ...sds);
  $("f-mu").value = 0;
  $("f-sd").value = 100;
  $("f-sd").disabled = !sds.length;
  $("f-train").checked = false;
  $("f-trust").checked = false;
  $("f-trust-wrap").hidden = !S.varData.research;
}
for (const id of ["f-mu", "f-sd", "f-train", "f-trust"]) $(id).addEventListener("input", () => renderVariants());

const TRUST = {validated: ["●", "validated"], plausible: ["◐", "plausible"], exploratory: ["○", "exploratory"]};
function trustBadge(t, why) {
  const [icon, label] = TRUST[t] || ["", t ?? "–"];
  return `<span class="trust ${TRUST[t] ? t : "other"}" title="${esc(why || (t === "validated" ? "every condition the chr9 MPRA test covered holds" : ""))}">${icon ? `<i aria-hidden="true">${icon}</i>` : ""}${esc(label)}</span>`;
}
function dirCell(r) {
  if (r.p_effect === null || r.p_effect === undefined) return "–";
  return r.direction > 0 ? "↑ alt raises" : r.direction < 0 ? "↓ alt lowers" : '<span class="muted">models disagree</span>';
}

function renderVariants() {
  const d = S.varData;
  if (!d) return;
  $("var-empty").hidden = true;
  $("var-out").hidden = false;
  const muCut = (S.muMax * $("f-mu").value) / 100, sdCut = (S.sdMax * $("f-sd").value) / 100;
  const sdOn = !$("f-sd").disabled && +$("f-sd").value < 100;
  $("f-mu-out").textContent = muCut.toFixed(3);
  $("f-sd-out").textContent = sdOn ? sdCut.toFixed(3) : "off";
  $("sd-caveat").hidden = !sdOn;
  const view = d.rows.filter((r) => {
    if ($("f-train").checked && r.split === "train") return false;
    if ($("f-trust").checked && r.trust !== "validated") return false;
    const a = absMu(r);
    if (muCut > 0 && (a === null || a < muCut)) return false;
    if (sdOn) { const s = sdOf(r); if (s === null || s > sdCut) return false; }
    return true;
  });
  S.varView = view;

  const kt = keyTrack();
  $("var-title").textContent = `${d.n.toLocaleString()} variant${d.n === 1 ? "" : "s"} scored`;
  const R = d.research;
  $("var-sub").textContent = (R ? `Research mode · ${R.cell_type} · P(effect) from ${(S.config.research_mode || {}).spec === "combined" ? d.bundle + " + ChromBPNet" : "ChromBPNet"} + annotations (chr9 gates decided which) · ranked by probability of an effect`
    : `${d.bundle} · ${d.seeds} seeds · effect within ± ${d.radius} bp · ranked by |${kt ? trackLabel(kt) + " effect" : "top effect"}|`)
    + (d.skipped ? ` · ${d.skipped} line${d.skipped > 1 ? "s" : ""} skipped (indels or unreadable)` : "");
  const count = (t) => d.rows.filter((r) => r.tier === t).length;
  const other = d.rows.filter((r) => !["high", "review", "low"].includes(r.tier)).length;
  const tiles = [["high", "High tier"], ["review", "Review tier"], ["low", "Low tier"]].map(([t, l]) =>
    `<div class="tile"><b>${count(t)}</b><span>${tierBadge(t)} ${l === "High tier" && d.tiers ? `≥ ${d.tiers.high.toFixed(3)}` : l === "Review tier" && d.tiers ? `≥ ${d.tiers.review.toFixed(3)}` : ""}</span></div>`);
  if (other) tiles.push(`<div class="tile"><b>${other}</b><span>not scored (ref mismatch or chromosome not loaded)</span></div>`);
  if (d.on_training_chroms) tiles.push(`<div class="tile"><b>${d.on_training_chroms}</b><span><span class="split train"></span>on training chromosomes: the model saw this sequence</span></div>`);
  if (R) {                                               // research mode: budget and trust replace the tier tiles
    const [lo, hi] = R.budget.interval;
    tiles.length = 0;
    tiles.push(`<div class="tile hero"><b>${R.budget.expected.toFixed(1)}</b><span>expected real effects in your top ${R.budget.n} (90% interval ${lo}–${hi})</span></div>`);
    for (const t of ["validated", "plausible", "exploratory"]) {
      tiles.push(`<div class="tile"><b>${R.trust[t] || 0}</b><span>${trustBadge(t)}</span></div>`);
    }
    if (R.trust["not scored"]) tiles.push(`<div class="tile"><b>${R.trust["not scored"]}</b><span>not scored (ref mismatch or chromosome not loaded)</span></div>`);
  }
  $("var-tiles").innerHTML = tiles.join("");

  // research mode: expected real effects as the budget grows (cumulative sum of probabilities)
  const ps = R ? d.rows.map((r) => r.p_effect).filter((v) => v !== null && v !== undefined) : [];
  if (R && ps.length >= 3) {
    let mean = 0, varsum = 0;
    const pts = [], band = [];
    ps.forEach((p, i) => {
      mean += p; varsum += p * (1 - p);
      const half = 1.645 * Math.sqrt(varsum);
      pts.push({x: i + 1, y: mean});
      band.push({x: i + 1, lo: Math.max(0, mean - half), hi: mean + half});
    });
    lineChart($("var-coverage"), {
      title: "Expected real effects by budget (top N by probability)", height: 200, crosshair: true,
      series: [{name: "expected", color: "var(--s1)", noMarkers: true, points: pts, band}],
      xDomain: [1, ps.length], yMax: niceMax(band.at(-1).hi), xFmt: (v) => Math.round(v), yFmt: (v) => v.toFixed(0),
      xLabel: "variants tested, best first", refX: {value: Math.min(R.budget.n, ps.length)},
      tip: (p) => `<div class="t-head">Top ${p.x}</div><div class="t-row"><span>expected real effects</span><span>${p.y.toFixed(1)}</span></div>`
        + `<div class="t-row"><span>approx. 90% band</span><span>${band[p.x - 1].lo.toFixed(1)}–${band[p.x - 1].hi.toFixed(1)}</span></div>`
        + `<div class="t-row"><span>hit rate</span><span>${pct(p.y / p.x)}</span></div>`,
    });
  }
  // coverage of the user's own variants under the |effect| filter
  const vals = d.rows.map(absMu).filter((v) => v !== null).sort((a, b) => a - b);
  if (R) {
    // chart drawn above
  } else if (vals.length >= 3) {
    const xmax = vals.at(-1), pts = [];
    for (let k = 0; k <= 60; k++) {
      const c = (xmax * k) / 60;
      pts.push({x: c, y: vals.filter((v) => v >= c).length / vals.length});
    }
    const series = [{name: "kept", color: "var(--s1)", noMarkers: true, points: pts}];
    if (d.tiers) {
      series.push({name: "tier cut-offs", color: "var(--ink)", noLine: true,
                   points: [["high", d.tiers.high], ["review", d.tiers.review]].filter(([, c]) => c <= xmax)
                     .map(([t, c]) => ({x: c, y: vals.filter((v) => v >= c).length / vals.length, tier: t}))});
    }
    lineChart($("var-coverage"), {
      title: "Your variants kept by the minimum |effect| filter", height: 180, series, xDomain: [0, xmax], yMax: 1,
      yFmt: (v) => `${Math.round(v * 100)}%`, xFmt: (v) => v.toFixed(2), xLabel: `|${kt ? trackLabel(kt) : "top"} effect| (log scale units)`,
      refX: muCut > 0 ? {value: muCut} : null,
      tip: (p, s) => p.tier ? `<div class="t-head">${p.tier} tier cut-off</div><div class="t-row"><span>|effect| ≥</span><span>${p.x.toFixed(3)}</span></div><div class="t-row"><span>variants kept</span><span>${pct(p.y)}</span></div>`
        : `${pct(p.y)} kept at ≥ ${p.x.toFixed(3)}`,
    });
  } else {
    $("var-coverage").innerHTML = "";
  }

  // table
  const head = `<tr><th>#</th><th>Variant</th><th>Chromosome</th>`
    + (R ? "<th>P(effect)</th><th>Trust</th><th>Direction</th>" : "") + `<th>Tier</th>`
    + (kt ? `<th>${trackLabel(kt)} effect</th>` + (d.seeds > 1 && !R ? `<th>Seed SD</th>` : "") : "")
    + (R ? "<th>ChromBPNet log2FC</th>" : `<th>Largest effect</th><th>Track</th>`) + "</tr>";
  const shown = view.slice(0, 500);
  const body = shown.map((r, i) => `<tr data-i="${i}" class="${S.selected === r ? "sel" : ""}${R && r.in_budget ? " budget" : ""}">
      <td>${i + 1}</td><td>${esc(r.id)}<div class="sub">${esc(r.ref)}&gt;${esc(r.alt)}</div></td>
      <td><span class="split ${r.split === "train" ? "train" : ""}">${esc(r.chrom)} · ${esc(r.split)}</span></td>`
    + (R ? `<td>${r.p_effect === null ? "–" : pct(r.p_effect)}</td><td>${trustBadge(r.trust, r.trust_reasons)}</td><td>${dirCell(r)}</td>` : "")
    + `<td>${tierBadge(r.tier)}</td>`
    + (kt ? `<td>${fmtNum(r[`mu_${kt}`])}</td>` + (d.seeds > 1 && !R ? `<td>${fmtNum(r[`sd_${kt}`])}</td>` : "") : "")
    + (R ? `<td>${fmtNum(r.cbp_logfc)}</td>` : `<td>${fmtNum(r.top_effect)}</td><td>${r.top_effect === null ? "–" : trackLabel(r.top_track)}</td>`) + "</tr>").join("");
  $("var-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  $("var-count").textContent = `${view.length.toLocaleString()} of ${d.n.toLocaleString()} shown${view.length > 500 ? " (first 500 listed; the TSV has all)" : ""}. `
    + (R ? `Shaded rows fall inside your budget of ${R.budget.n}. ${R.meaning}. Hover a trust label for its reasons. `
         + (R.umap === "unknown" ? "Mappability could not be read, so no variant is labelled validated. " : "") : "")
    + "Click a row to compare reference and alternate predictions. " + (d.notes || []).join(" ");
  for (const tr of $("var-table").querySelectorAll("tbody tr")) {
    tr.addEventListener("click", () => openOverlay(shown[+tr.dataset.i]));
  }
}

$("var-download").addEventListener("click", () => {
  const d = S.varData;
  if (!d) return;
  const cols = Object.keys(d.rows[0] || {});
  const lines = [cols.join("\t"), ...S.varView.map((r) => cols.map((c) => r[c] ?? "").join("\t"))];
  download(new Blob([lines.join("\n") + "\n"], {type: "text/tab-separated-values"}), `${d.bundle}_variants.tsv`);
});
$("detail-close").addEventListener("click", () => { $("var-detail").hidden = true; S.selected = null; renderVariants(); });

async function openOverlay(row) {
  if (!row || row.top_effect === null) {
    $("var-error").textContent = "this variant was not scored (reference mismatch or chromosome not loaded)";
    return;
  }
  S.selected = row;
  renderVariants();
  $("var-detail").hidden = false;
  $("detail-title").textContent = `${row.id}: reference vs alternate`;
  $("detail-sub").textContent = "Loading…";
  $("detail-chart").innerHTML = "";
  try {
    const o = await (await postJSON("/api/predict/variant-overlay", {bundle: S.varData.bundle_dir,
      chrom: row.chrom, pos: row.pos, ref: row.ref, alt: row.alt})).json();
    const n = o.ref_mean[0].length;
    $("detail-sub").textContent = `${o.chrom}:${fmtBp(o.start)}–${fmtBp(o.start + n * o.bin_size)} · seed mean · ${o.units}. `
      + "The dashed line marks the variant. Effects are small next to the signal, so the two lines often overlap: the table gives the numbers.";
    $("detail-legend").innerHTML = `<span><i style="background:var(--axis);height:5px"></i>Reference (${o.ref})</span><span><i style="background:var(--s2)"></i>Alternate (${o.alt})</span>`;
    const panels = o.tracks.map((t, k) => ({name: t, color: trackColor(t, k), layers: [
      {kind: "line", values: o.ref_mean[k], color: "var(--axis)", width: 5},
      {kind: "line", values: o.alt_mean[k], color: "var(--s2)", width: 1.5}]}));
    const wrap = $("detail-chart");
    trackPanels(wrap, {start: o.start, binSize: o.bin_size, n, chrom: o.chrom, panels, marker: o.variant_bin, panelHeight: 46,
      tooltip: (i) => o.tracks.map((t, k) => `<div class="t-row"><span>${trackLabel(t)}</span><span>${fmtNum(o.ref_mean[k][i])} → ${fmtNum(o.alt_mean[k][i])}</span></div>`).join("")});
    const tbl = document.createElement("table");
    tbl.className = "data";
    tbl.innerHTML = `<thead><tr><th>Track</th><th>Effect (seed mean)</th>${S.varData.seeds > 1 ? "<th>Seed SD</th>" : ""}<th>Change at the variant's bin</th></tr></thead><tbody>`
      + o.tracks.map((t, k) => `<tr><td>${trackLabel(t)}</td><td>${fmtNum(row[`mu_${t}`])}</td>${S.varData.seeds > 1 ? `<td>${fmtNum(row[`sd_${t}`])}</td>` : ""}<td>${fmtNum(o.delta_log1p_bin[k])}</td></tr>`).join("")
      + "</tbody>";
    wrap.appendChild(tbl);
    $("var-detail").scrollIntoView({behavior: "smooth", block: "nearest"});
  } catch (err) {
    $("detail-sub").textContent = err.message;
  }
}

/* ------------------------------------------------------------------ evidence (measured results) */
const GATES = {abs_mu: ["Largest |effect|", "var(--s1)", null], random: ["Random", "var(--ink-2)", "5 4"],
               sd: ["Lowest seed spread", "var(--s2)", null]};
function renderEvidence() {
  const ev = S.evidence;
  if (!ev || $("tab-variants").hidden) return;
  if (!ev.tiers && !ev.risk_coverage) { $("evidence").hidden = true; return; }
  if (ev.tiers) {
    const th = ev.tiers.thresholds;
    $("ev-sub").textContent = `Thresholds fixed on ${th.measured_on} (top 5% and top 20% of |${trackLabel(th.track)} effect|), then applied unchanged to the chr9 test set and to HepG2. Cells: share of variants in the tier that are real allelic effects (emVars) in the MPRA, with a 95% CI that resamples GWAS loci.`;
    const ci = (x) => `${pct(x.emvar_rate)} <span class="sub">[${pct(x.ci[0], 0)}, ${pct(x.ci[1], 0)}]</span>`;
    $("ev-tiers").innerHTML = "<thead><tr><th>MPRA set</th><th>High</th><th>Review</th><th>Low</th><th>All variants</th><th>n</th></tr></thead><tbody>"
      + Object.entries(ev.tiers.by_set).map(([k, v]) => `<tr><td>${esc(k)}${k === "K562 chr8" ? ' <span class="sub">(thresholds set here)</span>' : ""}</td>
        <td>${ci(v.high)}</td><td>${ci(v.review)}</td><td>${ci(v.low)}</td><td>${pct(v.base)}</td><td>${v.n.toLocaleString()}</td></tr>`).join("")
      + "</tbody>";
  }
  if (ev.risk_coverage) {
    const sets = Object.entries(ev.risk_coverage);
    const ymax = niceMax(Math.max(...sets.flatMap(([, v]) => v.rows.map((r) => r.emvar_rate))) * 1.1);
    $("rc-legend").innerHTML = Object.values(GATES).map(([n, c, dash]) => `<span><i class="${dash ? "dash" : ""}" style="background:${c}"></i>${n}</span>`).join("");
    $("rc-charts").innerHTML = "";
    const divs = sets.map(() => {                     // lay out every chart before measuring any width
      const div = document.createElement("div");
      div.className = "chart";
      $("rc-charts").appendChild(div);
      return div;
    });
    for (const [k, [cell, v]] of sets.entries()) {
      const div = divs[k];
      const series = Object.entries(GATES).map(([g, [name, color, dash]]) => ({name, color, dash,
        points: v.rows.filter((r) => r.gate === g).map((r) => ({x: r.coverage, y: r.emvar_rate, n: r.n}))}));
      lineChart(div, {title: `${cell === "HEPG2" ? "HepG2" : cell}, chr9 (${v.n.toLocaleString()} variants, ${v.emvar} emVars)`,
        series, xDomain: [1.0, 0.4], xTicks: [1.0, 0.8, 0.6, 0.4], yMax: ymax, directLabels: true, labelAt: "min",
        xFmt: (x) => `${Math.round(x * 100)}%`, yFmt: (y) => `${Math.round(y * 100)}%`, xLabel: "Share of variants kept →",
        tip: (p, s) => `<div class="t-head">${s.name}</div><div class="t-row"><span>kept</span><span>${pct(p.x, 0)} (${p.n.toLocaleString()})</span></div><div class="t-row"><span>emVar rate</span><span>${pct(p.y)}</span></div>`});
    }
  }
}

/* ------------------------------------------------------------------ retraining */
const STEPS = ["preflight", "estimate", "train", "eval", "decide"];
function stepState(step, state) {
  const li = document.querySelector(`#rt-pipeline li[data-step="${step}"]`);
  if (li) { if (state) li.dataset.state = state; else delete li.dataset.state; }
}
function retrainBody(go) {
  const f = new FormData($("rt-form"));
  const body = Object.fromEntries(f.entries());
  for (const k of ["freeze_steps", "steps"]) body[k] = parseInt(body[k], 10);
  for (const k of ["lr", "aux_dropout"]) body[k] = parseFloat(body[k]);
  body.go = go;
  body.confirm = go ? $("rt-confirm").value.trim() : "";
  return body;
}
function resetRetrainView() {
  STEPS.forEach((s) => stepState(s, null));
  $("rt-checks").innerHTML = "";
  $("rt-estimate").hidden = true;
  $("rt-decision").hidden = true;
  $("rt-log").textContent = "";
}

async function runRetrain(go) {
  $("rt-error").textContent = "";
  const btn = go ? $("rt-go") : $("rt-dry");
  busy(btn, true);
  try {
    const r = await postJSON("/api/retrain", retrainBody(go));
    await consumeStream(r);
  } catch (err) {
    $("rt-error").textContent = err.message;
  } finally {
    busy(btn, false);
    loadHistory();
  }
}
$("rt-form").addEventListener("submit", (e) => { e.preventDefault(); runRetrain(false); });
$("rt-go").addEventListener("click", () => runRetrain(true));

async function consumeStream(resp) {
  const reader = resp.body.getReader(), dec = new TextDecoder();
  let buf = "", go = false, sawDecision = false, current = null;
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let k;
    while ((k = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, k);
      buf = buf.slice(k + 2);
      if (!chunk.startsWith("data: ")) continue;
      const ev = JSON.parse(chunk.slice(6));
      if (ev.line !== undefined) { $("rt-log").textContent += ev.line + "\n"; $("rt-log").scrollTop = 1e9; }
      if (ev.type === "start") {
        resetRetrainView();
        go = ev.go;
        current = "preflight";
        stepState("preflight", "running");
        $("rt-log").textContent = `$ modal ${ev.command}\n`;
      } else if (ev.type === "check") {
        const row = document.createElement("div");
        row.className = `check-row ${ev.status}`;
        row.innerHTML = `<span class="st">${{ok: "✓ pass", warn: "⚠ warn", fail: "✕ fail"}[ev.status]}</span><span>${esc(ev.check)}</span><span class="d">${esc(ev.detail)}</span>`;
        $("rt-checks").appendChild(row);
      } else if (ev.type === "estimate") {
        stepState("preflight", "ok");
        stepState("estimate", "ok");
        $("rt-estimate").hidden = false;
        $("rt-estimate").innerHTML = `<b>~$${ev.usd.toFixed(2)}</b> of GPU training, plus about $0.10–0.30 for evaluation<div class="sub">${esc(ev.line)}</div>`;
        current = go ? "train" : null;
        if (go) stepState("train", "running");
      } else if (ev.type === "decision") {
        sawDecision = true;
        stepState("train", "ok");
        stepState("eval", "ok");
        stepState("decide", ev.promote ? "ok" : "fail");
      } else if (ev.type === "log") {
        if (/pre-flight failed/.test(ev.line)) { stepState("preflight", "fail"); current = null; }
        if (/^dry run/.test(ev.line)) ["train", "eval", "decide"].forEach((s) => stepState(s, "skipped"));
        if (go && current === "train" && /deep|eval/i.test(ev.line)) { stepState("train", "ok"); stepState("eval", "running"); current = "eval"; }
      } else if (ev.type === "done") {
        if (ev.code !== 0 && current && !sawDecision) stepState(current, "fail");
        if (ev.code !== 0) $("rt-error").textContent = `modal exited with code ${ev.code}: see the log`;
        if (ev.result) renderDecision(ev.result, $("rt-decision"));
        $("rt-log-wrap").open = ev.code !== 0;
      }
    }
  }
}

function renderDecision(d, box) {
  box.hidden = false;
  box.className = `decision ${d.promote ? "promote" : "keep"}`;
  const seeds = Object.entries(d.per_seed).map(([s, r]) => `<tr><td>${esc(s)}</td><td>${pct(r.share)}</td>
     <td>${r.gain ? `${r.gain.value >= 0 ? "+" : ""}${(100 * r.gain.value).toFixed(1)} pts [${(100 * r.gain.ci[0]).toFixed(1)}, ${(100 * r.gain.ci[1]).toFixed(1)}]` : "–"}</td>
     <td>${esc(r.verdict || "–")}</td><td>${r.calibration_failures}</td></tr>`).join("");
  box.innerHTML = `<b>${d.promote ? "✓ Promoted" : "Kept the incumbent"}</b> · ${esc(d.tag)} · ${esc(d.chrom || "")}
    <div class="sub">${d.reasons.map(esc).join("; ")}</div>
    <table class="data" style="margin-top:8px"><thead><tr><th>Seed</th><th>Share of ceiling</th><th>vs incumbent (95% CI)</th><th>Verdict</th><th>Calibration failures</th></tr></thead>
    <tbody>${seeds}</tbody></table>
    <div class="sub">Incumbent: ${pct(d.incumbent)} of the replicate ceiling.</div>`;
}

async function loadHistory() {
  try {
    const rows = await (await api("/api/retrain/results")).json();
    if (!rows.length) return;
    $("rt-history").innerHTML = "";
    for (const d of rows) {
      const div = document.createElement("div");
      $("rt-history").appendChild(div);
      renderDecision(d, div);
    }
  } catch { /* history is optional */ }
}

/* ------------------------------------------------------------------ start-up */
async function init() {
  S.config = await (await api("/api/config")).json();
  for (const b of S.config.bundles) S.bundles[b.dir] = b;

  if (!S.config.bundles.length) {
    $("locus-error").textContent = "No bundles found: start the server with --bundles pointing at a directory of bundles.";
  }
  fillBundles($("locus-bundle"), () => true, "k562-final");
  fillBundles($("var-bundle"), (b) => b.kind === "sequence", "k562-ensemble");
  const sync = (sel, info) => { const b = S.bundles[sel.value]; if (b) $(info).innerHTML = bundleSummary(b); };
  $("var-bundle").addEventListener("change", () => sync($("var-bundle"), "var-bundle-info"));
  sync($("var-bundle"), "var-bundle-info");

  const rm = S.config.research_mode;
  $("var-research").hidden = !rm;
  if (rm) {
    $("var-cell").innerHTML = '<option value="">Off: effect tiers only</option>'
      + rm.cell_types.map((c) => `<option value="${esc(c.key)}">${esc(c.name)}${c.validated ? " (MPRA-validated)" : ""}</option>`).join("");
    $("var-cell").addEventListener("change", () => {
      const on = !!$("var-cell").value;
      $("var-radius").disabled = on;
      if (on) $("var-radius").value = "128";
      if (on && $("var-bundle").value !== rm.sequence_bundle && S.bundles[rm.sequence_bundle]) {
        $("var-bundle").value = rm.sequence_bundle;
        $("var-bundle").dispatchEvent(new Event("change"));
      }
    });
  }

  const chroms = Object.keys(S.config.genome);
  $("locus-chrom").innerHTML = chroms.map((c) => `<option>${c}</option>`).join("");
  if (!chroms.length) $("locus-error").textContent = "No genome loaded: start the server with --genome <FASTA or directory>.";
  $("locus-examples").innerHTML = S.config.examples.map((e, i) => `<button type="button" data-ex="${i}" title="${esc(e.why)}">${esc(e.label)}</button>`).join("");
  for (const b of $("locus-examples").querySelectorAll("button")) {
    b.addEventListener("click", () => {
      const e = S.config.examples[+b.dataset.ex];
      $("locus-chrom").value = e.chrom;
      $("locus-center").value = fmtBp(e.center);
      document.querySelector('input[name="mode"][value="locus"]').checked = true;
      onMode();
      $("locus-form").requestSubmit();
    });
  }
  const ex = S.config.examples[0];
  if (ex) { $("locus-chrom").value = ex.chrom; $("locus-center").value = fmtBp(ex.center); }

  $("locus-atac").innerHTML = S.config.atac_presets.map((p) => `<option>${esc(p)}</option>`).join("")
    + '<option value="__path">Another bigWig (path or URL)…</option>';
  $("locus-atac").addEventListener("change", () => { $("locus-atac-path").hidden = $("locus-atac").value !== "__path"; });
  $("locus-atac-path").hidden = $("locus-atac").value !== "__path";
  $("locus-bundle").addEventListener("change", onLocusBundle);
  for (const r of document.querySelectorAll('input[name="mode"]')) r.addEventListener("change", onMode);
  onLocusBundle();

  $("rt-config").innerHTML = S.config.train_configs.map((c) => `<option ${c === "mini" ? "selected" : ""}>${c}</option>`).join("");
  const canRun = S.config.modal && S.config.repo;
  $("rt-dry").disabled = !canRun;
  $("rt-go").disabled = !(canRun && S.config.allow_spend);
  $("rt-confirm").disabled = !(canRun && S.config.allow_spend);
  $("rt-spend-hint").innerHTML = !canRun
    ? (S.config.repo ? "The modal CLI is not installed here." : "No regulome-lite checkout found: start the server from the repository.")
    : S.config.allow_spend ? "Spends Modal credit: about $0.20 for 3 seeds × 5,000 steps on an A10, plus evaluation."
      : "Paid runs are off. To allow them, restart with <code>regulome&nbsp;ui&nbsp;--allow-spend</code>.";

  S.evidence = await (await api("/api/evidence")).json();
  const tab = location.hash.slice(1);
  showTab(TABS.includes(tab) ? tab : "locus");
  loadHistory();

  // re-attach to a retraining job started before a page reload
  const j = await (await api("/api/retrain/job")).json();
  if (j.job) consumeStream(await api("/api/retrain/stream"));
}

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (S.locusRes && !$("tab-locus").hidden) renderLocus(S.locusRes);
    if (!$("tab-variants").hidden) { renderEvidence(); if (S.varData) renderVariants(); }
  }, 150);
});

init().catch((err) => { $("locus-error").textContent = `Could not load the workbench: ${err.message}`; });
