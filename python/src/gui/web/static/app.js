/* PiCar-X Control Center — 外部のライブラリを使わない画面（サーバーは src/gui/web/server.py） */
"use strict";

let TOKEN = document.querySelector('meta[name="picarx-token"]').getAttribute("content");
const STAGES = {
  candidate: tr("候補"),
  approved: tr("有効"),
  rejected: tr("却下"),
  archived: tr("廃止"),
};
const STAGE_HELP = {
  candidate: tr("まだ判断していない"),
  approved: tr("走行に使ってよい"),
  rejected: tr("問題があり使わない"),
  archived: tr("前は使っていた"),
};
const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
const state = { catalog: null, workflows: null, phases: [], jobs: [], timers: [], robot: null, machines: [], machine: null };

/* ------------------------------------------------------------------ DOM helpers */

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  applyProps(el, props);
  appendKids(el, kids);
  return el;
}
const SVGNS = "http://www.w3.org/2000/svg";
function s(tag, props, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  applyProps(el, props, true);
  appendKids(el, kids);
  return el;
}
function applyProps(el, props, svg) {
  if (!props) return;
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "style" && typeof v === "object") {
      // CSS の変数（--ph など）は setProperty でしか入らない
      for (const [name, value] of Object.entries(v)) {
        if (name.startsWith("--")) el.style.setProperty(name, value);
        else el.style[name] = value;
      }
    }
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else if (!svg && k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
}
function appendKids(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
}

const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  wrench: '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3.5 17.5l3 3 5.8-5.8a4 4 0 0 0 5.4-5.4l-2.6 2.6-2.3-.6-.6-2.3z"/>',
  cube: '<path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>',
  compare: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  db: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  flow: '<circle cx="5" cy="6" r="2.5"/><circle cx="5" cy="18" r="2.5"/><circle cx="19" cy="12" r="2.5"/><path d="M7.5 6c6 0 4 6 9 6M7.5 18c6 0 4-6 9-6"/>',
  road: '<path d="M6 21L10 3M18 21L14 3M12 7v2M12 13v2M12 19v1"/>',
  play: '<path d="M7 4l13 8-13 8z"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  chat: '<path d="M21 12a8 8 0 0 1-8 8H4l2-3.2A8 8 0 1 1 21 12z"/><path d="M9 10.5h7M9 14h4"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.8 5.6 3.8 9s-1.2 6.4-3.8 9c-2.6-2.6-3.8-5.6-3.8-9S9.4 5.6 12 3z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/>',
  reload: '<path d="M20 11a8 8 0 1 0-2.3 6.3"/><path d="M20 4v7h-7"/>',
  book: '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v17H6.5A2.5 2.5 0 0 0 4 21.5z"/><path d="M4 21.5A2.5 2.5 0 0 1 6.5 19H20v3H6.5"/>',
};
document.querySelectorAll("i[data-icon]").forEach((/** @type {HTMLElement} */ i) => {
  i.innerHTML = `<svg viewBox="0 0 24 24">${ICONS[i.dataset.icon] || ""}</svg>`;
});

/* ------------------------------------------------------------------ format */

const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtInt = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString(tr.language === "en" ? "en-US" : "ja-JP"));
const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const short = (hash, n = 8) => (hash ? String(hash).slice(0, n) : "—");
function fmtDate(iso, withYear) {
  if (!iso) return "—";
  const d = new Date(String(iso).replace(/([+-]\d{2})(\d{2})$/, "$1:$2"));
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n) => String(n).padStart(2, "0");
  const date = `${withYear ? d.getFullYear() + "/" : ""}${d.getMonth() + 1}/${d.getDate()}`;
  return `${date} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
function duration(a, b) {
  if (!a) return "—";
  const t0 = new Date(String(a).replace(/([+-]\d{2})(\d{2})$/, "$1:$2"));
  const t1 = b ? new Date(String(b).replace(/([+-]\d{2})(\d{2})$/, "$1:$2")) : new Date();
  const sec = Math.max(0, Math.round((t1.getTime() - t0.getTime()) / 1000));
  if (sec < 60) return tr`${sec}秒`;
  if (sec < 3600) return tr`${Math.floor(sec / 60)}分${sec % 60}秒`;
  return tr`${Math.floor(sec / 3600)}時間${Math.floor((sec % 3600) / 60)}分`;
}
const stageBadge = (stage) => h("span", { class: `badge stage-${stage}`, title: STAGE_HELP[stage] }, STAGES[stage] || stage);
const HEALTH_TEXT = { ok: tr("問題なし"), warn: tr("注意"), error: tr("要対応"), unknown: tr("不明") };
const healthBadge = (level, text) => h("span", { class: `health ${level}` }, text || HEALTH_TEXT[level]);
/** 「確認すること」の1件。すること（太字）と、その理由 */
const alertText = (a) => h("div", { class: "alert-text" }, h("b", {}, a.text),
  a.details.length ? h("ul", {}, a.details.map((d) => h("li", {}, d))) : null);
const STATUS_TEXT = { running: tr("実行中"), succeeded: tr("成功"), failed: tr("失敗"), stopped: tr("停止"), unknown: tr("不明") };
const statusDot = (st) => h("span", { class: `status-dot ${st}` }, STATUS_TEXT[st] || st);
const BODY_SOURCE = { recorded: tr("収集の時に記録した版"), date: tr("セッションの日時から決めた版") };
function bodyBadge(id, source, changed) {
  if (!id) return h("span", { class: "muted" }, "—");
  const title = [BODY_SOURCE[source], changed ? tr("記録した後に版の中身が書き換えられた") : null].filter(Boolean).join(tr("・"));
  return h("a", { class: `badge body${changed ? " changed" : ""}`, href: "#/body", title: title || tr("車体の版"), onclick: (e) => e.stopPropagation() }, id, source === "date" ? h("span", { class: "est" }, tr("推定")) : null);
}

/* ------------------------------------------------------------------ MLOps phases */

// フェーズの定義（名前、色、アイコン、画面）はサーバー（src/workflows.py の PHASES）から読む。
// ランチャーと同じ色と絵を使う。番号は並び順にだけ使い、画面には出さない
const phaseById = (id) => state.phases.find((p) => p.id === id);
const loopPhases = () => state.phases.filter((p) => p.number !== null);
const routePhases = (route) => loopPhases().filter((p) => p.page === route);
const iconSvg = (markup) => `<svg viewBox="0 0 24 24" aria-hidden="true">${markup}</svg>`;
function phaseIcon(p, extra) {
  const el = h("span", { class: `ph-icon ${extra || ""}`, style: { "--ph": p.color }, title: `${p.title}: ${p.summary}` });
  el.innerHTML = iconSvg(p.icon);
  return el;
}

/** フェーズごとに「流れているもの」の量。0 の段階へは粒を流さない */
function phaseCounts(c) {
  if (!c) return null;
  return {
    prepare: (c.bodies || []).length,
    collect: c.summary.sessions,
    curate: c.sessions.filter((x) => x.annotation_hash || x.manifest_hash).length,
    train: c.models.length,
    evaluate: c.cv.length + c.models.filter((m) => m.stage !== "candidate").length,
    // デプロイの記録がなくても、Pi の走行記録にモデルの版があれば、そのモデルは Pi に入っていた
    deploy: (c.deployments || []).length + (c.summary.deployed.version ? 1 : 0) + (c.summary.last_pi_run?.model_version ? 1 : 0),
    operate: c.summary.runs,
  };
}

let flowSeq = 0;
/** MLOps の流れの図。段階を線でつなぎ、記録のある区間に粒を流す。実走行からデータ収集へ戻る輪も描く
 *  nodes: 各段階の下に出す中身（なければ名前だけの小さい図）。current: 強調する段階
 *  @param {{ counts: Record<string, any>, current?: string[], details?: Record<string, any[]>, compact?: boolean }} options */
function flowDiagram({ counts, current = [], details, compact }) {
  const ps = loopPhases();
  const gid = `flow-grad-${++flowSeq}`;
  const svg = s("svg", { class: "flow-track", "aria-hidden": "true" });
  const nodes = ps.map((p) => {
    const d = details?.[p.id];
    return h("a", { class: `flow-node ${current.includes(p) ? "on" : ""} ${counts && !counts[p.id] ? "idle" : ""}`, href: `#/${p.page}`, style: { "--ph": p.color }, title: p.summary, "aria-current": current.includes(p) ? "step" : null },
      phaseIcon(p, "orb"),
      h("span", { class: "flow-name" }, p.title),
      d ? [h("span", { class: "flow-value" }, d[0], h("small", {}, d[1])), h("span", { class: "flow-foot" }, d[2])] : null);
  });
  const row = h("div", { class: "flow-row", style: { gridTemplateColumns: `repeat(${ps.length}, minmax(0, 1fr))` } }, nodes);
  const box = h("div", { class: `flow ${compact ? "compact" : ""}`, role: "img", "aria-label": tr`開発の流れ: ${ps.map((p) => p.title).join(" → ")} → ${ps[1]?.title || ""}へ戻る` }, svg, row);
  // 置いた場所の実際の大きさで描く（縦横の伸び縮みで粒がつぶれないように）
  const draw = () => {
    const B = box.getBoundingClientRect();
    if (!B.width) return;
    const orbs = nodes.map((n) => n.querySelector(".orb").getBoundingClientRect());
    const xs = orbs.map((o) => o.left + o.width / 2 - B.left);
    const y = orbs[0].top + orbs[0].height / 2 - B.top;
    const W = B.width, H = B.height, r = compact ? 8 : 14;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", W); svg.setAttribute("height", H);
    const grad = s("linearGradient", { id: gid, gradientUnits: "userSpaceOnUse", x1: xs[0], x2: xs[xs.length - 1], y1: 0, y2: 0 },
      ps.map((p, i) => s("stop", { offset: i / Math.max(1, ps.length - 1), "stop-color": p.color })));
    const parts = [s("defs", {}, grad)];
    const flowing = (i) => !counts || (counts[ps[i].id] > 0 && counts[ps[i + 1].id] > 0);
    for (let i = 0; i < xs.length - 1; i++) {
      const d = `M${xs[i]},${y} H${xs[i + 1]}`;
      parts.push(s("path", { class: "flow-base", d }));
      if (flowing(i)) parts.push(s("path", { class: "flow-dots", d, stroke: `url(#${gid})` }));
    }
    // 実走行 → データ収集 の輪（下を回って、データ収集の手前で本線に合流する）
    if (xs.length > 2) {
      const R = W - 4, L = (xs[0] + xs[1]) / 2, yb = H - 3;
      const d = `M${xs[xs.length - 1]},${y} H${R - r} Q${R},${y} ${R},${y + r} V${yb - r} Q${R},${yb} ${R - r},${yb} H${L + r} Q${L},${yb} ${L},${yb - r} V${y + r} Q${L},${y} ${L + r},${y}`;
      parts.push(s("path", { class: "flow-base loop", d }));
      if (!counts || counts.operate > 0) parts.push(s("path", { class: "flow-dots loop", d, stroke: `url(#${gid})` }));
    }
    svg.replaceChildren(...parts);
  };
  let last = "";
  new ResizeObserver(() => { const k = `${Math.round(box.clientWidth)}x${Math.round(box.clientHeight)}`; if (k !== last) { last = k; draw(); } }).observe(box);
  return h("div", { class: "flow-scroll" }, box);
}

/** サイドバーの「開発の流れ」。フェーズを縦に並べ、線に沿って粒が流れる */
function buildNavFlow() {
  const holder = document.getElementById("nav-flow");
  if (!holder || !state.phases.length) return;
  const ps = loopPhases();
  holder.style.setProperty("--flow-grad", `linear-gradient(to bottom, ${ps.map((p) => p.color).join(", ")})`);
  holder.replaceChildren(...ps.map((p) => h("a", { href: `#/${p.page}`, "data-route": p.page, style: { "--ph": p.color }, title: p.summary },
    phaseIcon(p), h("span", { class: "nav-text" }, h("span", {}, p.title),
      // 画面の名前がフェーズの名前と同じ時（デプロイ）は繰り返さない
      ROUTES[p.page]?.[0] && ROUTES[p.page][0] !== p.title ? h("small", {}, ROUTES[p.page][0]) : null))));
}

/** 画面の上に置く「今どのフェーズか」の流れの図と、そのフェーズで使うツール */
function phaseHeader(route) {
  const mine = routePhases(route);
  if (!mine.length) return null;
  const workflows = state.workflows || [];
  const blocks = mine.map((p) => h("div", { class: "phase-block", style: { "--ph": p.color } },
    h("div", { class: "phase-title" }, phaseIcon(p, "solid"), h("div", {}, h("b", {}, p.title), h("span", {}, p.summary))),
    h("div", { class: "phase-tools" }, workflows.filter((w) => w.phase === p.id && !w.why_not).map((w) =>
      h("button", { type: "button", class: `small ${w.moves_car ? "danger-ghost" : "ghost"}`, title: w.description, onclick: () => launch(w.id) },
        w.title, w.moves_car ? h("span", { class: "tiny-badge" }, tr("車体が動く")) : null)))));
  return h("section", { class: "phase-head" },
    flowDiagram({ counts: phaseCounts(state.catalog), current: mine, compact: true }),
    h("div", { class: "phase-blocks" }, blocks));
}
function setPagePhase(route) {
  const el = document.getElementById("page-phase");
  el.replaceChildren(...routePhases(route).map((p) => phaseIcon(p, "solid")));
}

/* ------------------------------------------------------------------ api */

/* トークンはサーバーの起動ごとに変わる。開いたままの画面から緊急停止も送れるよう、新しいトークンを
   受け取って送り直す（断られた要求は何も実行していないので、2回は動かない） */
let renewing = null;
let restarted = false; // 画面のファイルも新しいかもしれないので、次に画面を移る時に読み直す
function renewToken() {
  renewing ||= (async () => {
    try {
      const page = new DOMParser().parseFromString(await (await fetch("/", { cache: "no-store" })).text(), "text/html");
      const token = page.querySelector('meta[name="picarx-token"]')?.getAttribute("content");
      if (!token || token === TOKEN) return false;
      TOKEN = token;
      restarted = true;
      return true;
    } finally { renewing = null; }
  })();
  return renewing;
}

/** サーバーの API を呼ぶ。返す値の形は呼ぶ側が決める（src/gui/web/api.d.ts）
 *  @param {string} path
 *  @param {{ method?: "GET" | "POST", body?: unknown }} [options]
 *  @returns {Promise<any>} */
async function api(path, { method = "GET", body } = {}) {
  const send = () => {
    /** @type {Record<string, string>} */
    const headers = { "X-PicarX-Token": TOKEN, "X-PicarX-Language": tr.language };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    return fetch(`/api${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  };
  let res;
  try {
    const used = TOKEN;
    res = await send();
    if (res.status === 401 && (used !== TOKEN || await renewToken())) res = await send();
  } catch {
    // ブラウザの「Failed to fetch」はサーバーに届かなかった時に出る
    throw new Error(tr("Control Center のサーバーが止まっています。`uv run python -m src.gui.web` で起動し直し、ページを開き直してください"));
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}
async function loadCatalog(fresh) {
  state.catalog = await api(`/catalog${fresh ? "?fresh=1" : ""}`);
  return state.catalog;
}
async function loadWorkflows() {
  if (!state.workflows) state.workflows = await api(`/workflows${state.machine ? `?machine=${encodeURIComponent(state.machine)}` : ""}`);
  return state.workflows;
}
const frameUrl = (sid, i) => `/api/sessions/${encodeURIComponent(sid)}/frames/${i}.jpg?token=${encodeURIComponent(TOKEN)}`;

function toast(message, kind) {
  const el = h("div", { class: `toast ${kind || ""}` }, message);
  document.getElementById("toasts").append(el);
  setTimeout(() => el.remove(), kind === "error" ? 7000 : 4000);
}

/* ------------------------------------------------------------------ tooltip */

const tip = document.getElementById("tooltip");
function showTip(evt, title, rows) {
  tip.replaceChildren(
    h("div", { class: "tt-title" }, title),
    ...(rows || []).map(([color, label, value]) =>
      h("div", { class: "tt-row" }, h("span", {}, color ? h("i", { style: { background: color } }) : null, label), h("b", {}, value)),
    ),
  );
  tip.hidden = false;
  const pad = 14;
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const hideTip = () => (tip.hidden = true);

/* ------------------------------------------------------------------ charts */

/** 折れ線。series = [{name, color, points: [[x, y], ...]}]。凡例と線の端の名前を付け、なぞると値を出す。
 *  文字の大きさが変わらないよう、置いた場所の実際の幅で描き直す */
function lineChart(opts) {
  if (!opts.series.some((sr) => sr.points.length)) return h("div", { class: "empty" }, tr("データがありません"));
  const legend = opts.series.length > 1
    ? h("div", { class: "legend" }, opts.series.map((sr) => h("span", {}, h("i", { style: { background: sr.color } }), sr.name)))
    : null;
  const plot = h("div");
  let lastWidth = 0;
  const ro = new ResizeObserver(() => {
    const w = Math.round(plot.clientWidth);
    if (w && Math.abs(w - lastWidth) > 4) { lastWidth = w; plot.replaceChildren(lineSvg(opts, w)); }
  });
  ro.observe(plot);
  return h("div", { class: "chart" }, legend, h("div", { class: "muted small" }, opts.yLabel), plot);
}
function lineSvg({ series, xLabel, yLabel, height = 250, marker, yFormat = (v) => fmt(v, 3) }, width) {
  const W = Math.max(320, width), H = height, m = { l: 52, r: 76, t: 12, b: 40 };
  const all = series.flatMap((sr) => sr.points);
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(0, ...ys), y1 = Math.max(...ys);
  if (y1 === y0) y1 = y0 + 1;
  const step = niceStep((y1 - y0) / 4);
  y1 = Math.ceil(y1 / step) * step;
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": tr`${yLabel} の推移` });
  for (let v = y0; v <= y1 + 1e-9; v += step) {
    svg.append(s("line", { class: v === y0 ? "base-line" : "grid-line", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
    svg.append(s("text", { class: "tick", x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, yFormat(v)));
  }
  const xticks = niceTicks(x0, x1, Math.max(3, Math.floor(W / 110)));
  for (const v of xticks) svg.append(s("text", { class: "tick", x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  svg.append(s("text", { class: "axis-title", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, xLabel));
  if (marker) {
    svg.append(s("line", { x1: X(marker.x), x2: X(marker.x), y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-dasharray": "3 3" }));
    svg.append(s("text", { class: "tick", x: X(marker.x) + 4, y: m.t + 10 }, marker.label));
  }
  const labels = [];
  series.forEach((sr) => {
    const d = sr.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    svg.append(s("path", { d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": sr.dash || null }));
    const last = sr.points[sr.points.length - 1];
    if (series.length <= 4 && last) labels.push({ y: Y(last[1]), x: X(last[0]), name: sr.name });
  });
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 14) labels[i].y = labels[i - 1].y + 14;
  labels.forEach((l) => svg.append(s("text", { class: "direct", x: l.x + 8, y: l.y + 4 }, l.name)));
  // なぞった位置の縦線と点
  const cross = s("line", { class: "cross", y1: m.t, y2: H - m.b, visibility: "hidden" });
  const dots = series.map((sr) => s("circle", { r: 4.5, fill: sr.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }));
  svg.append(cross, ...dots);
  const hit = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  const xsSorted = [...new Set(xs)].sort((a, b) => a - b);
  hit.addEventListener("mousemove", (evt) => {
    const box = svg.getBoundingClientRect();
    const vx = ((evt.clientX - box.left) / box.width) * W;
    const xv = x0 + ((vx - m.l) / (W - m.l - m.r)) * (x1 - x0);
    const near = xsSorted.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a), xsSorted[0]);
    cross.setAttribute("x1", X(near)); cross.setAttribute("x2", X(near)); cross.setAttribute("visibility", "visible");
    const rows = [];
    series.forEach((sr, i) => {
      const p = sr.points.find((q) => q[0] === near);
      if (p) {
        dots[i].setAttribute("cx", X(p[0])); dots[i].setAttribute("cy", Y(p[1])); dots[i].setAttribute("visibility", "visible");
        rows.push([sr.color, sr.name, yFormat(p[1])]);
      } else dots[i].setAttribute("visibility", "hidden");
    });
    showTip(evt, `${xLabel} ${near}`, rows);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); hideTip(); });
  svg.append(hit);
  return svg;
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const n = raw / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
}
function niceTicks(a, b, count) {
  if (a === b) return [a];
  const step = Math.max(1, Math.round(niceStep((b - a) / count)));
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b; v += step) out.push(v);
  if (out[0] - a >= step / 2) out.unshift(a);
  return out;
}

/** 横棒（値の大きさ）。rows = [{name, value, text, color}]
 *  @param {{ name: string, value: number, text?: string, color?: string, extra?: any[][] }[]} rows
 *  @param {{ max?: number, title?: string }} [options] */
function hbars(rows, { max, title } = {}) {
  const top = max || Math.max(...rows.map((r) => r.value || 0), 1e-9);
  const nameW = Math.min(280, Math.max(64, ...rows.map((r) => String(r.name).length * (tr.language === "en" ? 7.5 : 13) + 8)));
  return h("div", { class: "hbars", style: { "--name-w": `${nameW}px` } }, rows.map((r) => {
    const fill = h("div", { class: "fill", style: { width: `${Math.max(0, (r.value || 0) / top) * 100}%`, background: r.color || "var(--series-1)" } });
    const row = h("div", { class: "hbar" }, h("span", { class: "name" }, r.name), h("div", { class: "track" }, fill), h("span", { class: "val" }, r.text ?? fmt(r.value, 3)));
    row.addEventListener("mousemove", (e) => showTip(e, title || r.name, [[r.color || "var(--series-1)", r.name, r.text ?? fmt(r.value, 3)], ...(r.extra || [])]));
    row.addEventListener("mouseleave", hideTip);
    return row;
  }));
}

/** 左・直進・右の割合（色は 左=青、直進=灰、右=赤 の対になる配色） */
function distBar(dist) {
  const l = dist.left_ratio || 0, st = dist.straight_ratio || 0, r = dist.right_ratio || 0;
  const el = h("div", { class: "dist", role: "img", "aria-label": tr`左 ${pct(l)} 直進 ${pct(st)} 右 ${pct(r)}` },
    h("span", { class: "l", style: { width: `${l * 100}%` } }),
    h("span", { class: "s", style: { width: `${st * 100}%` } }),
    h("span", { class: "r", style: { width: `${r * 100}%` } }));
  el.addEventListener("mousemove", (e) => showTip(e, tr("舵角の分布"), [["var(--div-neg)", tr("左"), pct(l)], ["var(--div-mid)", tr("直進"), pct(st)], ["var(--div-pos)", tr("右"), pct(r)]]));
  el.addEventListener("mouseleave", hideTip);
  return el;
}
const distLegend = () => h("div", { class: "legend" },
  h("span", {}, h("i", { class: "box", style: { background: "var(--div-neg)" } }), tr("左")),
  h("span", {}, h("i", { class: "box", style: { background: "var(--div-mid)" } }), tr("直進")),
  h("span", {}, h("i", { class: "box", style: { background: "var(--div-pos)" } }), tr("右")));

/* ------------------------------------------------------------------ table */

/** 並べ替えのできる表。cols = [{key, label, num, render(row), sort(row)}]
 *  @param {any[]} cols
 *  @param {any[]} rows
 *  @param {{ onRow?: (row: any) => void, empty?: string, sortKey?: string, desc?: boolean, rowClass?: (row: any) => string | undefined }} [options] */
function table(cols, rows, { onRow, empty = tr("データがありません"), sortKey, desc = false, rowClass } = {}) {
  if (!rows.length) return h("div", { class: "empty" }, empty);
  let key = sortKey, down = desc;
  const tbody = h("tbody");
  const head = h("tr");
  const draw = () => {
    const col = cols.find((c) => c.key === key);
    const sorted = col ? [...rows].sort((a, b) => {
      const va = (col.sort || ((r) => r[col.key]))(a), vb = (col.sort || ((r) => r[col.key]))(b);
      const cmp = va === vb ? 0 : va === null || va === undefined ? 1 : vb === null || vb === undefined ? -1 : va < vb ? -1 : 1;
      return down ? -cmp : cmp;
    }) : rows;
    tbody.replaceChildren(...sorted.map((r) => h("tr", { class: [onRow ? "click" : "", rowClass ? rowClass(r) : ""].join(" "), onclick: onRow ? () => onRow(r) : null },
      cols.map((c) => h("td", { class: c.num ? "num" : "" }, c.render ? c.render(r) : r[c.key] ?? "—")))));
    head.replaceChildren(...cols.map((c) => h("th", {
      class: `${c.num ? "num" : ""} ${c.nosort ? "" : "sortable"}`,
      title: c.title,
      onclick: c.nosort ? null : () => { down = key === c.key ? !down : false; key = c.key; draw(); },
    }, c.label, key === c.key ? h("span", { class: "arrow" }, down ? "▼" : "▲") : null)));
  };
  draw();
  return h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, head), tbody));
}

/* ------------------------------------------------------------------ modal */

/** @param {{ title: string, body: any, actions: (close: () => void) => Node[], wide?: boolean }} options */
function modal({ title, body, actions, wide }) {
  const root = document.getElementById("modal-root");
  const close = () => { root.replaceChildren(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  const back = h("div", { class: "modal-back", onclick: (e) => { if (e.target === back) close(); } },
    h("div", { class: wide ? "modal wide" : "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
      h("header", {}, h("h2", {}, title)),
      h("div", { class: "body" }, body),
      h("footer", {}, actions(close))));
  root.replaceChildren(back);
  const first = back.querySelector("input, textarea, select, button");
  if (first) first.focus();
  return close;
}

/* ------------------------------------------------------------------ launching tools */

function nextVersion() {
  const nums = (state.catalog?.models || []).map((m) => parseInt(String(m.version).replace(/\D/g, ""), 10)).filter((n) => !Number.isNaN(n));
  return `v${String((nums.length ? Math.max(...nums) : 0) + 1).padStart(3, "0")}`;
}

/* 引数の文字列 ⇔ フォーム。フォルダやファイルの引数（src/workflows.py の PATH_ARGS）は欄と「選ぶ…」にする */
function tokenize(text) {
  const out = [];
  const re = /"((?:[^"\\]|\\.)*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(text))) out.push(m[1] !== undefined ? m[1].replace(/\\(.)/g, "$1") : m[2] ?? m[3]);
  return out;
}
const quoteArg = (s) => (s === "" || /[\s"'\\]/.test(s) ? `"${s.replace(/(["\\])/g, "\\$1")}"` : s);
/** 引数の文字列を、パスの欄（fields）とほかの引数（rest）に分ける
 *  @returns {{ fields: { flag: string, value: string, input?: HTMLInputElement }[], rest: string }} */
function parseArgs(text, specs) {
  const toks = tokenize(text);
  const fields = [], rest = [];
  for (let i = 0; i < toks.length; i++) {
    const [flag, inline] = toks[i].split(/=(.*)/s);
    if (specs[flag]) {
      const value = inline ?? (toks[i + 1] !== undefined && !toks[i + 1].startsWith("--") ? toks[++i] : "");
      fields.push({ flag, value });
    } else rest.push(toks[i]);
  }
  return { fields, rest: rest.map(quoteArg).join(" ") };
}
// 位置で決まる引数（push など）が先に来るよう、ほかの引数を前に置く
const composeArgs = (rest, fields) => [rest.trim(), ...fields.filter((f) => f.value.trim()).map((f) => `${f.flag} ${quoteArg(f.value.trim())}`)].filter(Boolean).join(" ");
async function loadPathArgs() {
  if (!state.pathArgs) state.pathArgs = await api("/path_args").catch(() => ({}));
  return state.pathArgs;
}

/** プロジェクト（python/）の中のフォルダやファイルを選ぶ。選んだ相対パスを返す（やめたら null） */
function pickPath(spec, current) {
  return new Promise((resolve) => {
    const isNew = spec.kind === "new";
    const parts = String(current || "").split("/").filter(Boolean);
    let dir = spec.kind === "dir" ? parts.join("/") : parts.slice(0, -1).join("/");
    const name = isNew ? h("input", { type: "text", class: "mono", value: parts[parts.length - 1] || "", spellcheck: false }) : null;
    const crumbs = h("div", { class: "picker-crumbs" });
    const list = h("div", { class: "picker-list", role: "listbox" });
    const here = h("span", { class: "mono small muted" });
    const join = (...xs) => xs.filter(Boolean).join("/");
    const fileOk = (f) => !spec.exts?.length || spec.exts.some((x) => f.name.toLowerCase().endsWith(x));
    let back;
    const onKey = (e) => { if (e.key === "Escape") { e.stopImmediatePropagation(); finish(null); } };
    function finish(value) { back.remove(); document.removeEventListener("keydown", onKey, true); resolve(value); }
    const row = (icon, label, onclick, extra) => h("div", { class: "picker-row", role: "option", tabindex: 0, onclick, onkeydown: (e) => { if (e.key === "Enter") onclick(); } },
      h("span", { class: "picker-icon" }, icon), h("span", { class: "picker-name" }, label), extra || null);
    const showHere = () => { here.textContent = isNew ? join(dir, name.value) || "—" : spec.kind === "dir" ? dir || tr("python（一番上）") : ""; };
    async function open(path) {
      list.replaceChildren(h("div", { class: "loading" }, h("span", { class: "spinner" })));
      let res;
      try { res = await api(`/browse?path=${encodeURIComponent(path)}`); } catch (err) { list.replaceChildren(h("div", { class: "alert error" }, err.message)); return; }
      dir = res.path;
      const segs = dir ? dir.split("/") : [];
      crumbs.replaceChildren(h("a", { href: "#", onclick: (e) => { e.preventDefault(); open(""); } }, "python"),
        ...segs.flatMap((sg, i) => [h("span", { class: "muted" }, " / "), h("a", { href: "#", onclick: (e) => { e.preventDefault(); open(segs.slice(0, i + 1).join("/")); } }, sg)]));
      showHere();
      const files = spec.kind === "dir" ? [] : res.files.filter(fileOk);
      list.replaceChildren(
        dir ? row("↰", tr("1つ上へ"), () => open(segs.slice(0, -1).join("/"))) : "",
        ...res.dirs.map((d) => row("📁", d, () => open(join(dir, d)),
          spec.kind === "dir" ? h("button", { type: "button", class: "small ghost", onclick: (e) => { e.stopPropagation(); finish(join(dir, d)); } }, tr("選ぶ")) : null)),
        ...files.map((f) => row("📄", f.name, () => { if (isNew) { name.value = f.name; showHere(); } else finish(join(dir, f.name)); },
          h("span", { class: "muted small" }, f.size >= 1048576 ? `${fmt(f.size / 1048576, 1)} MB` : `${fmt(f.size / 1024, 1)} KB`))),
        !res.dirs.length && !files.length ? h("div", { class: "empty small" }, spec.kind === "file" ? tr`${spec.exts.join(" / ")} のファイルがありません` : tr("フォルダがありません")) : "",
        res.truncated ? h("div", { class: "muted small" }, tr("先頭だけを表示しています")) : "");
    }
    if (name) name.addEventListener("input", showHere);
    const hint = spec.kind === "dir" ? tr("フォルダを開いて「このフォルダを選ぶ」か、行の「選ぶ」を押します")
      : spec.kind === "file" ? tr`${spec.exts.join(" / ")} のファイルを押して選びます`
      : tr("置き場所のフォルダを開き、名前を決めて「ここに作る」を押します");
    back = h("div", { class: "modal-back picker-back", onclick: (e) => { if (e.target === back) finish(null); } },
      h("div", { class: "modal picker", role: "dialog", "aria-modal": "true", "aria-label": tr`${spec.label}を選ぶ` },
        h("header", {}, h("h2", {}, tr`${spec.label}を選ぶ`)),
        h("div", { class: "body" }, h("div", { class: "muted small" }, hint), crumbs, list,
          name ? h("label", { class: "field" }, h("span", {}, tr("名前")), name) : null),
        h("footer", {}, here, h("span", { style: { flex: 1 } }),
          h("button", { type: "button", class: "ghost", onclick: () => finish(null) }, tr("キャンセル")),
          spec.kind === "dir" ? h("button", { type: "button", onclick: () => finish(dir) }, tr("このフォルダを選ぶ")) : null,
          isNew ? h("button", { type: "button", onclick: () => { if (!name.value.trim()) return toast(tr("名前を入れてください"), "error"); finish(join(dir, name.value.trim())); } }, tr("ここに作る")) : null)));
    document.body.append(back);
    document.addEventListener("keydown", onKey, true);
    open(dir);
  });
}

async function launch(workflowId, presetArgs) {
  const workflows = await loadWorkflows();
  const specs = await loadPathArgs();
  const wf = workflows.find((w) => w.id === workflowId);
  if (!wf) return toast(tr("ツールが見つかりません"), "error");
  if (wf.why_not) return toast(tr`${machineName()} では使えません: ${wf.why_not}`, "error");
  let initial = presetArgs ?? wf.arguments;
  if (wf.id === "train" && presetArgs === undefined) initial = initial.replace(/models\/v\d+/, `models/${nextVersion()}`);
  const models = state.catalog?.models || [];
  const approved = models.filter((m) => m.usable).map((m) => m.version);
  // フォームの中身。fields はフォルダやファイルの引数、rest はそれ以外の引数
  let fields = [];
  const rest = h("input", { type: "text", class: "mono", spellcheck: false, style: { width: "100%" }, placeholder: tr("なし") });
  const formBox = h("div", { class: "stack", style: { gap: "10px" } });
  const preview = h("code", { class: "cmd-preview" });
  const warnBox = h("div", { class: "warn-box small", hidden: true }, tr("このモデルはまだ「有効」ではありません。先に採否を決めることを勧めます。"));
  const current = () => composeArgs(rest.value, fields);
  const refresh = () => {
    preview.textContent = `uv run python -m ${wf.module} ${current()}`;
    const m = /models\/([A-Za-z0-9_.-]+)/.exec(current());
    warnBox.hidden = !(wf.id === "deploy_push" && m && !approved.includes(m[1]));
  };
  rest.addEventListener("input", refresh);
  const fill = (text) => {
    const parsed = parseArgs(text, specs);
    fields = parsed.fields;
    rest.value = parsed.rest;
    formBox.replaceChildren(...fields.map((f) => {
      const spec = specs[f.flag];
      const input = h("input", { type: "text", class: "mono", value: f.value, spellcheck: false, oninput: (e) => { f.value = e.target.value; refresh(); } });
      f.input = input;
      return h("div", { class: "field" },
        h("span", {}, spec.label, h("code", { class: "flag" }, f.flag)),
        h("div", { class: "path-row" }, input, h("button", { type: "button", class: "ghost", onclick: async () => {
          const picked = await pickPath(spec, input.value);
          if (picked !== null) { input.value = f.value = picked; refresh(); }
        } }, tr("選ぶ…"))));
    }), h("label", { class: "field" }, h("span", {}, fields.length ? tr("ほかの引数") : tr("実行引数")), rest));
    refresh();
  };
  fill(initial);
  const preset = wf.examples.length
    ? h("select", { onchange: (e) => { if (e.target.value) fill(e.target.value); } },
      h("option", { value: "" }, tr("例から選ぶ…")), wf.examples.map(([label, value]) => h("option", { value }, label)))
    : null;
  // モデルのフォルダを含むツールは、版の一覧からも選べる（欄の models/<版> を置き換える）
  const swapModel = (text, v) => text.replace(/models\/[A-Za-z0-9_.-]+/, `models/${v}`);
  const modelPick = /models\/v\d+/.test(initial) && wf.id !== "train" && models.length
    ? h("select", { onchange: (e) => {
      for (const f of fields) if (/models\/[A-Za-z0-9_.-]+/.test(f.value)) { f.value = swapModel(f.value, e.target.value); f.input.value = f.value; }
      rest.value = swapModel(rest.value, e.target.value);
      refresh();
    } }, models.map((m) => h("option", { value: m.version, selected: initial.includes(`models/${m.version}`) }, tr`${m.version}（${STAGES[m.stage]}）`)))
    : null;
  const carCheck = wf.moves_car ? h("input", { type: "checkbox" }) : null;
  const confirmCheck = wf.confirm ? h("input", { type: "checkbox" }) : null;
  modal({
    title: tr`${wf.title} を起動`,
    body: [
      h("div", { class: "row", style: { gap: "8px", flexWrap: "nowrap", alignItems: "flex-start" } },
        phaseById(wf.phase) ? phaseIcon(phaseById(wf.phase)) : null,
        h("span", { class: "ink-2" }, phaseById(wf.phase) ? h("b", {}, `${phaseById(wf.phase).title}: `) : null, wf.description,
          " ", h("a", { href: manualHref(wf.id), onclick: () => document.getElementById("modal-root").replaceChildren() }, tr("使い方 →")))),
      state.machine ? h("div", { class: "small" }, tr("機体: "), h("b", {}, machineName())) : null,
      modelPick ? h("label", { class: "field" }, h("span", {}, tr("モデル")), modelPick) : null,
      preset ? h("label", { class: "field" }, h("span", {}, tr("操作の例")), preset) : null,
      formBox,
      h("div", { class: "field" }, h("span", {}, tr("実行するコマンド")), preview),
      warnBox,
      wf.kind === "window" ? h("div", { class: "muted small" }, tr("別のウィンドウが開きます。")) : null,
      confirmCheck ? h("label", { class: "check warn-box" }, confirmCheck, h("span", {}, wf.confirm)) : null,
      carCheck ? h("label", { class: "check danger-box" }, carCheck, h("span", {}, h("b", {}, tr("車体が動きます。")), tr(" 周囲に人・物・段差がなく、すぐ緊急停止できることを確認しました。"))) : null,
    ],
    actions: (close) => [
      h("button", { class: "ghost", type: "button", onclick: close }, tr("キャンセル")),
      h("button", {
        type: "button",
        class: wf.moves_car ? "danger" : "",
        onclick: async (e) => {
          if (carCheck && !carCheck.checked) return toast(tr("安全の確認にチェックを入れてください"), "error");
          if (confirmCheck && !confirmCheck.checked) return toast(tr("確認にチェックを入れてください"), "error");
          e.target.disabled = true;
          try {
            const job = await api("/jobs", { method: "POST", body: { workflow: wf.id, machine: state.machine, args: current(), confirm_moves_car: !!carCheck?.checked, confirmed: !!confirmCheck?.checked } });
            close();
            toast(tr`${wf.title} を起動しました`);
            location.hash = `#/jobs/${job.id}`;
          } catch (err) {
            e.target.disabled = false;
            toast(err.message, "error");
          }
        },
      }, wf.moves_car ? tr("安全を確認して起動") : tr("起動")),
    ],
  });
}

/* ------------------------------------------------------------------ views: overview */

function card(title, sub, ...body) {
  return h("section", { class: "card" }, title ? h("div", { class: "card-head" }, h("h2", {}, title), sub ? h("span", { class: "sub" }, sub) : null) : null, body);
}
function stat(label, value, unit, foot) {
  return h("div", { class: "card stat" }, h("span", { class: "label" }, label), h("span", { class: "value" }, value, unit ? h("small", {}, unit) : null), foot ? h("span", { class: "foot" }, foot) : null);
}

/** 開発の流れ（MLOps のフェーズ）ごとの今の状態。押すとそのフェーズの画面へ */
function pipeline(c) {
  const sm = c.summary;
  const cvCount = c.cv.filter((x) => x.kind === "cross_validation").length;
  const values = {
    prepare: [sm.body_current || tr("未登録"), tr("今の車体"), tr`${(c.bodies || []).length} 版を登録`],
    collect: [fmtInt(sm.sessions), tr("セッション"), tr`${fmtInt(sm.frames)} フレーム・${fmt(sm.hours * 60, 1)} 分`],
    curate: [c.sessions.filter((x) => x.annotation_hash).length, tr("件のラベル"), tr`マニフェスト ${c.sessions.filter((x) => x.manifest_hash).length} / ${c.sessions.length}`],
    train: [sm.models, tr("モデル"), sm.latest ? tr`最新 ${sm.latest}` : tr("まだない")],
    evaluate: [cvCount, tr("件の交差検証"), tr`有効なモデル ${sm.usable_models}`],
    deploy: sm.deployed.version
      ? [sm.deployed.version, tr("Pi で使用中"), sm.deployed.at ? tr`${fmtDate(sm.deployed.at)} にデプロイ` : ""]
      : [sm.last_pi_run?.model_version || "—", tr("Pi で使用中"), sm.last_pi_run ? tr("走行記録から") : tr("デプロイの記録なし")],
    operate: [sm.runs, tr("回の走行"), tr`自律 ${fmt(c.runs.reduce((a, r) => a + r.autonomous_s, 0) / 60, 1)} 分`],
  };
  if (!state.phases.length) return null;
  return h("section", { class: "card flow-card" },
    h("div", { class: "card-head" }, h("h2", {}, tr("開発の流れ")), h("span", { class: "sub" }, tr("光っている区間に記録があります"))),
    flowDiagram({ counts: phaseCounts(c), details: values }));
}

async function viewOverview(root) {
  const c = await loadCatalog();
  const sm = c.summary;
  const latest = c.models.find((m) => m.version === sm.latest);
  const facts = h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", {}, tr("モデルの状態"))),
    h("div", { class: "facts" },
      fact(tr("Pi で使用中"), sm.deployed.version, sm.deployed.at ? tr`${fmtDate(sm.deployed.at)} にデプロイ` : tr("デプロイの記録なし")),
      fact(tr("Pi の最後の走行で使った版"), sm.last_pi_run?.model_version, sm.last_pi_run ? tr`${fmtDate(sm.last_pi_run.started_at)} の走行` : tr("走行の記録なし")),
      fact(tr("最新のモデル"), sm.latest, latest ? tr`${fmtDate(latest.created_at)} 作成・${STAGES[latest.stage]}` : ""),
      fact(tr("最新の有効なモデル"), sm.latest_approved, sm.latest_approved ? tr("採用済みでトレーサビリティに誤りなし") : tr("まだない"))));
  const alerts = c.alerts;
  const jobs = await api("/jobs");
  root.append(
    h("p", { class: "lead" }, tr("データ収集から学習、評価、デプロイ、実走行までを管理します。")),
    h("div", { class: "stack" },
      pipeline(c),
      facts,
      h("div", { class: "grid cols-2" },
        card(tr("確認すること"), tr`${alerts.length} 件`, alerts.length
          ? h("div", { class: "stack", style: { gap: "8px" } }, alerts.slice(0, 12).map((a) => h("a", { class: `alert ${a.level}`, href: a.href, style: { color: "var(--ink)", textDecoration: "none" } }, healthBadge(a.level === "info" ? "unknown" : a.level, a.level === "info" ? tr("情報") : null), alertText(a), h("span", { class: "do" }, `${a.action} →`))))
          : h("div", { class: "empty" }, tr("確認することはありません"))),
        card(tr("最近のジョブ"), "", table([
          { key: "status", label: tr("状態"), render: (j) => statusDot(j.status) },
          { key: "title", label: tr("ツール") },
          { key: "started_at", label: tr("開始"), render: (j) => fmtDate(j.started_at) },
          { key: "dur", label: tr("時間"), render: (j) => duration(j.started_at, j.ended_at), nosort: true },
        ], jobs.slice(0, 6), { onRow: (j) => (location.hash = `#/jobs/${j.id}`), empty: tr("まだジョブはありません。「ツール」から起動できます") }))),
      card(tr("最近の走行"), null, runsTable(c.runs.slice(-6).reverse()))));
}
function fact(label, value, foot) {
  return h("div", { class: "fact" }, h("div", { class: "label" }, label),
    h("div", { class: "value" }, value ? h("a", { href: `#/models/${value}` }, value) : h("span", { class: "muted" }, "—")),
    h("div", { class: "foot" }, foot));
}

/* ------------------------------------------------------------------ views: models */

async function viewModels(root, _params, query) {
  const c = await loadCatalog();
  let filter = query.get("stage") || "all";
  const holder = h("div");
  const draw = () => {
    const rows = c.models.filter((m) => filter === "all" || m.stage === filter);
    holder.replaceChildren(table([
      { key: "version", label: tr("版"), render: (m) => h("span", { class: "row", style: { gap: "6px" } }, h("b", { class: "mono" }, m.version), m.version === c.summary.latest ? h("span", { class: "badge tag" }, tr("最新")) : null, m.deployed ? h("span", { class: "badge outline" }, tr("Pi で使用中")) : null), sort: (m) => m.version },
      { key: "stage", label: tr("採否"), render: (m) => stageBadge(m.stage) },
      { key: "health", label: tr("トレーサビリティ"), render: (m) => healthBadge(m.health), sort: (m) => ({ error: 0, warn: 1, ok: 2 })[m.health] },
      { key: "created_at", label: tr("作成"), render: (m) => fmtDate(m.created_at, true) },
      { key: "sessions", label: tr("学習データ"), render: (m) => tr`${m.train_sessions.length + m.val_sessions.length} セッション / ${fmtInt(m.total_samples)}`, sort: (m) => m.total_samples },
      { key: "body", label: tr("車体"), title: tr("学習データを集めた車体の版"), render: (m) => (m.body_versions?.length ? h("span", { class: "row", style: { gap: "4px" } }, m.body_versions.map((b) => bodyBadge(b, m.body_source === "date" ? "date" : "recorded"))) : "—"), sort: (m) => (m.body_versions || []).join(",") },
      { key: "mae", label: tr("検証 MAE"), num: true, title: tr("検証セッションでの舵角の誤差（度）"), render: (m) => m.validation.steering_mae_deg !== undefined ? `±${fmt(m.validation.steering_mae_deg, 2)}°` : "—", sort: (m) => m.validation.steering_mae_deg },
      { key: "cv", label: tr("交差検証"), num: true, render: (m) => m.cv.length || "—", sort: (m) => m.cv.length },
      { key: "field", label: tr("人の介入/10分"), num: true, title: tr("自律走行10分あたりの人の介入の回数"), render: (m) => fmt(m.field.human_per_10min, 1), sort: (m) => m.field.human_per_10min },
      { key: "commit", label: tr("コード"), render: (m) => h("span", { class: "hash" }, short(m.code.commit, 7) + (m.code.dirty ? "*" : "")), sort: (m) => m.code.commit },
    ], rows, { onRow: (m) => (location.hash = `#/models/${m.version}`), sortKey: "version", desc: true, empty: tr("このステージのモデルはありません") }));
  };
  const seg = h("div", { class: "seg" }, [["all", tr("すべて")], ...Object.entries(STAGES)].map(([k, label]) => {
    const count = k === "all" ? c.models.length : c.models.filter((m) => m.stage === k).length;
    return h("button", { type: "button", class: filter === k ? "on" : "", onclick: (e) => { filter = k; seg.querySelectorAll("button").forEach((b) => b.classList.remove("on")); e.currentTarget.classList.add("on"); draw(); } }, `${label} ${count}`);
  }));
  draw();
  root.append(
    h("p", { class: "lead" }, tr("学習したモデルの一覧です。「有効」は採用済みで、トレーサビリティに誤りがないモデルです。")),
    h("section", { class: "card" },
      h("div", { class: "card-head" }, seg, h("span", { class: "spacer" }),
        h("button", { type: "button", class: "ghost small", onclick: () => (location.hash = "#/compare") }, tr("比較する"))),
      holder));
}

async function viewModel(root, [version]) {
  const c = await loadCatalog();
  const m = c.models.find((x) => x.version === version);
  if (!m) { root.append(h("div", { class: "empty" }, tr`モデル ${version} が見つかりません`)); return; }
  setTitle(tr`モデル ${m.version}`);
  const head = h("section", { class: "card" },
    h("div", { class: "row", style: { gap: "12px", alignItems: "flex-start" } },
      h("div", { style: { flex: 1, minWidth: "240px" } },
        h("div", { class: "row", style: { gap: "8px" } }, h("h2", { class: "mono", style: { fontSize: "22px" } }, m.version), stageBadge(m.stage), healthBadge(m.health),
          m.version === c.summary.latest ? h("span", { class: "badge tag" }, tr("最新")) : null,
          m.deployed ? h("span", { class: "badge outline" }, tr("Pi で使用中")) : null),
        h("div", { class: "muted small", style: { marginTop: "4px" } }, tr`${fmtDate(m.created_at, true)} 作成${m.created_at_source === "file_time" ? tr("（推定）") : ""}・${m.note ? tr`メモ: ${m.note}` : tr("採否のメモなし")}`)),
      h("div", { class: "row" },
        h("button", { type: "button", class: "ghost", onclick: () => stageDialog(m) }, tr("採否を変える")),
        h("button", { type: "button", class: "ghost", onclick: () => verifyDialog(m) }, tr("データを検証")),
        h("button", { type: "button", class: "ghost", onclick: () => launch("bundle", `--model_dir models/${m.version} --output dist/models`) }, tr("バンドル作成")),
        h("button", { type: "button", onclick: () => launch("deploy_push", `push --model_dir models/${m.version}`) }, tr("Pi へデプロイ…")))));
  const tabs = [
    [tr("概要"), () => modelSummary(m, c)],
    [tr("トレーサビリティ"), () => modelLineage(m, c)],
    [tr("学習"), () => modelTraining(m)],
    [tr("評価"), () => modelEval(m, c)],
    [tr("走行・デプロイ"), () => modelField(m, c)],
    [tr("環境"), () => modelEnv(m)],
  ];
  root.append(h("div", { class: "stack" }, head, tabbed(tabs, new URLSearchParams(location.hash.split("?")[1] || "").get("tab"))));
}

function tabbed(tabs, initial) {
  const body = h("div");
  const bar = h("div", { class: "tabs", role: "tablist" });
  const show = (i) => {
    bar.querySelectorAll("button").forEach((b, j) => { b.classList.toggle("on", i === j); b.setAttribute("aria-selected", String(i === j)); });
    body.replaceChildren(tabs[i][1]());
  };
  tabs.forEach(([name], i) => bar.append(h("button", { type: "button", role: "tab", onclick: () => show(i) }, name)));
  const start = Math.max(0, tabs.findIndex(([n]) => n === initial));
  show(start);
  return h("div", {}, bar, body);
}

function checksList(checks) {
  return h("ul", { class: "checks" }, checks.map((ch) => h("li", {}, healthBadge(ch.level, " "), h("span", {}, ch.message))));
}

function modelSummary(m, c) {
  const v = m.validation;
  const hist = m.history || [];
  return h("div", { class: "grid cols-2" },
    card(tr("トレーサビリティと成果物の確認"), "", checksList(m.checks)),
    card(tr("要点"), "", h("dl", { class: "kv" },
      h("dt", {}, tr("検証の誤差")), h("dd", {}, v.steering_mae !== undefined ? `MAE ${fmt(v.steering_mae, 4)}（±${fmt(v.steering_mae_deg, 2)}°）` : "—"),
      h("dt", {}, tr("最良の検証損失")), h("dd", {}, fmt(m.best_val_loss, 4)),
      h("dt", {}, tr("学習データ")), h("dd", {}, tr`学習 ${m.train_sessions.length} / 検証 ${m.val_sessions.length} セッション、${fmtInt(m.train_samples)} / ${fmtInt(m.val_samples)} サンプル`),
      h("dt", {}, tr("エポック")), h("dd", {}, `${hist.length || m.params.epochs || "—"}`),
      h("dt", {}, tr("推論時間（PC）")), h("dd", {}, m.inference_ms_pc ? `${fmt(m.inference_ms_pc, 2)} ms` : "—"),
      h("dt", {}, tr("塞がりの出力")), h("dd", {}, m.blocked_trained ? tr("学習済み") : tr("なし")),
      h("dt", {}, tr("交差検証")), h("dd", {}, m.cv.length ? m.cv.join(", ") : tr("同じデータの交差検証なし")),
      h("dt", {}, tr("Pi での走行")), h("dd", {}, m.field.runs ? tr`${m.field.runs} 回・自律 ${fmt(m.field.autonomous_min, 1)} 分・人の介入 ${fmt(m.field.human_per_10min, 1)} 回/10分` : tr("まだ走っていない")))),
    card(tr("採否の履歴"), "models/registry.json", stageTimeline(m)));
}
function stageTimeline(m) {
  const hist = m.stage_history || [];
  return hist.length
    ? h("ul", { class: "timeline" }, [...hist].reverse().map((e) => h("li", {}, h("div", {}, `${STAGES[e.from] || e.from} → `, stageBadge(e.to)), e.note ? h("div", { class: "ink-2" }, e.note) : null, h("div", { class: "when" }, fmtDate(e.at, true)))))
    : h("div", { class: "empty" }, tr("まだ採否を判断していません"));
}

function modelLineage(m, c) {
  const byId = Object.fromEntries(c.sessions.map((x) => [x.session_id, x]));
  const recorded = Object.fromEntries(m.data_sessions.map((x) => [x.session_id, x]));
  const rows = [...m.train_sessions.map((id) => ({ id, role: tr("学習") })), ...m.val_sessions.map((id) => ({ id, role: tr("検証") }))].map((r) => {
    const cur = byId[r.id];
    const rec = recorded[r.id] || {};
    let level = "unknown", text = tr("記録なし");
    if (!cur) { level = "warn"; text = tr("この PC にない"); }
    else if (rec.manifest_hash && cur.manifest_hash === rec.manifest_hash && rec.manifest_ok !== false) { level = "ok"; text = tr("学習時のまま"); }
    else if (rec.manifest_hash) { level = "error"; text = tr("学習後に変わった"); }
    return { ...r, cur, rec, level, text };
  });
  const job = m.created_by;
  const filters = Object.entries(m.data_filters || {}).filter(([, v]) => typeof v === "number");
  const FILTER_LABEL = {
    skipped_motion_mismatch: tr("指令と動きが食い違い、外した"), skipped_stopped: tr("止まっていたので外した"), kept_for_blocked_only: tr("塞がりの学習だけに使った"),
    relabeled_turn_intent: tr("曲がりの意図を付け直した"), stuck_blocked: tr("引っかかりを塞がりとした"), stuck_unknown: tr("引っかかりの近くで不明にした"),
  };
  return h("div", { class: "stack" },
    h("div", { class: "grid cols-2" },
      card(tr("どのように作られたか"), "", h("dl", { class: "kv" },
        h("dt", {}, tr("コマンド")), h("dd", {}, job ? h("code", {}, job.command) : h("span", { class: "muted" }, tr("記録なし（Control Center の外で学習）"))),
        job ? [h("dt", {}, tr("ジョブ")), h("dd", {}, h("a", { href: `#/jobs/${job.id}` }, job.id), " ", statusDot(job.status))] : null,
        h("dt", {}, tr("コード")), h("dd", {}, m.code.commit ? h("span", { class: "hash" }, m.code.commit) : "—", m.code.dirty ? h("span", { class: "badge confirm-badge", style: { marginLeft: "6px" } }, tr("未コミットの変更あり")) : null),
        h("dt", {}, tr("学習データのハッシュ")), h("dd", {}, h("span", { class: "hash", title: tr("学習サンプル（画像・舵角・セッション）のハッシュ") }, m.data_fingerprint || "—")),
        h("dt", {}, tr("車体の版")), h("dd", {}, m.body_versions?.length ? m.body_versions.map((b) => bodyBadge(b, m.body_source === "date" ? "date" : "recorded")) : "—",
          h("span", { class: "muted small", style: { marginLeft: "6px" } }, m.body_source === "metadata" ? tr("学習の時に記録") : tr("セッションの日時から決めた"))),
        h("dt", {}, tr("ONNX の SHA256")), h("dd", {}, h("span", { class: "hash" }, m.onnx_sha256 || "—")),
        h("dt", {}, tr("成果物")), h("dd", {}, Object.entries(m.artifacts).map(([k, v]) => h("span", { class: `badge ${v ? "outline" : "stage-rejected"}`, style: { marginRight: "4px" } }, `${v ? "✓" : "×"} ${k}`))))),
      card(tr("パラメーター"), tr("metadata.json の params"), h("dl", { class: "kv" }, Object.entries(m.params).flatMap(([k, v]) => [h("dt", { class: "mono" }, k), h("dd", { class: "mono" }, JSON.stringify(v))])))),
    card(tr("どのデータから作られたか"), tr`${rows.length} セッション・マニフェストのハッシュで照合`, table([
      { key: "id", label: tr("セッション"), render: (r) => h("a", { class: "mono", href: `#/data/${r.id}` }, r.id) },
      { key: "role", label: tr("用途") },
      { key: "frames", label: tr("フレーム"), num: true, render: (r) => fmtInt(r.cur?.frames), sort: (r) => r.cur?.frames },
      { key: "collector", label: tr("収集"), render: (r) => r.cur?.collector || "—" },
      { key: "body", label: tr("車体"), render: (r) => bodyBadge(m.body_record?.sessions?.[r.id] || r.cur?.body_version, m.body_record?.sessions?.[r.id] ? "recorded" : r.cur?.body_source, r.cur?.body_changed), sort: (r) => r.cur?.body_version },
      { key: "hash", label: tr("マニフェスト（学習時）"), render: (r) => h("span", { class: "hash" }, short(r.rec.manifest_hash, 12)) },
      { key: "level", label: tr("今のデータ"), render: (r) => healthBadge(r.level, r.text) },
      { key: "ann", label: tr("ラベル"), render: (r) => (m.annotations[r.id] ? h("span", { class: "badge tag" }, short(m.annotations[r.id])) : "—"), nosort: true },
    ], rows)),
    filters.length ? card(tr("学習データの絞り込み"), tr("学習で外した・付け直したフレーム"), hbars(filters.map(([k, v]) => ({ name: FILTER_LABEL[k] || k, value: v, text: fmtInt(v) })), { title: tr("フレーム数") })) : null,
    h("div", {}, h("a", { href: `#/lineage?focus=${encodeURIComponent(`model:${m.version}`)}` }, tr("トレーサビリティの図でこのモデルを見る →"))));
}

function modelTraining(m) {
  const hist = m.history || [];
  if (!hist.length) return h("div", { class: "empty" }, tr("学習の履歴がありません"));
  const best = hist.reduce((a, b) => (b.val_loss < a.val_loss ? b : a), hist[0]);
  return h("div", { class: "stack" },
    card(tr("損失の推移"), tr`最良の検証損失 ${fmt(best.val_loss, 4)}（エポック ${best.epoch}）`, lineChart({
      series: [
        { name: tr("学習"), color: SERIES[0], points: hist.map((e) => [e.epoch, e.train_loss]) },
        { name: tr("検証"), color: SERIES[1], points: hist.map((e) => [e.epoch, e.val_loss]) },
      ],
      xLabel: tr("エポック"), yLabel: tr("損失"), marker: { x: best.epoch, label: tr("最良") }, yFormat: (v) => fmt(v, 3),
    })),
    card(tr("エポックごとの値"), "", table([
      { key: "epoch", label: tr("エポック"), num: true },
      { key: "train_loss", label: tr("学習の損失"), num: true, render: (e) => fmt(e.train_loss, 4) },
      { key: "val_loss", label: tr("検証の損失"), num: true, render: (e) => fmt(e.val_loss, 4) },
    ], hist, { rowClass: (e) => (e.epoch === best.epoch ? "selected" : "") })));
}

function modelEval(m, c) {
  const v = m.validation;
  const dirs = [["left", tr("左")], ["straight", tr("直進")], ["right", tr("右")]];
  const intents = [["any", tr("おまかせ")], ["left", tr("左へ")], ["right", tr("右へ")]];
  const cvs = c.cv.filter((x) => m.cv.includes(x.name));
  return h("div", { class: "stack" },
    h("div", { class: "grid cols-2" },
      card(tr("向き別の誤差（検証）"), tr("舵角の MAE。小さいほどよい"), v.steering_mae_by_direction
        ? hbars(dirs.map(([k, label]) => ({ name: label, value: v.steering_mae_by_direction[k], extra: [[null, tr("サンプル"), fmtInt(v.samples_by_direction?.[k])]] })), { title: tr("向き別の MAE") })
        : h("div", { class: "empty" }, tr("記録なし"))),
      card(tr("行きたい向き（意図）別の誤差"), "", v.steering_mae_by_intent
        ? hbars(intents.map(([k, label]) => ({ name: label, value: v.steering_mae_by_intent[k], extra: [[null, tr("サンプル"), fmtInt(v.samples_by_intent?.[k])]] })), { title: tr("意図別の MAE") })
        : h("div", { class: "empty" }, tr("記録なし")))),
    card(tr("交差検証（同じ学習データ）"), tr("1セッションずつ抜いて評価"), cvs.length
      ? h("div", { class: "stack" }, cvs.map((x) => h("div", {},
        h("div", { class: "row", style: { marginBottom: "6px" } }, h("b", { class: "mono" }, x.name), h("span", { class: "muted small" }, tr`${x.method}・${fmtDate(x.modified_at, true)}`)),
        hbars([
          { name: tr("モデル"), value: x.overall.steering_mae, color: SERIES[0] },
          { name: tr("意図の平均"), value: x.baselines.intent_mean?.steering_mae, color: "var(--div-mid)" },
          { name: tr("常に直進"), value: x.baselines.zero?.steering_mae, color: "var(--div-mid)" },
        ].filter((r) => r.value !== undefined), { title: tr("交差検証の MAE") }))))
      : h("div", { class: "empty" }, tr("このモデルと同じ学習データの交差検証はありません"))),
    gateCard(m),
    m.evaluation ? card(tr("オフライン評価"), "", h("dl", { class: "kv" }, Object.entries(m.evaluation).flatMap(([k, val]) => [h("dt", { class: "mono" }, k), h("dd", {}, typeof val === "number" ? fmt(val, 4) : JSON.stringify(val))]))) : null);
}

// ゲート試験（gate.json）。合格しないモデルは deploy.pi が Pi へ送らない
function gateCard(m) {
  const g = m.gate;
  const sub = tr("ゲート試験のタグの場面を1フレームずつ採点");
  if (!g) return card(tr("ゲート試験"), sub, h("div", { class: "empty" }, tr("未実施。Pi へ送る時に試します")));
  const kinds = [["left", tr("左へ避ける")], ["right", tr("右へ避ける")], ["straight", tr("まっすぐ")]];
  const rows = kinds.filter(([k]) => g.by_kind[k]?.cases).map(([k, label]) => {
    const kind = g.by_kind[k];
    const base = g.baseline_by_kind[k];
    return { name: label, value: kind.rate, text: `${fmt(kind.rate * 100, 0)}%`, color: SERIES[0],
      extra: [[null, tr("合格"), `${fmtInt(kind.passed)}/${fmtInt(kind.cases)}`],
        [null, g.baseline_version || tr("比べる元"), base?.rate == null ? "—" : `${fmt(base.rate * 100, 0)}%`]] };
  });
  // 画像を見ずに決まった舵角を答えるだけのモデルを見分ける
  const measured = [["left", tr("左")], ["right", tr("右")]].filter(([k]) => g.image_use?.[k]?.mae_deg != null);
  const looks = measured.every(([k]) => g.image_use[k].mae_deg < g.image_use[k].blind_mae_deg);
  const seen = measured.map(([k, label]) =>
    tr`${label} ${fmt(g.image_use[k].mae_deg, 1)}°（見ない場合 ${fmt(g.image_use[k].blind_mae_deg, 1)}°）`);
  const verdict = !g.current ? tr("試した後にモデルが変わった") : g.passed ? tr("合格") : tr("不合格");
  return card(tr("ゲート試験"), sub, h("div", { class: "stack" },
    h("div", { class: "row" }, h("b", {}, verdict), h("span", { class: "muted small" }, tr`${fmtInt(g.cases)} フレーム・${fmtDate(g.tested_at, true)}`
      + (g.regressed_frames ? tr`・前は合格して今回不合格 ${fmtInt(g.regressed_frames)}` : ""))),
    rows.length ? hbars(rows, { max: 1, title: tr("種類ごとの合格率") }) : null,
    h("div", { class: "small" }, h("b", {}, tr("画像を見て舵を決めているか: ")), seen.length
      ? tr`${looks ? tr("はい") : tr("いいえ")}。舵角の誤差は、${seen.join(tr("、"))}`
      : tr("この結果では測っていません。もう一度試すと測ります")),
    g.reasons.length ? h("ul", {}, g.reasons.map((r) => h("li", {}, r))) : null));
}

function modelField(m, c) {
  const runs = c.runs.filter((r) => r.model_version === m.version);
  return h("div", { class: "stack" },
    h("div", { class: "grid cols-4" },
      stat(tr("走行"), m.field.runs, tr("回")),
      stat(tr("自律の時間"), fmt(m.field.autonomous_min, 1), tr("分")),
      stat(tr("人の介入"), m.field.human, tr("回"), tr`${fmt(m.field.human_per_10min, 1)} 回/10分`),
      stat(tr("安全の介入"), m.field.safety, tr("回"), tr("障害物・段差・引っかかり"))),
    card(tr("デプロイの履歴"), "data/deployments.jsonl", m.deployments.length
      ? h("ul", { class: "timeline" }, [...m.deployments].reverse().map((d) => h("li", {}, h("div", {}, `${{ push: tr("デプロイして使用中に"), install: tr("デプロイのみ"), rollback: tr("戻した") }[d.action] || d.action} `, healthBadge(d.ok ? "ok" : "error", d.ok ? tr("成功") : tr("失敗"))), h("div", { class: "when" }, fmtDate(d.at, true)))))
      : h("div", { class: "empty" }, tr("デプロイの記録はありません"))),
    card(tr("このモデルの走行"), "", runsTable(runs.reverse())));
}

function modelEnv(m) {
  return h("div", { class: "grid cols-2" },
    card(tr("ソフトウェア"), "", h("dl", { class: "kv" }, Object.entries(m.environment).flatMap(([k, v]) => [h("dt", { class: "mono" }, k), h("dd", { class: "mono" }, v ?? "—")]))),
    card(tr("前処理"), "", h("dl", { class: "kv" }, Object.entries(m.preprocessing).flatMap(([k, v]) => [h("dt", { class: "mono" }, k), h("dd", { class: "mono" }, JSON.stringify(v))]))));
}

function stageDialog(m, preset) {
  let chosen = STAGES[preset] ? preset : m.stage === "approved" ? "archived" : "approved";
  const options = h("div", { class: "stack", style: { gap: "6px" } }, Object.entries(STAGES).map(([k, label]) => {
    const input = h("input", { type: "radio", name: "stage", value: k, checked: k === chosen, onchange: () => (chosen = k) });
    return h("label", { class: "check" }, input, h("span", {}, stageBadge(k), " ", h("span", { class: "ink-2 small" }, STAGE_HELP[k])));
  }));
  const note = h("textarea", { rows: 3, placeholder: tr("例: 交差検証で v005 より MAE が 0.02 小さい") });
  const errors = m.checks.filter((x) => x.level === "error");
  modal({
    title: tr`${m.version} の採否`,
    body: [
      h("div", {}, tr("今: "), stageBadge(m.stage)),
      options,
      h("label", { class: "field" }, h("span", {}, tr("理由")), note),
      errors.length ? h("div", { class: "warn-box small" }, tr("トレーサビリティに誤りがあり、直すまでは「有効」として扱いません: "), errors.map((e) => e.message).join(" / ")) : null,
    ],
    actions: (close) => [
      h("button", { class: "ghost", type: "button", onclick: close }, tr("キャンセル")),
      h("button", { type: "button", onclick: async () => {
        if ((chosen === "approved" || chosen === "rejected") && !note.value.trim()) return toast(tr("有効・却下にする時は理由を書いてください"), "error");
        try {
          await api(`/models/${encodeURIComponent(m.version)}/stage`, { method: "POST", body: { stage: chosen, note: note.value.trim() } });
          close();
          toast(tr`${m.version} を「${STAGES[chosen]}」にしました`);
          await loadCatalog(true);
          render();
        } catch (err) { toast(err.message, "error"); }
      } }, tr("保存")),
    ],
  });
}

function verifyDialog(m) {
  const body = h("div", { class: "loading" }, h("span", { class: "spinner" }), tr("ハッシュを確かめています…"));
  modal({ title: tr`${m.version} の学習データを検証`, body, actions: (close) => [h("button", { type: "button", onclick: close }, tr("閉じる"))] });
  api(`/models/${encodeURIComponent(m.version)}/verify`, { method: "POST", body: {} }).then((res) => {
    const bad = res.sessions.filter((x) => x.ok !== true);
    body.replaceWith(h("div", { class: "stack", style: { gap: "10px" } },
      bad.length ? h("div", { class: "alert error" }, healthBadge("error"), tr`${bad.length} セッションがマニフェストと合いません`) : h("div", { class: "alert info" }, healthBadge("ok"), tr("すべてのセッションがマニフェストと一致しました")),
      table([
        { key: "session_id", label: tr("セッション"), render: (x) => h("span", { class: "mono" }, x.session_id) },
        { key: "ok", label: tr("結果"), render: (x) => healthBadge(x.ok === true ? "ok" : x.ok === false ? "error" : "warn", x.ok === true ? tr("一致") : x.ok === false ? tr("不一致") : tr("なし")) },
        { key: "problems", label: tr("内容"), render: (x) => x.problems.slice(0, 3).join(", ") || "—", nosort: true },
      ], res.sessions)));
  }).catch((err) => body.replaceWith(h("div", { class: "alert error" }, err.message)));
}

/* ------------------------------------------------------------------ views: compare */

async function viewCompare(root, _p, query) {
  const c = await loadCatalog();
  const picked = new Set((query.get("m") || c.models.slice(-3).map((m) => m.version).join(",")).split(",").filter(Boolean));
  const holder = h("div", { class: "stack" });
  const chooser = h("div", { class: "row" }, c.models.map((m) => h("label", { class: "check pill", style: { cursor: "pointer" } },
    h("input", { type: "checkbox", checked: picked.has(m.version), onchange: (e) => { e.target.checked ? picked.add(m.version) : picked.delete(m.version); draw(); } }),
    h("span", { class: "mono" }, m.version), stageBadge(m.stage))));
  const draw = () => {
    const ms = c.models.filter((m) => picked.has(m.version));
    if (!ms.length) { holder.replaceChildren(h("div", { class: "empty" }, tr("比べるモデルを選んでください"))); return; }
    const paramKeys = [...new Set(ms.flatMap((m) => Object.keys(m.params)))].sort();
    const differs = (k) => new Set(ms.map((m) => JSON.stringify(m.params[k]))).size > 1;
    /** 項目、表示、比べる値、違いを強調するか @typedef {[string, (m: any) => any, ((m: any) => any)?, boolean?]} CompareRow */
    /** @type {CompareRow[]} */
    const rowsDef = [
      [tr("採否"), (m) => stageBadge(m.stage)],
      [tr("トレーサビリティ"), (m) => healthBadge(m.health)],
      [tr("作成"), (m) => fmtDate(m.created_at, true)],
      [tr("検証 MAE（度）"), (m) => `±${fmt(m.validation.steering_mae_deg, 2)}°`, (m) => m.validation.steering_mae_deg],
      [tr("最良の検証損失"), (m) => fmt(m.best_val_loss, 4), (m) => m.best_val_loss],
      [tr("学習サンプル"), (m) => fmtInt(m.train_samples)],
      [tr("検証セッション"), (m) => m.val_sessions.join(", ") || "—"],
      [tr("学習データのハッシュ"), (m) => h("span", { class: "hash" }, short(m.data_fingerprint))],
      [tr("車体の版"), (m) => (m.body_versions?.length ? m.body_versions.join(", ") : "—"), null, new Set(ms.map((m) => (m.body_versions || []).join(","))).size > 1],
      [tr("コード"), (m) => h("span", { class: "hash" }, short(m.code.commit, 7) + (m.code.dirty ? "*" : ""))],
      [tr("人の介入/10分"), (m) => fmt(m.field.human_per_10min, 1), (m) => m.field.human_per_10min],
      ...paramKeys.map((k) => /** @type {CompareRow} */ ([`params.${k}`, (m) => h("span", { class: "mono", style: differs(k) ? { fontWeight: 700, color: "var(--accent-ink)" } : {} }, JSON.stringify(m.params[k] ?? null)), null, differs(k)])),
    ];
    const best = (fn) => { const vals = ms.map(fn).filter((x) => x !== null && x !== undefined); return vals.length > 1 ? Math.min(...vals) : null; };
    const grid = h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, tr("項目")), ms.map((m) => h("th", {}, h("a", { class: "mono", href: `#/models/${m.version}` }, m.version))))),
      h("tbody", {}, rowsDef.map(([label, render, value, diff]) => {
        const b = value ? best(value) : null;
        return h("tr", {}, h("td", { class: diff ? "" : "ink-2", style: diff ? { fontWeight: 600 } : {} }, label, diff ? h("span", { class: "badge tag", style: { marginLeft: "6px" } }, tr("違い")) : null),
          ms.map((m) => h("td", { style: b !== null && value(m) === b ? { fontWeight: 700 } : {} }, render(m), b !== null && value(m) === b ? " ◀" : null)));
      }))));
    const curves = ms.length <= 3 && ms.some((m) => (m.history || []).length)
      ? card(tr("検証の損失の推移"), "", lineChart({ series: ms.map((m, i) => ({ name: m.version, color: SERIES[i], points: (m.history || []).map((e) => [e.epoch, e.val_loss]) })), xLabel: tr("エポック"), yLabel: tr("検証の損失") }))
      : ms.length > 3 ? card(tr("検証の損失の推移"), "", h("div", { class: "empty" }, tr("損失の図は3モデルまで表示します"))) : null;
    holder.replaceChildren(card(tr("モデルの比較"), tr("◀ は最良の値。違うパラメーターに印"), grid), curves);
  };
  draw();
  const cvRows = c.cv.filter((x) => x.kind === "cross_validation");
  const cmpRows = c.cv.filter((x) => x.kind === "comparison");
  // compare_cv の判定（ADOPT / KEEP / NOT_COMPARABLE と同じ値）
  const VERDICT = { adopt: ["ok", tr("採用してよい")], keep_current: ["error", tr("採用しない")], not_comparable: ["warn", tr("比べられない")] };
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("モデルの値とパラメーターを並べて比べます。公平に比べるには交差検証の結果を使います。")),
    card(tr("比べるモデル"), "", chooser),
    holder,
    card(tr("交差検証の結果"), "data/cv", table([
      { key: "name", label: tr("名前"), render: (x) => h("b", { class: "mono" }, x.name) },
      { key: "modified_at", label: tr("日時"), render: (x) => fmtDate(x.modified_at, true) },
      { key: "mae", label: tr("MAE（度）"), num: true, render: (x) => `±${fmt(x.overall.steering_mae_deg, 2)}°`, sort: (x) => x.overall.steering_mae_deg },
      { key: "intent_mean", label: tr("基準: 意図の平均"), num: true, render: (x) => `±${fmt(x.baselines.intent_mean?.steering_mae_deg, 2)}°`, sort: (x) => x.baselines.intent_mean?.steering_mae_deg },
      { key: "folds", label: tr("抜いたセッション"), num: true, render: (x) => x.folds.length },
      { key: "params", label: tr("主な設定"), nosort: true, render: (x) => ["turn_intent", "flip_augment", "blocked_loss_weight", "blocked_stuck"].filter((k) => k in x.params).map((k) => `${k}=${JSON.stringify(x.params[k])}`).join(" ") },
      { key: "models", label: tr("モデル"), nosort: true, render: (x) => c.models.filter((m) => m.data_fingerprint && m.data_fingerprint === x.data_fingerprint).map((m) => h("a", { class: "badge tag", href: `#/models/${m.version}`, style: { marginRight: "4px" } }, m.version)) },
    ], cvRows, { sortKey: "modified_at", desc: true, empty: tr("交差検証の結果はありません") })),
    card(tr("採用の判定（交差検証の比較）"), tr("src.e2e.evaluation.compare_cv の結果"), table([
      { key: "name", label: tr("名前"), render: (x) => h("b", { class: "mono" }, x.name) },
      { key: "verdict", label: tr("判定"), render: (x) => { const [lv, t] = VERDICT[x.verdict] || ["unknown", x.verdict || "—"]; return healthBadge(lv, t); } },
      { key: "files", label: tr("比べたもの"), nosort: true, render: (x) => Object.entries(x.files || {}).map(([k, v]) => `${k}: ${String(v).split(/[\\/]/).pop()}`).join(" / ") },
      { key: "reasons", label: tr("理由"), nosort: true, render: (x) => (x.reasons || []).join(" / ") || "—" },
    ], cmpRows, { empty: tr("比較の結果はありません") }))));
}

/* ------------------------------------------------------------------ views: data */

async function viewData(root) {
  const c = await loadCatalog();
  const inc = c.summary.incomplete_sessions || [];
  const total = c.sessions.reduce((a, x) => a + x.frames, 0);
  const avg = (k) => c.sessions.reduce((a, x) => a + (x.distribution[k] || 0) * x.frames, 0) / (total || 1);
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("走行データのセッションです。マニフェストで、学習後にデータが変わっていないかを確かめられます。")),
    h("div", { class: "grid cols-4" },
      stat(tr("セッション"), c.sessions.length, tr("件"), inc.length ? tr`ほかにラベルのないもの ${inc.length} 件` : ""),
      stat(tr("フレーム"), fmtInt(total), "", tr`${fmt(c.summary.hours * 60, 1)} 分`),
      stat(tr("マニフェストあり"), c.sessions.filter((x) => x.manifest_hash).length, `/ ${c.sessions.length}`, tr("「マニフェスト作成・検証」で作る")),
      h("div", { class: "card stat" }, h("span", { class: "label" }, tr("全体の舵角の分布")), h("div", { style: { margin: "10px 0 4px" } }, distBar({ left_ratio: avg("left_ratio"), straight_ratio: avg("straight_ratio"), right_ratio: avg("right_ratio") })), distLegend())),
    inc.length ? h("div", { class: "alert warn" }, healthBadge("warn"), h("span", {}, tr`ラベルのないセッションは学習に使われません: ${inc.map((x) => tr`${x.session_id}（画像 ${x.images}）`).join(tr("、"))}`)) : null,
    card(tr("セッション"), tr("行を押すと画像と詳細"), table([
      { key: "session_id", label: tr("セッション"), render: (x) => h("b", { class: "mono" }, x.session_id) },
      { key: "collector", label: tr("収集"), render: (x) => x.collector || "—" },
      { key: "body_version", label: tr("車体"), title: tr("このデータを集めた車体の版"), render: (x) => bodyBadge(x.body_version, x.body_source, x.body_changed) },
      { key: "frames", label: tr("フレーム"), num: true, render: (x) => fmtInt(x.frames) },
      { key: "duration_sec", label: tr("時間"), num: true, render: (x) => tr`${fmt(x.duration_sec, 0)} 秒` },
      { key: "dist", label: tr("舵角の分布"), nosort: true, render: (x) => distBar(x.distribution) },
      { key: "manifest_hash", label: tr("マニフェスト"), render: (x) => (x.manifest_hash ? h("span", { class: "hash" }, short(x.manifest_hash)) : healthBadge("warn", tr("なし"))) },
      { key: "annotation_hash", label: tr("ラベル"), render: (x) => (x.annotation_hash ? h("span", { class: "badge tag" }, tr("あり")) : "—") },
      { key: "used_by", label: tr("使ったモデル"), render: (x) => (x.used_by.length ? x.used_by.map((v) => h("span", { class: "badge outline", style: { marginRight: "4px" } }, v)) : h("span", { class: "muted" }, tr("未使用"))), sort: (x) => x.used_by.length },
    ], c.sessions, { onRow: (x) => (location.hash = `#/data/${x.session_id}`), sortKey: "session_id", desc: true }),
    h("div", { style: { marginTop: "10px" } }, distLegend()))));
}

async function viewSession(root, [sid]) {
  const c = await loadCatalog();
  const x = c.sessions.find((y) => y.session_id === sid);
  if (!x) { root.append(h("div", { class: "empty" }, tr`セッション ${sid} が見つかりません`)); return; }
  setTitle(tr`セッション ${sid}`);
  const n = Math.min(24, x.frames);
  const idx = [...new Set(Array.from({ length: n }, (_, i) => Math.round((i * (x.frames - 1)) / Math.max(1, n - 1))))];
  root.append(h("div", { class: "stack" },
    h("div", { class: "grid cols-2" },
      card(tr("概要"), "", h("dl", { class: "kv" },
        h("dt", {}, tr("フォルダ")), h("dd", { class: "mono" }, x.path),
        h("dt", {}, tr("収集の方法")), h("dd", {}, x.collector || "—"),
        h("dt", {}, tr("車体の版")), h("dd", {}, bodyBadge(x.body_version, x.body_source, x.body_changed), x.body_source ? h("span", { class: "muted small", style: { marginLeft: "6px" } }, BODY_SOURCE[x.body_source]) : null),
        h("dt", {}, tr("フレーム")), h("dd", {}, tr`${fmtInt(x.frames)}（${fmt(x.duration_sec, 1)} 秒・${fmt(x.fps, 1)} fps）`),
        h("dt", {}, tr("舵角の分布")), h("dd", {}, distBar(x.distribution), h("div", { class: "small muted", style: { marginTop: "4px" } }, tr`左 ${pct(x.distribution.left_ratio)}・直進 ${pct(x.distribution.straight_ratio)}・右 ${pct(x.distribution.right_ratio)}`)),
        h("dt", {}, tr("マニフェスト")), h("dd", {}, x.manifest_hash ? h("span", { class: "hash" }, x.manifest_hash) : healthBadge("warn", tr("なし")), x.manifest_created_at ? h("div", { class: "small muted" }, tr`${fmtDate(x.manifest_created_at, true)} 作成`) : null),
        h("dt", {}, tr("手作業のラベル")), h("dd", {}, x.annotation_hash ? h("span", { class: "hash" }, x.annotation_hash) : tr("なし")))),
      card(tr("このデータで学習したモデル"), "", x.used_by.length
        ? h("div", { class: "stack", style: { gap: "8px" } }, x.used_by.map((v) => { const m = c.models.find((mm) => mm.version === v); return h("a", { href: `#/models/${v}`, class: "row", style: { color: "var(--ink)" } }, h("b", { class: "mono" }, v), stageBadge(m.stage), h("span", { class: "muted small" }, m.val_sessions.includes(sid) ? tr("検証に使用") : tr("学習に使用"))); }))
        : h("div", { class: "empty" }, tr("まだどのモデルの学習にも使っていません")))),
    card(tr("画像"), tr`${idx.length} 枚 / ${fmtInt(x.frames)}`, h("div", { class: "frames" }, idx.map((i) => h("figure", {},
      h("img", { src: frameUrl(sid, i), loading: "lazy", alt: `frame ${i}`, onerror: (e) => e.target.closest("figure").remove() }),
      h("figcaption", {}, `#${i}`)))))));
}

/* ------------------------------------------------------------------ views: lineage */

const KIND_LABEL = { session: tr("走行データ"), annotation: tr("手作業のラベル"), model: tr("モデル"), cv: tr("交差検証"), field: tr("Pi での走行") };
const COLUMN_TITLES = [tr("走行データ"), tr("手作業のラベル"), tr("モデル"), tr("評価・走行")];
// 節の種類ごとの色（開発の流れのフェーズと同じ色）
const KIND_PHASE = { session: "collect", annotation: "curate", model: "train", cv: "evaluate", field: "operate" };
const kindColor = (kind) => phaseById(KIND_PHASE[kind])?.color || "var(--axis)";
async function viewLineage(root, _p, query) {
  const c = await loadCatalog();
  const { nodes, edges } = c.graph;
  if (!nodes.length) { root.append(h("div", { class: "empty" }, tr("まだたどれる記録がありません"))); return; }
  const cols = [0, 1, 2, 3].filter((i) => nodes.some((n) => n.column === i));
  const NW = 200, NH = 42, GAP = 10, CG = 110, TOP = 40;
  const pos = {};
  const counts = Object.fromEntries(cols.map((col) => [col, nodes.filter((n) => n.column === col).length]));
  const most = Math.max(...Object.values(counts));
  cols.forEach((col, ci) => {
    const list = nodes.filter((n) => n.column === col);
    const offset = ((most - list.length) * (NH + GAP)) / 2;
    list.forEach((n, i) => {
      // ラベルは元のセッションの横に置く（線が他の節の上を通らないように）
      const src = col === 1 ? pos[`session:${n.id.split(/:(.+)/)[1]}`] : null;
      pos[n.id] = { x: 20 + ci * (NW + CG), y: src ? src.y : TOP + offset + i * (NH + GAP) };
    });
  });
  const W = 20 + cols.length * (NW + CG) - CG + 20;
  const H = TOP + most * (NH + GAP) + 10;
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": tr("データとモデルのトレーサビリティの図") });
  const COLUMN_KIND = ["session", "annotation", "model", "cv"];
  cols.forEach((col, ci) => svg.append(
    s("circle", { cx: 24 + ci * (NW + CG), cy: 18, r: 4, fill: kindColor(COLUMN_KIND[col]) }),
    s("text", { class: "lin-col-title", x: 34 + ci * (NW + CG), y: 22 }, COLUMN_TITLES[col])));
  // つながりだけに線を引き、元から先へ光の粒を流す（色は元の種類の色から先の種類の色へ）
  const kindOf = Object.fromEntries(nodes.map((n) => [n.id, n.kind]));
  const defs = s("defs");
  svg.append(defs);
  const edgeEls = edges.map((e, i) => {
    const a = pos[e.from], b = pos[e.to];
    if (!a || !b) return null;
    const x1 = a.x + NW, y1 = a.y + NH / 2, x2 = b.x, y2 = b.y + NH / 2;
    // 列を飛ばすつながり（走行データ → モデル）は、間の列を自分の行のまま横切り、最後の隙間で曲がる。
    // 間の列の節（ほかのセッションのラベル）の後ろを通って、つながっているように見えないようにする
    const xa = b.x - CG > x1 + 1 ? b.x - CG : x1;
    // 間の列の、同じ行に節がある時（そのセッションのラベル）は、節のすぐ下の隙間を通る
    const blocked = xa > x1 && Object.entries(pos).some(([id, q]) => q.x > a.x && q.x < b.x && Math.abs(q.y - a.y) < NH && id !== e.from && id !== e.to);
    const yr = blocked ? a.y + NH + GAP / 2 : y1;
    const mx = (xa + x2) / 2;
    const d = blocked
      ? `M${x1},${y1} C${x1 + 24},${y1} ${x1 + 24},${yr} ${x1 + 48},${yr} H${xa} C${mx},${yr} ${mx},${y2} ${x2},${y2}`
      : `M${x1},${y1} H${xa} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
    const gid = `lin-grad-${i}`;
    defs.append(s("linearGradient", { id: gid, gradientUnits: "userSpaceOnUse", x1, x2, y1: 0, y2: 0 },
      s("stop", { offset: 0, "stop-color": kindColor(kindOf[e.from]) }),
      s("stop", { offset: 1, "stop-color": kindColor(kindOf[e.to]) })));
    const el = s("g", { class: `lin-link ${e.kind}` },
      s("path", { class: `lin-edge ${e.kind}`, d }),
      s("path", { class: "lin-flow", d, stroke: `url(#${gid})` }));
    el.dataset.from = e.from; el.dataset.to = e.to;
    svg.append(el);
    return el;
  }).filter(Boolean);
  const linked = new Set(edgeEls.flatMap((el) => [el.dataset.from, el.dataset.to]));
  const STAGE_COLOR = { approved: "var(--good)", rejected: "var(--bad)", candidate: "var(--muted)", archived: "var(--axis)" };
  const nodeEls = {};
  nodes.forEach((n) => {
    const p = pos[n.id];
    const lone = !linked.has(n.id);
    const sub = lone && n.kind === "session" ? tr`${fmtInt(n.frames)} フレーム・まだ使われていない`
      : n.kind === "session" ? (n.missing ? tr("この PC にない") : tr`${fmtInt(n.frames)} フレーム${n.body ? tr`・車体 ${n.body}` : ""}`)
      : n.kind === "model" ? tr`${STAGES[n.stage]}・${HEALTH_TEXT[n.health]}`
      : n.kind === "field" ? tr`${n.runs} 回・${n.autonomous_min} 分・人の介入 ${n.human}` : KIND_LABEL[n.kind];
    const g = s("g", { class: `lin-node ${n.kind} ${n.missing ? "missing" : ""} ${lone ? "lone" : ""}`, transform: `translate(${p.x},${p.y})`, tabindex: 0, style: `--kind:${kindColor(n.kind)}` },
      s("rect", { width: NW, height: NH, rx: 7 }),
      n.kind !== "model" ? s("rect", { class: "kind-bar", width: 3, height: NH - 14, x: 4, y: 7, rx: 1.5 }) : null,
      n.kind === "model" ? s("rect", { class: "stripe", width: 4, height: NH - 12, x: 6, y: 6, rx: 2, style: `fill:${STAGE_COLOR[n.stage]};stroke:none` }) : null,
      s("text", { class: "t", x: n.kind === "model" ? 16 : 10, y: 17 }, n.kind === "annotation" ? n.label.replace(tr("ラベル "), "") : n.kind === "field" ? tr("Pi での走行") : n.label),
      s("text", { class: "k", x: n.kind === "model" ? 16 : 10, y: 32 }, sub));
    g.addEventListener("click", () => focus(n.id));
    g.addEventListener("keydown", (e) => { if (e.key === "Enter") focus(n.id); });
    nodeEls[n.id] = g;
    svg.append(g);
  });
  const panel = h("div");
  const wrap = h("div", { class: "lineage-wrap" }, svg);
  function connected(id) {
    const up = new Set([id]), down = new Set([id]);
    let changed = true;
    while (changed) { changed = false; for (const e of edges) { if (down.has(e.from) && !down.has(e.to)) { down.add(e.to); changed = true; } if (up.has(e.to) && !up.has(e.from)) { up.add(e.from); changed = true; } } }
    return new Set([...up, ...down]);
  }
  function focus(id) {
    const set = connected(id);
    svg.classList.add("dim");
    Object.entries(nodeEls).forEach(([k, el]) => el.classList.toggle("hi", set.has(k)));
    edgeEls.forEach((el) => el.classList.toggle("hi", set.has(el.dataset.from) && set.has(el.dataset.to)));
    const n = nodes.find((x) => x.id === id);
    const [kind, key] = id.split(/:(.+)/);
    const link = kind === "model" ? `#/models/${key}` : kind === "session" || kind === "annotation" ? `#/data/${key}` : kind === "cv" ? "#/compare" : "#/runs";
    const up = [...set].filter((k) => k !== id && nodes.find((x) => x.id === k)?.column < n.column);
    const down = [...set].filter((k) => k !== id && nodes.find((x) => x.id === k)?.column > n.column);
    panel.replaceChildren(card(`${KIND_LABEL[n.kind]}: ${n.label}`, "", h("dl", { class: "kv" },
      h("dt", {}, tr("元になったもの")), h("dd", {}, up.length ? up.map((k) => h("span", { class: "badge outline", style: { margin: "0 4px 4px 0" } }, k.replace(":", " "))) : "—"),
      h("dt", {}, tr("ここから作られたもの")), h("dd", {}, down.length ? down.map((k) => h("span", { class: "badge outline", style: { margin: "0 4px 4px 0" } }, k.replace(":", " "))) : "—")),
      h("div", { class: "row", style: { marginTop: "10px" } }, h("a", { href: link }, tr("詳細を開く →")), h("button", { type: "button", class: "ghost small", onclick: clear }, tr("選択を外す")))));
  }
  function clear() {
    svg.classList.remove("dim");
    Object.values(nodeEls).forEach((el) => el.classList.remove("hi"));
    edgeEls.forEach((el) => el.classList.remove("hi"));
    panel.replaceChildren(h("div", { class: "muted small" }, tr("節を押すと、つながる流れだけを強調します。")));
  }
  clear();
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("どのデータからどのモデルが作られ、どう評価され、どこで走ったかをたどれます。")),
    h("div", { class: "legend" },
      h("span", {}, s("svg", { width: 34, height: 8 }, s("line", { class: "legend-flow", x1: 2, x2: 32, y1: 4, y2: 4 })), tr("流れの向き（元 → 作られたもの）")),
      // つながりの種類は、図と同じ流れる印の形（丸い粒・長い棒・棒と粒）で見せる。下地の線はどれも同じ実線
      ...[["train", tr("学習に使用")], ["val", tr("検証に使用")], ["same_data", tr("同じデータで評価")]].map(([kind, text]) =>
        h("span", {}, s("svg", { width: 60, height: 8, class: `lin-link ${kind}` },
          s("line", { class: "lin-edge", x1: 0, x2: 60, y1: 4, y2: 4 }),
          s("line", { class: "lin-flow legend-kind", x1: 4, x2: 60, y1: 4, y2: 4 })), text)),
      h("span", {}, h("i", { class: "box", style: { background: "var(--good)" } }), tr("有効")),
      h("span", {}, h("i", { class: "box", style: { background: "var(--muted)" } }), tr("候補")),
      h("span", {}, h("i", { class: "box", style: { background: "var(--bad)" } }), tr("却下"))),
    panel, wrap));
  const f = query.get("focus");
  if (f && nodeEls[f]) { focus(f); nodeEls[f].scrollIntoView?.({ block: "center", inline: "center" }); }
}

/* ------------------------------------------------------------------ views: runs */

function runsTable(runs) {
  return table([
    { key: "run_id", label: tr.as("走行", "1回"), render: (r) => h("span", { class: "mono" }, r.run_id) },
    { key: "model_version", label: tr("モデル"), render: (r) => (r.model_version ? h("a", { class: "mono", href: `#/models/${r.model_version}` }, r.model_version) : "—") },
    { key: "started_at", label: tr("開始"), render: (r) => fmtDate(r.started_at) },
    { key: "body_version", label: tr("車体"), render: (r) => bodyBadge(r.body_version, "date") },
    { key: "autonomous_s", label: tr("自律"), num: true, render: (r) => tr`${fmt(r.autonomous_s / 60, 1)} 分` },
    { key: "human", label: tr("人の介入"), num: true },
    { key: "safety", label: tr("安全の介入"), num: true },
    { key: "rate", label: tr("人/10分"), num: true, render: (r) => (r.autonomous_s > 0 ? fmt((r.human * 600) / r.autonomous_s, 1) : "—"), sort: (r) => (r.autonomous_s > 0 ? r.human / r.autonomous_s : null) },
    { key: "end_reason", label: tr("終わった理由"), render: (r) => r.end_reason || (r.ended ? "—" : tr("途中")) },
  ], runs, { onRow: (r) => (location.hash = `#/runs/${encodeURIComponent(r.run_id)}`), empty: tr("走行の記録はありません。「走行記録の取り込み」で Pi から取り込みます") });
}

/* 地図（絵と凡例は src/e2e/mapping/picture.py が作る） */
const MAP_DRIFT_DPS = 14; // 2026-11 の床の走行で、舵 0 のまま毎秒約 14° 左へ曲がっていた
function mapLevels(levels) {
  return h("div", { class: "map-shares" },
    h("div", { class: "map-bar", "aria-hidden": "true" }, levels.map((l) => h("i", { style: { width: `${l.share * 100}%`, background: l.color } }))),
    h("div", { class: "small" }, levels.map((l) => h("span", {}, `${l.text} `, h("b", {}, `${fmt(l.share * 100, 0)}%`)))));
}
function mapPanels(m, name) {
  return [
    ...m.panels.map((p) => card(p.title, p.mode === "quality" ? tr`計測 ${fmt(m.seen_m2, 1)} m²` : "",
      h("img", { class: "map-img", src: p.image, alt: tr`${name} の${p.title}` }),
      p.mode === "quality" ? mapLevels(m.levels) : null,
      h("div", { class: "legend" }, p.legend.map((i) => h("span", {}, h("img", { src: i.image, alt: "" }), i.text))))),
    m.note ? h("p", { class: "muted small" }, m.note) : null];
}
function segButtons(options, current, onPick) {
  const wrap = h("div", { class: "seg", role: "group" });
  const draw = (value) => wrap.replaceChildren(...options.map(([v, label]) => h("button", {
    type: "button", class: v === value ? "on" : "", "aria-pressed": String(v === value), onclick: () => { draw(v); onPick(v); },
  }, label)));
  draw(current);
  return wrap;
}

async function viewRun(root, [runId], query) {
  setTitle(tr`走行 ${runId}`);
  const c = state.catalog || (await loadCatalog());
  const run = c.runs.find((r) => r.run_id === runId);
  let drift = Number(query.get("drift") || 0);
  let corrections = query.get("corrections") !== "0";
  const body = h("div", { class: "grid map-grid" });
  const load = async () => {
    const q = new URLSearchParams({ drift: String(drift), corrections: corrections ? "1" : "0" });
    history.replaceState(null, "", `#/runs/${encodeURIComponent(runId)}?${q}`);
    body.replaceChildren(h("div", { class: "loading" }, h("span", { class: "spinner" }), tr("地図を描いています…")));
    try {
      const m = await api(`/runs/${encodeURIComponent(runId)}/map?${q}`);
      const s = m.summary;
      body.replaceChildren(
        ...mapPanels(m, tr`走行 ${runId}`).filter(Boolean),
        ...[
          card(tr("要点"), "", h("dl", { class: "kv" },
            h("dt", {}, tr("推定距離")), h("dd", {}, `${fmt(s.path_m, 2)} m`),
            h("dt", {}, tr("走行時間")), h("dd", {}, tr`自律走行 ${fmt(s.auto_s, 1)} 秒、手動操縦 ${fmt(s.human_s, 1)} 秒`),
            h("dt", {}, tr("旋回量の合計")), h("dd", {}, tr`${s.heading_change_deg >= 0 ? "+" : ""}${fmt(s.heading_change_deg, 0)}°（左回りが正）`),
            h("dt", {}, tr("操舵時間")), h("dd", {}, tr`右 ${fmt(s.right_turn_s, 1)} 秒、左 ${fmt(s.left_turn_s, 1)} 秒`),
            h("dt", {}, tr("記録")), h("dd", {}, tr`${fmtInt(s.steps)} 件`),
            s.skipped_takeovers.length ? [h("dt", {}, tr("飛ばした引き継ぎ")), h("dd", {}, tr`${s.skipped_takeovers.join(", ")}（開始時刻が不明）`)] : null,
            h("dt", {}, tr("校正")), h("dd", {}, tr`速度 1 あたり ${fmt(m.calibration.cm_s_per_unit, 3)} cm/s、ホイールベース ${fmt(m.calibration.wheelbase_cm, 1)} cm`))),
          run ? card(tr.as("走行", "1回"), "", h("dl", { class: "kv" },
            h("dt", {}, tr("モデル")), h("dd", {}, run.model_version ? h("a", { class: "mono", href: `#/models/${run.model_version}` }, run.model_version) : "—"),
            h("dt", {}, tr("開始")), h("dd", {}, fmtDate(run.started_at)),
            h("dt", {}, tr("介入")), h("dd", {}, tr`人 ${run.human} 回、安全機能 ${run.safety} 回`),
            h("dt", {}, tr("終わった理由")), h("dd", {}, run.end_reason || "—"))) : null].filter(Boolean));
    } catch (err) {
      body.replaceChildren(h("div", { class: "alert error" }, healthBadge("error"), h("span", {}, tr`地図を描けません: ${err.message}`)));
    }
  };
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("自己位置は指令値からの推定。地図全体の歪みは信頼度に含みません。")),
    h("div", { class: "row" },
      h("a", { class: "small", href: "#/runs" }, tr("← 走行記録")),
      h("span", { class: "muted small" }, tr("舵ずれ補正")),
      segButtons([[0, tr("なし")], [MAP_DRIFT_DPS, tr`左 ${MAP_DRIFT_DPS} 度/秒`]], drift === MAP_DRIFT_DPS ? MAP_DRIFT_DPS : drift ? drift : 0, (v) => { drift = v; load(); }),
      h("span", { class: "muted small" }, tr("手動操縦")),
      segButtons([[true, tr("含む")], [false, tr("除く")]], corrections, (v) => { corrections = v; load(); })),
    body));
  await load();
}

function savedMapsCard(maps) {
  if (!maps.length) return null;
  const open = async (row) => {
    try {
      const m = await api(`/maps/${encodeURIComponent(row.name)}`);
      modal({
        title: tr`地図 ${m.name}`,
        wide: m.panels.length > 1,
        body: [h("div", { class: "muted small" }, tr`${fmt(m.size_m, 1)} m 四方、探索済み ${fmt(m.explored * 100, 1)}%`), h("div", { class: `grid map-grid${m.panels.length > 1 ? "" : " one"}` }, mapPanels(m, tr`地図 ${m.name}`))],
        actions: (close) => [h("button", { type: "button", onclick: close }, tr("閉じる"))],
      });
    } catch (err) { toast(err.message, "error"); }
  };
  return card(tr("保存した地図"), "data/maps/*.npz", table([
    { key: "name", label: tr("名前"), render: (r) => h("span", { class: "mono" }, r.name) },
    { key: "modified", label: tr("更新") },
    { key: "bytes", label: tr("大きさ"), num: true, render: (r) => `${fmt(r.bytes / 1024, 0)} KB` },
  ], maps, { onRow: open, sortKey: "modified", desc: true }));
}

async function viewRuns(root) {
  const [c, maps] = await Promise.all([loadCatalog(), api("/maps").catch(() => [])]);
  const per = c.models.filter((m) => m.field.runs);
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("Pi の自律走行の記録です。モデルごとに介入の回数を比べられます。")),
    card(tr("モデル別"), tr("人の介入が少ないほどよい"), per.length
      ? hbars(per.map((m) => ({ name: m.version, value: m.field.human_per_10min || 0, text: tr`${fmt(m.field.human_per_10min, 1)} 回/10分`, extra: [[null, tr("走行"), tr`${m.field.runs} 回`], [null, tr("自律"), tr`${fmt(m.field.autonomous_min, 1)} 分`]] })), { title: tr("人の介入（10分あたり）") })
      : h("div", { class: "empty" }, tr("走行の記録はありません"))),
    card(tr("走行"), tr`${c.runs.length} 件・行を押すと地図`, runsTable([...c.runs].reverse())),
    savedMapsCard(maps)));
}

/* ------------------------------------------------------------------ views: tools */

async function viewTools(root, _p, query) {
  const workflows = await loadWorkflows();
  if (!state.catalog) await loadCatalog();
  const phases = state.phases.length ? state.phases : [{ id: null, number: null, title: tr("ツール"), summary: "", color: "var(--muted)", page: "tools", icon: "" }];
  const inPhase = (p) => workflows.filter((w) => !w.why_not && (p.id ? w.phase === p.id : true));
  const unusable = workflows.filter((w) => w.why_not);
  const used = phases.filter((p) => inPhase(p).length);
  const none = h("div", { class: "empty", hidden: true }, tr("見つかりません。別の言葉で探すか、欄を空にすると全部出ます"));
  const search = h("input", { type: "search", class: "tool-search", placeholder: tr("ツールを探す（例: 学習、電池、地図）"), "aria-label": tr("ツールを探す") });
  // 名前、説明、モジュール名に、空白で区切った語が全部あるツールだけを残す（ランチャーと同じ探し方）
  search.addEventListener("input", () => {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    root.querySelectorAll(".tool-group").forEach((group) => {
      const cards = [...group.querySelectorAll(".tool")];
      cards.forEach((c) => c.toggleAttribute("hidden", !words.every((w) => c.getAttribute("data-words")?.includes(w))));
      group.toggleAttribute("hidden", cards.every((c) => c.hasAttribute("hidden")));
    });
    none.toggleAttribute("hidden", !!root.querySelector(".tool-group:not([hidden])"));
  });
  root.append(
    h("p", { class: "lead" }, tr("ツールを作業の順に並べています。出力は「ジョブ」に残ります。"),
      unusable.length ? tr` ${machineName()} で使えない ${unusable.length} 個は、下にまとめました。` : ""),
    search,
    // フェーズへ飛ぶ目次。並びの順が作業の順
    h("nav", { class: "phase-jump", "aria-label": tr("フェーズへ移動") }, used.map((p) => h("a", {
      href: `#/tools?phase=${p.id}`, style: { "--ph": p.color },
      onclick: (e) => { e.preventDefault(); document.getElementById(`phase-${p.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" }); },
    }, phaseIcon(p), p.title, h("small", {}, inPhase(p).length)))),
    none);
  for (const p of used) {
    root.append(h("section", { class: "tool-group", id: `phase-${p.id}`, style: { "--ph": p.color } },
      h("header", {}, phaseIcon(p, "solid"), h("h2", {}, p.title), h("span", { class: "sub" }, p.summary),
        p.number !== null ? h("a", { class: "small open-page", href: `#/${p.page}` }, tr`${ROUTES[p.page]?.[0] || ""}の画面へ →`) : null),
      h("div", { class: "tools" }, inPhase(p).map((w) => h("div", { class: "card tool", "data-words": `${w.title} ${w.description} ${w.module}`.toLowerCase() },
        h("div", { class: "title" }, w.title,
          w.moves_car ? h("span", { class: "badge moves" }, tr("車体が動く")) : null,
          w.confirm ? h("span", { class: "badge confirm-badge", title: w.confirm }, tr("変更の確認")) : null,
          w.kind === "window" ? h("span", { class: "badge outline" }, tr("画面")) : null),
        h("div", { class: "desc" }, w.description),
        h("div", { class: "module" }, w.module),
        h("div", { class: "actions" }, h("a", { href: manualHref(w.id), class: "small", style: { marginRight: "auto", alignSelf: "center" } }, tr("使い方")), h("button", { type: "button", class: w.moves_car ? "danger small" : "small", onclick: () => launch(w.id) }, w.moves_car ? tr("確認して起動…") : tr("起動…"))))))));
  }
  if (unusable.length) {
    root.append(h("details", { class: "card" }, h("summary", {}, tr`${machineName()} では使えないツール（${unusable.length}）`),
      table([{ key: "title", label: tr("ツール") }, { key: "why_not", label: tr("理由") }], unusable)));
  }
  if (query?.get("find")) {
    search.value = query.get("find");
    search.dispatchEvent(new Event("input"));
  }
  const target = query?.get("phase");
  if (target) requestAnimationFrame(() => document.getElementById(`phase-${target}`)?.scrollIntoView({ block: "start" }));
}

/* ------------------------------------------------------------------ views: body (0 準備) */

async function viewBody(root) {
  const c = await loadCatalog();
  const bodies = [...(c.bodies || [])].reverse();
  const cur = bodies.find((b) => b.current);
  const err = c.summary.body_error;
  const warnings = c.models.flatMap((m) => m.checks.filter((ch) => ch.key === "body" && ch.level !== "ok").map((ch) => ({ m, ch })));
  const calib = (b) => Object.entries(b.calibration || {});
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("車体の版は、データを集めた時の装備と校正の記録です。装備や校正を変えたら新しい版を登録します。")),
    err ? h("div", { class: "alert error" }, healthBadge("error"), h("span", {}, tr`configs/body.toml を読めません: ${err}`)) : null,
    h("div", { class: "grid cols-2" },
      card(tr("今の車体"), cur ? tr`${fmtDate(cur.since, true)} から使用` : "", cur
        ? h("div", { class: "stack", style: { gap: "12px" } },
          h("div", { class: "row" }, h("span", { class: "body-id" }, cur.id), h("b", {}, cur.title)),
          h("dl", { class: "kv" },
            h("dt", {}, tr("装備")), h("dd", {}, cur.equipment.length ? h("div", { class: "row", style: { gap: "4px" } }, cur.equipment.map((x) => h("span", { class: "badge outline" }, x))) : "—"),
            h("dt", {}, tr("校正")), h("dd", {}, calib(cur).length ? h("div", { class: "row", style: { gap: "4px" } }, calib(cur).map(([k, v]) => h("span", { class: "hash" }, `${k} = ${v}`))) : "—"),
            cur.notes ? [h("dt", {}, tr("メモ")), h("dd", {}, cur.notes)] : null,
            h("dt", {}, tr("この版のデータ")), h("dd", {}, tr`${cur.sessions.length} セッション・${fmtInt(cur.frames)} フレーム・走行 ${cur.runs} 回`)))
        : h("div", { class: "empty" }, tr("車体の版がまだありません。「車体の版を登録」で登録します"))),
      card(tr("車体の違いの確認"), null, warnings.length
        ? h("div", { class: "stack", style: { gap: "8px" } }, warnings.map(({ m, ch }) => h("a", { class: "alert warn", href: `#/models/${m.version}`, style: { color: "var(--ink)", textDecoration: "none" } }, healthBadge("warn"), h("span", {}, h("b", { class: "mono" }, m.version), ` ${ch.message}`))))
        : h("div", { class: "empty" }, bodies.length ? tr("車体の違いによる問題はありません") : tr("車体の版を登録すると確認できます")))),
    card(tr("車体の版の履歴"), tr`${bodies.length} 版・新しい順`, table([
      { key: "id", label: tr("版"), render: (b) => h("span", { class: "row", style: { gap: "6px" } }, h("b", { class: "mono" }, b.id), b.current ? h("span", { class: "badge tag" }, tr("使用中")) : null) },
      { key: "since", label: tr("使い始め"), render: (b) => fmtDate(b.since, true) },
      { key: "title", label: tr("内容"), render: (b) => h("div", {}, h("div", {}, b.title), b.notes ? h("div", { class: "muted small" }, b.notes) : null), nosort: true },
      { key: "calibration", label: tr("校正"), nosort: true, render: (b) => h("span", { class: "mono small" }, calib(b).map(([k, v]) => `${k}=${v}`).join("  ") || "—") },
      { key: "frames", label: tr("データ"), num: true, render: (b) => tr`${b.sessions.length} セッション / ${fmtInt(b.frames)}`, sort: (b) => b.frames },
      { key: "models", label: tr("学習したモデル"), nosort: true, render: (b) => (b.models.length ? b.models.map((v) => h("a", { class: "badge outline", href: `#/models/${v}`, style: { marginRight: "4px" } }, v)) : h("span", { class: "muted" }, "—")) },
      { key: "runs", label: tr("走行"), num: true },
    ], bodies, { empty: tr("車体の版がまだありません") }))));
}

/* ------------------------------------------------------------------ views: machine (共通 機体と校正) */

const OUTCOME = {
  done: [tr("合格"), "badge stage-approved"],
  improved: [tr("良くなったが不合格"), "badge stage-candidate"],
  kept: [tr("変えずに終了・不合格"), "badge stage-candidate"],
  stopped: [tr("途中で停止"), "badge stage-rejected"],
};
const EVIDENCE = { confirmed: tr("確かめた"), suspected: tr("疑わしい"), ruled_out: tr("違った") };
const machineName = () => state.machines.find((m) => m.id === state.machine)?.name || tr("この機体");

async function loadMachines() {
  const listed = await api("/machines");
  state.machines = /** @type {MachineRow[]} */ (listed.machines);
  let saved = null;
  try { saved = localStorage.getItem("picarx-machine"); } catch { /* 覚えられなくても使える */ }
  const usable = (id) => state.machines.some((m) => m.id === id && !m.error);
  state.machine = usable(saved) ? saved : usable(listed.connected) ? listed.connected : null;
  const select = /** @type {HTMLSelectElement} */ (document.getElementById("machine"));
  const option = (m) => h("option", { value: m.id, selected: m.id === state.machine, disabled: !!m.error, title: m.error }, m.name + (m.error ? tr("（構成表を読めない）") : ""));
  select.replaceChildren(
    h("optgroup", { label: tr("実機") }, state.machines.filter((m) => !m.simulated).map(option)),
    h("optgroup", { label: tr("模擬の機体（車は動かない）") }, state.machines.filter((m) => m.simulated).map(option)));
  const note = () => {
    const m = state.machines.find((x) => x.id === state.machine);
    document.getElementById("machine-note").textContent = !m ? "" : m.simulated ? tr("模擬。車は動きません") : m.connected ? tr("「設定」の接続先") : tr("つないでいません");
  };
  select.onchange = () => {
    state.machine = select.value;
    state.workflows = null;
    try { localStorage.setItem("picarx-machine", state.machine); } catch { /* なし */ }
    note();
    render();
  };
  note();
}

/** 原因の候補。確かめた結果を残すと、並べ直して描き直す */
function causeList(/** @type {CauseCandidate[]} */ rows, symptom, recordable) {
  const box = h("div");
  const draw = (/** @type {CauseCandidate[]} */ list) => box.replaceChildren(...list.map((c, i) => h("div", { class: "cause" },
    h("div", { class: "row" }, h("b", {}, `${i + 1}. ${c.title}`), h("span", { class: c.rank <= 2 ? "badge tag" : c.rank === 5 ? "badge stage-archived" : "badge outline" }, c.basis)),
    h("p", {}, h("b", {}, tr("確かめ方: ")), c.look),
    h("p", {}, h("b", {}, tr("直し方: ")), c.fix),
    c.evidence.map((e) => h("p", { class: "muted small" }, tr`${state.machines.find((m) => m.id === e.machine)?.name || e.machine}・${e.date}・${EVIDENCE[e.result]}${e.note ? `: ${e.note}` : ""}`)),
    recordable ? h("div", { class: "row" },
      h("button", { type: "button", class: "ghost small", onclick: () => save(c, "confirmed") }, tr("これが原因だった…")),
      h("button", { type: "button", class: "ghost small", onclick: () => save(c, "ruled_out") }, tr("確かめたら違った…"))) : null)));
  const save = (c, result) => {
    const note = h("input", { type: "text", maxlength: "300", style: { width: "100%" }, placeholder: tr("例: 左の前輪の座金を1枚抜いた") });
    modal({
      title: result === "confirmed" ? tr("原因だったと残す") : tr("違ったと残す"),
      body: [h("p", {}, c.title), h("label", { class: "field" }, h("span", {}, tr("したことと、どう変わったか（なくてもよい）")), note),
        h("p", { class: "muted small" }, tr("この PC の機体の記録に残り、次から並びの順に使います。"))],
      actions: (close) => [h("button", { type: "button", class: "ghost", onclick: close }, tr("キャンセル")),
        h("button", { type: "button", onclick: async () => {
          try {
            draw(await api(`/machines/${state.machine}/causes`, { method: "POST", body: { symptom, cause: c.id, result, note: note.value } }));
            close();
            toast(tr("残しました"));
          } catch (err) { toast(err.message, "error"); }
        } }, tr("残す"))],
    });
  };
  draw(rows);
  return box;
}

function calibrationCard(d) {
  const cal = d.calibration;
  const start = h("button", { type: "button", class: d.simulated ? "small" : "danger small", onclick: () => launch("calibrate") }, d.simulated ? tr("模擬で校正する…") : tr("確認して校正する…"));
  const head = [
    h("p", {}, d.placement ? tr`置き方: ${d.placement}` : tr("この機体で行える手順がありません")),
    table([
      { key: "title", label: tr("手順"), nosort: true },
      { key: "passes", label: tr("合格の条件"), nosort: true },
      { key: "missing", label: tr("この機体で"), nosort: true, render: (p) => (p.missing ? tr`行えない（足りない物: ${p.missing}）` : tr("行える")) },
    ], d.procedures),
    d.placement ? h("div", { class: "row" }, start) : null,
  ];
  if (!cal) return card(tr("自律校正"), null, h("div", { class: "stack" }, head, h("div", { class: "muted small" }, d.simulated ? tr("模擬の機体の結果は残しません。ジョブの出力で見ます。") : tr("まだ行っていません"))));
  const allowed = cal.outcomes.find((o) => o.numbers?.allowed_deg)?.numbers.allowed_deg;
  const titles = { power: tr("動く出力"), straight: tr("まっすぐ走る補正") };
  return card(tr("自律校正"), tr`最後は ${fmtDate(cal.at, true)}`, h("div", { class: "stack" }, head,
    cal.outcomes.map((o) => h("div", { class: "small" },
      h("span", { class: (OUTCOME[o.status] || OUTCOME.stopped)[1] }, (OUTCOME[o.status] || [o.status])[0]), " ", h("b", {}, titles[o.procedure] || o.procedure), ` — ${o.why}${o.ask ? `。${o.ask}` : ""}`)),
    h("details", {}, h("summary", {}, tr`走行ごとの記録（${cal.runs.length} 回）`), table([
      { key: "n", label: tr("回数"), num: true },
      { key: "label", label: tr("内容"), nosort: true },
      { key: "turn", label: tr("足した補正"), num: true, render: (r) => fmt(r.turn, 3) },
      { key: "bend", label: tr("向きの変化"), num: true, render: (r) => h("span", {}, r.bend === null || r.bend === undefined ? tr("測れない") : `${r.bend > 0 ? tr("右へ") : tr("左へ")} ${fmt(Math.abs(r.bend), 1)}°`, allowed && Math.abs(r.bend) > allowed ? tr("（範囲外）") : "") },
      { key: "travel", label: tr("進んだ長さ"), num: true, render: (r) => (r.travel ? `${fmt(r.travel, 0)}cm` : "—") },
      { key: "ended", label: tr("途中で停止"), nosort: true },
    ], cal.runs.map((r, i) => ({ ...r, n: i + 1 }))))));
}

async function viewMachine(root, _p, query) {
  if (!state.machine) throw new Error(tr("機体の構成表を読めません"));
  const d = await api(`/machines/${encodeURIComponent(state.machine)}`);
  const can = d.capabilities.filter((c) => !c.missing.length), cannot = d.capabilities.filter((c) => c.missing.length);
  const chosen = h("div");
  const pick = async (symptom) => {
    if (!symptom) return chosen.replaceChildren();
    try { chosen.replaceChildren(causeList(await api(`/machines/${encodeURIComponent(d.id)}/causes?symptom=${encodeURIComponent(symptom)}`), symptom, !d.simulated)); } catch (err) { toast(err.message, "error"); }
  };
  const first = query?.get("symptom") || "";
  const title = (id) => d.symptoms.find((x) => x.id === id)?.title || id;
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("左上の「機体」で選んだ機体の、できること、校正の結果、うまく走らない時の原因です。")),
    h("div", { class: "grid cols-2" },
      card(d.name, d.simulated ? tr("模擬の機体") : d.connected ? tr("「設定」の接続先") : tr("つないでいない"), h("dl", { class: "kv" },
        h("dt", {}, tr("足回り")), h("dd", {}, d.drive),
        h("dt", {}, tr("部品")), h("dd", {}, d.parts.length ? h("div", { class: "row", style: { gap: "4px" } }, d.parts.map((x) => h("span", { class: "badge outline" }, x))) : "—"),
        h("dt", {}, tr("できる")), h("dd", {}, can.map((c) => c.title).join(tr("、"))),
        cannot.length ? [h("dt", {}, tr("できない")), h("dd", {}, cannot.map((c) => h("div", {}, tr`${c.title}（足りない物: ${c.missing.join(tr("、"))}）`)))] : null,
        d.needs_person.length ? [h("dt", {}, tr("人が守る")), h("dd", {}, d.needs_person.map((x) => h("div", {}, x)))] : null)),
      calibrationCard(d)),
    d.symptom ? card(tr("前の校正から考えられる原因"), title(d.symptom), causeList(d.causes, d.symptom, !d.simulated)) : null,
    card(tr("症状から調べる"), tr("上から順に確かめます"), h("select", { "aria-label": tr("症状"), onchange: (e) => pick(e.target.value) },
      h("option", { value: "" }, tr("症状を選ぶ…")), d.symptoms.map((x) => h("option", { value: x.id, selected: x.id === first }, x.title))), h("div", { style: { marginTop: "14px" } }, chosen))));
  await pick(first);
}

/* ------------------------------------------------------------------ views: components (共通 構成) */

// 安全の区分（src/gui/components.py の SAFETY_LEVELS）
const SAFETY = {
  core: [tr("安全の要"), "badge tag"],
  related: [tr("安全に関わる"), "badge outline"],
  isolated: [tr("安全から切り離す"), "badge stage-archived"],
};

async function viewComponents(root) {
  const [cv, robot] = await Promise.all([api("/components"), api("/robot/status").catch(() => ({ online: false, error: tr("取得できません") }))]);
  const v = cv.versions;
  const versionOf = (c) => {
    const x = v[c.version] || {};
    if (!x.value) return h("span", { class: "muted" }, "—");
    // 表では短く（走行サーバーは括弧の中のコミットだけ）。全体は上の欄に出す
    const short = c.version === "pi_server" ? (String(x.value).match(/\(([^)]+)\)/)?.[1] || x.value) : x.value;
    const text = c.version === "model" ? h("a", { href: `#/models/${x.value}` }, x.value) : short;
    return h("span", { class: "hash" }, text, x.dirty ? "*" : "");
  };
  const fact2 = (label, x, href) => h("div", { class: "fact" }, h("div", { class: "label" }, label),
    h("div", { class: "value" }, x.value ? (href ? h("a", { href }, x.value) : h("span", { class: "mono" }, x.value + (x.dirty ? "*" : ""))) : h("span", { class: "muted" }, "—")),
    h("div", { class: "foot" }, x.at ? tr`${x.note}・${fmtDate(x.at, true)}` : x.note));
  const cols = [
    { key: "title", label: tr("部品"), render: (c) => h("div", {}, h("b", {}, c.title), h("div", { class: "muted small mono" }, c.source)), sort: (c) => c.title },
    { key: "role", label: tr("役割"), nosort: true },
    { key: "safety", label: tr("安全との関わり"), render: (c) => h("div", {}, h("span", { class: SAFETY[c.safety][1] }, SAFETY[c.safety][0]), h("div", { class: "muted small" }, c.safety_note)), sort: (c) => Object.keys(SAFETY).indexOf(c.safety) },
    { key: "interface", label: tr("窓口"), render: (c) => h("span", { class: "mono small" }, c.interface), nosort: true },
    { key: "version", label: tr("版"), render: versionOf, nosort: true },
  ];
  const part = (place) => cv.components.filter((c) => c.place === place);
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("PiCar-X の部品ごとの役割、安全との関わり、版です。安全機能は Pi だけが持ち、PC や LLM はモーターを直接動かせません。")),
    h("section", { class: "card" }, h("div", { class: "facts" },
      fact2(tr("Pi の走行サーバー"), v.pi_server),
      fact2(tr("Pi で使用中のモデル"), v.model, v.model.value ? `#/models/${v.model.value}` : null),
      fact2(tr("今の車体"), v.body, v.body.value ? "#/body" : null),
      fact2(tr("PC のコード"), v.pc_code))),
    card(tr("Pi の安全機能"), null, robotSafety(robot)),
    card(tr("Pi（体）— Rust の走行サーバー"), tr("安全の要はここだけに置く"), table(cols, part("pi"))),
    card(tr("PC（脳）— Python"), tr("Pi の API を通してだけ車に指示する"), table(cols, part("pc")))));
}

// Pi が走行を拒否している理由（python/src/models.py の SafetyReason）
const REFUSAL = {
  emergency_stop: tr("緊急停止"), obstacle: tr("障害物"), cliff: tr("段差"), distance_unknown: tr("距離が分からない"),
  floor_unknown: tr("床センサーの値が分からない"), cliff_uncalibrated: tr("段差の校正がまだ"),
  reflex_stalled: tr("反射ループが止まっている"), ttl_expired: tr("指令の期限切れ"), camera_turned: tr("カメラが横を向いている"),
};

function robotSafety(r) {
  if (!r.online) return h("div", { class: "stack", style: { gap: "10px" } },
    h("div", { class: "empty" }, tr`Pi につながっていません（${r.error || tr("不明")}）。走行サーバーを起動すると状態が出ます`),
    h("div", { class: "row" },
      h("button", { type: "button", class: "small", onclick: () => launch("pi_server_start") }, tr("走行サーバーを起動…")),
      h("button", { type: "button", class: "small ghost", onclick: () => launch("pi_server_start_floor") }, tr("床用で起動…")),
      h("button", { type: "button", class: "small ghost", onclick: () => launch("pi_server_status") }, tr("状態を確かめる…"))));
  const st = r.status;
  const blocked = (x) => (x ? healthBadge("warn", REFUSAL[x] || x) : healthBadge("ok", tr("なし")));
  return h("dl", { class: "kv" },
    h("dt", {}, tr("緊急停止")), h("dd", {}, st.emergency_stop ? healthBadge("error", tr("緊急停止中")) : healthBadge("ok", tr("なし"))),
    h("dt", {}, tr("段差の検知")), h("dd", {}, st.cliff?.guard_enabled ? healthBadge("ok", tr("有効")) : healthBadge("warn", tr("無効。机の上では走らせない"))),
    h("dt", {}, tr("反射ループ")), h("dd", {}, st.reflex ? tr`${fmt(st.reflex.hz, 1)} Hz・最大の間隔 ${fmt(st.reflex.max_interval_ms, 1)} ms` : "—"),
    h("dt", {}, tr("前進の拒否")), h("dd", {}, blocked(st.blocked?.forward)),
    h("dt", {}, tr("後退の拒否")), h("dd", {}, blocked(st.blocked?.backward)),
    // カメラは画像を使う間だけ動く（rpi_camera/stream.rs の wants_frames）。止まっていても誤りがなければ待機
    h("dt", {}, tr("カメラ")), h("dd", {}, st.camera?.running ? `${fmt(st.camera.fps, 1)} fps`
      : st.camera?.error ? healthBadge("warn", tr`止まっている（${st.camera.error}）`)
        : h("span", { class: "muted" }, tr("待機中"))),
    h("dt", {}, tr("モード")), h("dd", { class: "mono" }, st.mode),
    h("dt", {}, tr("走行サーバー")), h("dd", {}, h("button", { type: "button", class: "small ghost", onclick: () => launch("pi_server_stop") }, tr("停止…"))));
}

/* ------------------------------------------------------------------ views: deploy (5 デプロイ) */

async function viewDeploy(root) {
  const c = await loadCatalog();
  const sm = c.summary;
  const deps = [...(c.deployments || [])].reverse();
  const ACTION = { push: tr("デプロイして使用中に"), install: tr("デプロイのみ"), rollback: tr("戻した") };
  const alerts = c.alerts.filter((a) => a.href === "#/deploy" || /Pi で使用中|in use on the Pi/.test(a.text));
  const models = [...c.models].sort((a, b) => Number(b.usable) - Number(a.usable) || String(b.version).localeCompare(String(a.version)));
  root.append(h("div", { class: "stack" },
    h("p", { class: "lead" }, tr("有効なモデルを Pi へ送り、使用中にします。問題があれば1つ前の版へ戻せます。")),
    h("section", { class: "card" }, h("div", { class: "facts" },
      fact(tr("Pi で使用中"), sm.deployed.version, sm.deployed.at ? tr`${fmtDate(sm.deployed.at)} にデプロイ` : tr("デプロイの記録なし")),
      fact(tr("Pi の最後の走行で使った版"), sm.last_pi_run?.model_version, sm.last_pi_run ? tr`${fmtDate(sm.last_pi_run.started_at)} の走行` : tr("走行の記録なし")),
      fact(tr("最新の有効なモデル"), sm.latest_approved, sm.latest_approved ? tr("採用済みでトレーサビリティに誤りなし") : tr("まだない")),
      h("div", { class: "fact" }, h("div", { class: "label" }, tr("今の車体")), h("div", { class: "value" }, sm.body_current ? h("a", { href: "#/body" }, sm.body_current) : h("span", { class: "muted" }, "—"))))),
    // 記録の外（手作業など）でデプロイしたモデルで走っている時は、記録がないことをはっきり出す
    !deps.length && sm.last_pi_run?.model_version
      ? h("div", { class: "alert warn" }, healthBadge("warn", tr("記録なし")),
        h("span", {}, tr`デプロイの記録がありません。Pi は ${sm.last_pi_run.model_version} で走っています（${fmtDate(sm.last_pi_run.started_at)} の走行記録から）。Control Center の外でデプロイしたと考えられます。次から上の「Pi へデプロイ」を使うと、いつ・どの版を入れたかが記録に残ります。`))
      : null,
    alerts.length ? h("div", { class: "stack", style: { gap: "8px" } }, alerts.map((a) => h("div", { class: `alert ${a.level}` }, healthBadge(a.level), alertText(a)))) : null,
    card(tr("デプロイするモデル"), tr("有効なモデルが上"), table([
      { key: "version", label: tr("版"), render: (m) => h("span", { class: "row", style: { gap: "6px" } }, h("b", { class: "mono" }, m.version), m.deployed ? h("span", { class: "badge outline" }, tr("Pi で使用中")) : null), sort: (m) => m.version },
      { key: "stage", label: tr("採否"), render: (m) => stageBadge(m.stage) },
      { key: "health", label: tr("トレーサビリティ"), render: (m) => healthBadge(m.health), sort: (m) => ({ error: 0, warn: 1, ok: 2 })[m.health] },
      { key: "body", label: tr("学習データの車体"), render: (m) => (m.body_versions?.length ? h("span", { class: "row", style: { gap: "4px" } }, m.body_versions.map((b) => bodyBadge(b)), sm.body_current && !m.body_versions.includes(sm.body_current) ? h("span", { class: "health warn" }, tr("今と違う")) : null) : "—"), nosort: true },
      { key: "mae", label: tr("検証 MAE"), num: true, render: (m) => (m.validation.steering_mae_deg !== undefined ? `±${fmt(m.validation.steering_mae_deg, 2)}°` : "—"), sort: (m) => m.validation.steering_mae_deg },
      { key: "go", label: "", nosort: true, render: (m) => h("button", { type: "button", class: m.usable ? "small" : "small ghost", onclick: (e) => { e.stopPropagation(); launch("deploy_push", `push --model_dir models/${m.version}`); } }, tr("Pi へデプロイ…")) },
    ], models, { onRow: (m) => (location.hash = `#/models/${m.version}`), empty: tr("モデルがありません") })),
    card(tr("デプロイの履歴"), tr("新しい順"), deps.length
      ? h("ul", { class: "timeline" }, deps.map((d) => h("li", {}, h("div", {}, h("b", { class: "mono" }, d.version || "—"), ` ${ACTION[d.action] || d.action} `, healthBadge(d.ok ? "ok" : "error", d.ok ? tr("成功") : tr("失敗"))), h("div", { class: "when" }, fmtDate(d.at, true)))))
      : h("div", { class: "empty" }, tr("デプロイの記録はありません")))));
}

/* ------------------------------------------------------------------ views: jobs */

async function viewJobs(root) {
  const jobs = await api("/jobs");
  state.jobs = jobs;
  root.append(h("p", { class: "lead" }, tr("起動したツールの引数と結果の記録です。")),
    card(tr.as("ジョブ", "ページ"), tr`${jobs.length} 件`, table([
      { key: "status", label: tr("状態"), render: (j) => statusDot(j.status) },
      { key: "title", label: tr("ツール"), render: (j) => h("b", {}, j.title) },
      { key: "command", label: tr("コマンド"), render: (j) => h("code", { class: "small" }, j.command), nosort: true },
      { key: "started_at", label: tr("開始"), render: (j) => fmtDate(j.started_at, true) },
      { key: "dur", label: tr("時間"), render: (j) => duration(j.started_at, j.ended_at), nosort: true },
      { key: "produces", label: tr("成果物"), render: (j) => j.produces || "—" },
    ], jobs, { onRow: (j) => (location.hash = `#/jobs/${j.id}`), sortKey: "started_at", desc: true, empty: tr("まだジョブはありません") })));
  if (jobs.some((j) => j.status === "running")) state.timers.push(setTimeout(render, 3000));
}

async function viewJob(root, [id]) {
  const jobs = await api("/jobs");
  let job = jobs.find((j) => j.id === id);
  if (!job) { root.append(h("div", { class: "empty" }, tr("ジョブが見つかりません"))); return; }
  setTitle(job.title);
  const log = h("div", { class: "log", role: "log" });
  const statusEl = h("span", {}, statusDot(job.status));
  const stopBtn = h("button", { type: "button", class: job.moves_car ? "danger" : "ghost", hidden: job.status !== "running", onclick: async () => {
    stopBtn.disabled = true;
    try { const r = await api(`/jobs/${id}/stop`, { method: "POST", body: {} }); toast(r.stop_note ? tr`止めました（${r.stop_note}）` : tr("止めました")); } catch (err) { toast(err.message, "error"); }
  } }, job.moves_car ? tr("■ 車体を止めて終了") : tr("止める"));
  const producedLink = h("span");
  // 出力がまだない間は、大きな黒い枠ではなく、なぜ空なのかを1行で書く
  const emptyNote = h("div", { class: "log-empty" });
  log.classList.add("is-empty");
  log.append(emptyNote);
  const showEmpty = (status) => {
    if (!log.classList.contains("is-empty")) return;
    emptyNote.textContent = status === "running"
      ? (job.kind === "window" ? tr("操作は開いたウィンドウで行います。") : tr("出力を待っています…"))
      : tr("出力はありませんでした。");
  };
  const hideEmpty = () => { if (log.classList.contains("is-empty")) { log.classList.remove("is-empty"); emptyNote.remove(); } };
  showEmpty(job.status);
  let since = 0, stick = true;
  log.addEventListener("scroll", () => { stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 20; });
  const poll = async () => {
    try {
      const res = await api(`/jobs/${id}/log?since=${since}`);
      since = res.next;
      if (res.lines.length) hideEmpty(); else showEmpty(res.status);
      for (const line of res.lines) log.append(h("div", { class: /error|traceback|failed|失敗/i.test(line) ? "err" : /✓|success|finished|成功/i.test(line) ? "ok" : "" }, line || " "));
      if (stick) log.scrollTop = log.scrollHeight;
      statusEl.replaceChildren(statusDot(res.status), res.exit_code !== null && res.exit_code !== undefined ? h("span", { class: "muted small" }, `  ${res.crash || tr`終了コード ${res.exit_code}`}`) : null);
      stopBtn.hidden = res.status !== "running";
      if (res.status === "running") state.timers.push(setTimeout(poll, document.hidden ? 5000 : 1000));
      else if (job.produces && /^models\//.test(job.produces)) {
        await loadCatalog(true);
        const v = job.produces.split("/").pop();
        if (state.catalog.models.find((m) => m.version === v)) producedLink.replaceChildren(h("a", { href: `#/models/${v}` }, tr`作ったモデル ${v} を開く →`));
      }
    } catch (err) { hideEmpty(); log.append(h("div", { class: "err" }, err.message)); }
  };
  root.append(h("div", { class: "stack" },
    h("section", { class: "card" },
      h("div", { class: "row", style: { alignItems: "flex-start" } },
        h("dl", { class: "kv", style: { flex: 1 } },
          h("dt", {}, tr("状態")), h("dd", {}, statusEl),
          h("dt", {}, tr("コマンド")), h("dd", {}, h("code", {}, job.command)),
          h("dt", {}, tr("開始")), h("dd", {}, fmtDate(job.started_at, true), job.ended_at ? tr`（${duration(job.started_at, job.ended_at)}）` : ""),
          job.produces ? [h("dt", {}, tr("成果物")), h("dd", {}, h("span", { class: "mono" }, job.produces), " ", producedLink)] : null,
          job.stop_note ? [h("dt", {}, tr("停止")), h("dd", {}, job.stop_note)] : null),
        h("div", { class: "row" }, stopBtn, h("button", { type: "button", class: "ghost", onclick: () => launch(job.workflow, job.args.map((a) => (/\s/.test(a) ? `"${a}"` : a)).join(" ")) }, tr("同じ引数でもう一度…"))))),
    job.kind === "window" ? h("div", { class: "alert info" }, healthBadge("unknown", tr("画面")),
      job.status === "running" ? tr("別のウィンドウで開いています。閉じるとこのジョブも終わります。") : tr("ウィンドウを閉じたので終わりました。")) : null,
    log));
  poll();
}

/* ------------------------------------------------------------------ views: manual */

// 画面（ウィンドウ）のツールは、マニュアルの画面の説明へつなぐ
const MANUAL_GUI = { app: "gui-app", collector: "gui-collector", data_viewer: "gui-viewer", place_carry: "gui-places" };
const manualHref = (id) => `#/manual?s=${MANUAL_GUI[id] || `tool-${id}`}`;

async function viewManual(root, _p, query) {
  if (!state.manual) {
    const res = await fetch(tr.language === "en" ? "manual.en.html" : "manual.html", { cache: "no-store" }).catch(() => null);
    if (!res || !res.ok) throw new Error(tr("マニュアルを読み込めません"));
    state.manual = await res.text();
  }
  // 同じサーバーの静的なファイル（src/gui/web/static/manual.html）なので、そのまま入れる
  const body = h("div", { class: "manual-body card" });
  body.innerHTML = state.manual;
  // フェーズの印に、画面と同じアイコンを入れる
  body.querySelectorAll(".ph-icon[data-phase]").forEach((el) => { const p = phaseById(el.dataset.phase); if (p) el.innerHTML = iconSvg(p.icon); });
  const toc = h("nav", { class: "manual-toc", "aria-label": tr("目次") });
  const search = h("input", { type: "search", placeholder: tr("言葉で探す（例: 引数、デプロイ、fps）"), class: "manual-search" });
  toc.append(search);
  const list = h("ol");
  body.querySelectorAll("section[id]").forEach((sec) => {
    const title = sec.querySelector("h2");
    const item = h("li", {}, h("a", { href: `#/manual?s=${sec.id}` }, title ? title.textContent : sec.id));
    const subs = [...sec.querySelectorAll("h3[id], .tool[id]")];
    if (subs.length) {
      item.append(h("ol", {}, subs.map((el) => {
        // フェーズの見出し（「学習 — 説明」）は、目次では名前だけにする
        const label = el.matches(".tool") ? el.querySelector("h4").firstChild.textContent.trim() : el.textContent.split(" — ")[0].trim();
        return h("li", { class: el.matches(".tool") ? "tool-item" : "" }, h("a", { href: `#/manual?s=${el.id}` }, label));
      })));
    }
    list.append(item);
  });
  toc.append(list);
  search.addEventListener("input", () => {
    const q = search.value.trim().toLowerCase();
    body.querySelectorAll(".tool, section > table tbody tr").forEach((el) => {
      el.classList.toggle("dim-out", !!q && !el.textContent.toLowerCase().includes(q));
    });
  });
  root.append(h("div", { class: "manual-layout" }, toc, body));
  const target = query.get("s");
  requestAnimationFrame(() => {
    const el = target && document.getElementById(target);
    if (!el) { window.scrollTo(0, 0); return; }
    el.scrollIntoView({ block: "start" });
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 1600);
  });
}

/* ------------------------------------------------------------------ robot & emergency stop */

document.addEventListener("visibilitychange", () => {
  // 表に戻った時は、待たずに最新にする
  if (!document.hidden) { pollRobotNow(); }
});
let robotPollAt = 0;
function pollRobotNow() { if (Date.now() - robotPollAt > 3000) pollRobot(true); }
async function pollRobot(once) {
  robotPollAt = Date.now();
  const pill = document.getElementById("robot-pill");
  try {
    const r = await api("/robot/status");
    state.robot = r;
    document.getElementById("estop-reset").hidden = !(r.online && r.status.emergency_stop);
    if (r.online) {
      const st = r.status;
      const bat = st.sensors?.battery?.voltage;
      const note = r.calibration_note;
      pill.className = `pill ${st.emergency_stop ? "bad" : note ? "warn" : "good"}`;
      pill.replaceChildren(h("span", { class: "dot" }), st.emergency_stop ? tr("Pi 緊急停止中") : tr`Pi 接続中${bat ? tr`・${fmt(bat, 2)}V` : ""}${note ? tr("・車が記録と違う") : ""}`);
      pill.title = tr`モード ${st.mode}${note ? `\n${note}` : ""}`;
    } else {
      pill.className = "pill neutral";
      pill.replaceChildren(h("span", { class: "dot" }), tr("Pi 未接続"));
      pill.title = tr`Pi の API サーバーに接続できません（${r.error}）`;
    }
  } catch { pill.className = "pill bad"; pill.replaceChildren(h("span", { class: "dot" }), tr("サーバー停止中")); pill.title = tr("Control Center のサーバーが止まっています。起動し直してください"); }
  // タブが裏にある間は間隔を延ばす（見ていない時に Pi へ問い合わせ続けない）
  if (once === true) return;
  setTimeout(pollRobot, document.hidden ? 30000 : state.robot?.online ? 4000 : 10000);
}
async function pollJobs() {
  if (document.hidden) { setTimeout(pollJobs, 15000); return; }
  try {
    const jobs = await api("/jobs");
    const n = jobs.filter((j) => j.status === "running").length;
    const el = document.getElementById("nav-running");
    el.hidden = !n; el.textContent = n;
  } catch { /* 次の回で */ }
  setTimeout(pollJobs, 3000);
}
document.getElementById("estop").addEventListener("click", async () => {
  try { showEstop(await api("/robot/emergency_stop", { method: "POST", body: {} })); } catch (err) { toast(err.message, "error"); }
});
/** 緊急停止の結果。ボタンとチャットの「止めて」で同じものを出す */
function showEstop(r) {
  toast(`${r.robot}${r.stopped_jobs.length ? tr`・走行ジョブ ${r.stopped_jobs.length} 件を停止` : ""}`, r.ok ? "" : "error");
  if (r.ok) { confirmReset(); pollRobot(true); }
}
/** 緊急停止を解除するか聞く。停止のボタンとは別にして、押し間違えて解除しないようにする */
function confirmReset() {
  modal({
    title: tr("車を緊急停止しています"),
    body: [h("div", {}, tr("解除するまで、車は走りません。")), h("div", { class: "muted small" }, tr("解除しても、車は動き出しません。周りの安全を確かめてから解除してください。"))],
    actions: (close) => [
      h("button", { type: "button", class: "ghost", onclick: close }, tr("止めたままにする")),
      h("button", { type: "button", onclick: async () => {
        try {
          const x = await api("/robot/emergency_stop/reset", { method: "POST", body: {} });
          toast(x.ok ? tr("緊急停止を解除しました") : tr`解除できません（${x.error}）`, x.ok ? "" : "error");
          close();
          pollRobot(true);
        } catch (err) { toast(err.message, "error"); }
      } }, tr("停止を解除")),
    ],
  });
}
document.getElementById("estop-reset").addEventListener("click", confirmReset);

/* ------------------------------------------------------------------ chat (統合チャット) */

// 使い方と記録に答える。見るだけで、車は動かさない（「止めて」だけは緊急停止と同じ）。
// 答えと履歴は src/operator_chat/。履歴はサーバーが data/chats に残す
const chat = {
  panel: document.getElementById("chat"),
  toggle: document.getElementById("chat-toggle"),
  log: document.getElementById("chat-log"),
  text: /** @type {HTMLTextAreaElement} */ (document.getElementById("chat-text")),
  model: /** @type {HTMLSelectElement} */ (document.getElementById("chat-model")),
  history: document.getElementById("chat-history"),
  id: "",
  messages: [],
  // 答えを待っている会話。履歴から開き直しても、待っている質問を出す
  waiting: new Map(),
  ready: false,
};
// 会話は日本語だけなので、質問の例は訳さない
const CHAT_EXAMPLES = ["Pi で使っているモデルはどれ？", "確認した方がいいことはある？", "モデルを Pi へ送るには？", "ゲート試験の合格の条件は？"];
// 選んだ AI の説明。画面には出さず、マウスを重ねた時だけ出す
const CHAT_MODEL_HELP = {
  gemini: tr("質問とこれまでのやり取り、答えに使う記録の数値、説明書・仕様書の抜粋を Gemini へ送ります"),
  local: tr("PC の中だけで答えます（外へは送りません）"),
};
const stored = (store, key, value) => {
  try { if (value === undefined) return store.getItem(key); store.setItem(key, value); } catch { /* 保存できなくても使える */ }
  return null;
};

/** 返事の文字を画面の部品にする。使うのは段落、箇条書き、表、`コード`、**太字** だけ（HTML は入れない） */
function richText(text) {
  const inline = (t) => t.split(/(`[^`]+`|\*\*[^*]+\*\*)/).map((part) =>
    part.startsWith("`") && part.length > 2 ? h("code", {}, part.slice(1, -1))
      : part.startsWith("**") && part.length > 4 ? h("b", {}, part.slice(2, -2)) : part);
  const out = [];
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    if (line.startsWith("|")) {
      const rows = [];
      for (; i < lines.length && lines[i].trim().startsWith("|"); i++) {
        const cells = lines[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        if (!cells.every((c) => /^:?-+:?$/.test(c))) rows.push(cells);
      }
      i--;
      out.push(h("div", { class: "chat-table" }, h("table", {},
        h("thead", {}, h("tr", {}, rows[0].map((c) => h("th", {}, inline(c))))),
        h("tbody", {}, rows.slice(1).map((r) => h("tr", {}, r.map((c) => h("td", {}, inline(c)))))))));
      continue;
    }
    const item = line.match(/^(?:[-*・]|\d+[.)])\s+(.*)$/);
    if (item) {
      const tag = /^\d/.test(line) ? "ol" : "ul";
      const last = out[out.length - 1];
      const list = last?.tagName === tag.toUpperCase() ? last : h(tag);
      if (list !== last) out.push(list);
      list.append(h("li", {}, inline(item[1])));
      continue;
    }
    out.push(h("p", {}, inline(line.replace(/^#+\s*/, ""))));
  }
  return out;
}

function chatMessage(m) {
  if (m.role === "user") return h("div", { class: "chat-msg user" }, m.text);
  if (m.pending) return h("div", { class: "chat-msg", "data-turn": m.turn }, pendingText(m));
  return h("div", { class: `chat-msg ${m.kind === "error" || (m.kind === "stop" && !m.ok) ? "error" : ""}` },
    richText(m.text),
    (m.notes || []).map((n) => h("div", { class: "chat-note" }, healthBadge("warn"), h("span", {}, n))),
    m.proposals?.length ? h("div", { class: "chat-proposals" },
      m.proposals.map((p) => h("button", { type: "button", class: "small", onclick: () => openProposal(p) }, p.label)),
      h("span", { class: "muted small" }, tr("画面を開くだけです。押して実行するのはあなたです"))) : null,
    m.sources?.length ? h("div", { class: "chat-sources" }, h("span", { class: "muted" }, tr("根拠")),
      m.sources.map((src) => (src.href ? h("a", { href: src.href, onclick: () => { if (innerWidth <= 900) openChat(false); } }, src.title) : h("span", {}, src.title)))) : null);
}
/** 統合チャットの提案（v1）を開く。起動と採否は、いつもの画面と確認を通る。ここでは何も実行しない */
async function openProposal(/** @type {ChatProposal} */ p) {
  try {
    if (innerWidth <= 900) openChat(false);
    if (p.kind === "launch") {
      if (!state.catalog) await loadCatalog(); // 版の一覧と「有効」かの注意に使う
      return await launch(p.workflow, p.args);
    }
    if (p.kind === "stage") {
      const m = (await loadCatalog(true)).models.find((x) => x.version === p.version);
      if (!m) return toast(tr`${p.version} が見つかりません`, "error");
      return stageDialog(m, p.stage);
    }
  } catch (err) { toast(err.message, "error"); }
}
function drawChat() {
  chat.history.setAttribute("aria-pressed", "false");
  chat.log.replaceChildren(...(chat.messages.length ? chat.messages.map(chatMessage) : [
    h("div", { class: "chat-empty" },
      h("p", {}, tr("使い方と今の仕様、モデル・データ・走行の記録に答えます。")),
      CHAT_EXAMPLES.map((q) => h("button", { type: "button", class: "ghost small", onclick: () => askChat(q) }, q)))]));
  chat.log.scrollTop = chat.log.scrollHeight;
}
/** 会話を切り替える。id がなければ新しい会話を始める（前の会話は履歴に残る） */
function showChat(id, messages) {
  chat.id = id || crypto.randomUUID();
  chat.messages = messages || [];
  stored(sessionStorage, "picarx-chat-id", chat.id);
  drawChat();
}
const chatReply = (/** @type {ChatReply} */ r) => ({ role: "assistant", text: r.answer, kind: r.kind, ok: r.stop?.ok, sources: r.sources, notes: r.notes, proposals: r.proposals });
async function loadChat(id) {
  if (chat.waiting.has(id)) return showChat(id, chat.waiting.get(id));
  const { turns } = await api(`/chats/${id}`);
  if (chat.waiting.has(id)) return; // 読み込む間に質問した
  showChat(id, turns.flatMap((t) => [{ role: "user", text: t.question }, chatReply(t.reply)]));
}
async function drawHistory() {
  const saved = await api("/chats");
  // 最初の答えを待っている会話は、まだ保存されていない
  const fresh = [...chat.waiting].filter(([id]) => !saved.some((c) => c.id === id)).map(([id, m]) => ({ id, title: m[0].text }));
  const chats = [...fresh.reverse(), ...saved];
  chat.history.setAttribute("aria-pressed", "true");
  const open = (id) => loadChat(id).catch((err) => toast(err.message, "error"));
  const remove = (c) => modal({
    title: tr("チャットを削除"),
    body: h("p", {}, tr`「${c.title}」を履歴から削除します。元には戻せません。`),
    actions: (close) => [
      h("button", { type: "button", class: "ghost", onclick: close }, tr("やめる")),
      h("button", { type: "button", class: "danger", onclick: async () => {
        try {
          await api(`/chats/${c.id}/delete`, { method: "POST", body: {} });
          chat.waiting.delete(c.id);
          close();
          if (c.id === chat.id) showChat();
          await drawHistory();
        } catch (err) { toast(err.message, "error"); }
      } }, tr("削除")),
    ],
  });
  chat.log.replaceChildren(chats.length ? h("ul", { class: "chat-list" }, chats.map((c) => h("li", {},
    h("button", { type: "button", class: "ghost", "aria-current": String(c.id === chat.id), onclick: () => open(c.id) },
      h("span", {}, c.title), h("span", { class: "muted small" }, chat.waiting.has(c.id) ? tr("回答中") : fmtDate(c.updated_at))),
    h("button", { type: "button", class: "ghost icon-only", title: tr("削除"), "aria-label": tr`「${c.title}」を削除`, onclick: () => remove(c) }, "×"))))
    : h("p", { class: "muted" }, tr("履歴はまだありません。")));
  chat.log.scrollTop = 0;
}
/** 答えを待つ間の表示: 今していること（サーバーが知らせる）と、待った秒数 */
function pendingText(m) {
  const seconds = Math.floor((Date.now() - m.sentAt) / 1000);
  return [h("span", { class: "spinner" }), ` ${m.stage || tr("考えています")}…`,
    seconds >= 2 ? h("span", { class: "muted small chat-wait" }, tr`${seconds}秒`) : null];
}
const CHAT_PROGRESS_MS = 1000;
/** 待っている質問の経過を1秒ごとに読み、表示している吹き出しだけを書き換える */
function followProgress(waiting) {
  const tick = async () => {
    if (!waiting.pending) return;
    try {
      /** @type {ChatProgress} */
      const r = await api(`/chat/progress/${waiting.turn}`);
      if (r.stage) waiting.stage = r.stage;
    } catch { /* 経過が読めなくても、答えは待てる */ }
    if (!waiting.pending) return;
    chat.log.querySelector(`[data-turn="${waiting.turn}"]`)?.replaceChildren(...pendingText(waiting));
    setTimeout(tick, document.hidden ? 5000 : CHAT_PROGRESS_MS);
  };
  setTimeout(tick, CHAT_PROGRESS_MS);
}
async function askChat(text) {
  text = text.trim();
  if (!text) return;
  // 前の答えを待っている間も送れる（「止めて」を待たせない）
  const { id, messages } = chat;
  const turn = crypto.randomUUID();
  const waiting = { role: "assistant", pending: true, turn, sentAt: Date.now(), stage: "" };
  messages.push({ role: "user", text }, waiting);
  chat.waiting.set(id, messages);
  drawChat();
  followProgress(waiting);
  const done = (message) => {
    Object.assign(waiting, message, { pending: false });
    if (!messages.some((m) => m.pending)) chat.waiting.delete(id);
    // 待っている間に、ほかの会話や履歴の一覧へ移っていれば、その画面のままにする
    if (chat.id === id && chat.history.getAttribute("aria-pressed") !== "true") drawChat();
  };
  try {
    /** @type {ChatReply} */
    const r = await api("/chat", { method: "POST", body: { text, chat: id, turn, model: chat.model.value || "gemini" } });
    done(chatReply(r));
    if (r.saved === false) toast(tr("このやり取りを履歴に保存できませんでした"), "error");
    if (r.stop) showEstop(r.stop);
  } catch (err) { done({ text: err.message, kind: "error" }); }
}
async function openChat(open) {
  chat.panel.hidden = !open;
  document.body.classList.toggle("chat-open", open);
  chat.toggle.setAttribute("aria-expanded", String(open));
  stored(sessionStorage, "picarx-chat-open", open ? "1" : "");
  if (!open) return;
  if (chat.ready) return warmChat();
  try {
    /** @type {ChatModels} */
    const r = await api("/chat");
    chat.model.replaceChildren(...r.models.map((m) => h("option", { value: m.id }, m.label)));
    const saved = stored(localStorage, "picarx-chat-model");
    chat.model.value = r.models.some((m) => m.id === saved) ? saved : r.default;
    chat.ready = true;
    syncChatModel();
  } catch (err) { toast(err.message, "error"); }
}
function syncChatModel() { chat.model.title = CHAT_MODEL_HELP[chat.model.value] || ""; warmChat(); }
/** PC の中の AI を選んでいる時だけ、質問の前にモデルを読み込んでおく。失敗しても質問はできる */
function warmChat() {
  if (chat.model.value === "local") api("/chat/warm", { method: "POST", body: { model: "local" } }).catch(() => {});
}
chat.toggle.addEventListener("click", async () => { const open = chat.panel.hidden; await openChat(open); if (open) chat.text.focus(); });
document.getElementById("chat-close").addEventListener("click", () => { openChat(false); chat.toggle.focus(); });
document.getElementById("chat-new").addEventListener("click", () => { showChat(); chat.text.focus(); });
chat.history.addEventListener("click", () => {
  if (chat.history.getAttribute("aria-pressed") === "true") drawChat();
  else drawHistory().catch((err) => toast(err.message, "error"));
});
chat.model.addEventListener("change", () => { stored(localStorage, "picarx-chat-model", chat.model.value); syncChatModel(); });
const sendChat = () => { const t = chat.text.value; chat.text.value = ""; askChat(t); };
document.getElementById("chat-form").addEventListener("submit", (e) => { e.preventDefault(); sendChat(); });
// 日本語の変換を決める Enter では送らない
chat.text.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); } });
// 画面を開き直しても、同じ会話を続ける
const lastChat = stored(sessionStorage, "picarx-chat-id");
showChat(lastChat);
if (lastChat) loadChat(lastChat).catch(() => { /* まだ何も聞いていない会話 */ });
if (stored(sessionStorage, "picarx-chat-open")) openChat(true);

/* ------------------------------------------------------------------ views: settings */

// 説明の中の `...` をコードの表示にする
const withCode = (text) => text.split(/`([^`]+)`/).map((part, i) => (i % 2 ? h("code", {}, part) : part));

async function viewSettings(root) {
  const data = await api("/settings");
  const store = data.secret_store;
  const SOURCE = {
    env: tr("OS の環境変数で決まっています"),
    dotenv: "python/.env",
    keyring: store.name,
    default: tr("未設定（既定値）"),
  };
  const inputs = new Map();
  const groups = [...new Set(data.items.map((i) => i.group))];

  const secretStatus = (item) => {
    if (!item.set) return h("span", { class: "badge outline" }, tr("未設定"));
    if (item.source === "keyring") return h("span", { class: "badge stage-approved", title: SOURCE.keyring }, tr`設定済み・${store.name}`);
    if (item.source === "env") return h("span", { class: "badge outline", title: SOURCE.env }, tr("設定済み・環境変数"));
    return h("span", { class: "badge changed-warn", title: tr("暗号化されていないファイルに入っています") }, tr("設定済み・.env（平文）"));
  };

  const field = (item) => {
    const locked = item.source === "env";
    const input = h("input", {
      type: item.secret ? "password" : "text",
      value: item.secret ? "" : item.value || "",
      placeholder: item.secret ? (item.set ? tr("変える時だけ入力") : tr("入力して保存")) : item.placeholder || "",
      autocomplete: item.secret ? "new-password" : "off",
      spellcheck: false,
      disabled: locked,
      "aria-label": item.label,
    });
    inputs.set(item.key, { item, input });
    return h("div", { class: "field setting" },
      h("span", {}, item.label, h("code", { class: "flag" }, item.key),
        item.secret ? h("span", { class: "flag" }, secretStatus(item)) : (item.source === "default" ? null : h("span", { class: "flag" }, SOURCE[item.source]))),
      h("div", { class: "row setting-input" }, input,
        item.secret && item.set && !locked
          ? h("button", { type: "button", class: "ghost small", onclick: () => save({ [item.key]: "" }, tr`${item.label}を消しました`) }, tr("消す"))
          : null),
      h("small", { class: "muted" }, withCode(item.help)),
      locked ? h("small", { class: "muted" }, SOURCE.env) : null);
  };

  async function save(values, message) {
    try {
      const r = await api("/settings", { method: "POST", body: { values } });
      toast(message || tr`保存しました（${r.changed.length} 件）。動いているツールには、起動し直すと反映されます`);
      render();
    } catch (err) { toast(err.message, "error"); }
  }

  function collect() {
    const values = {};
    for (const [key, { item, input }] of inputs) {
      if (input.disabled) continue;
      const v = input.value.trim();
      if (item.secret) { if (v) values[key] = v; }
      else if (v !== (item.value || "")) values[key] = v;
    }
    return values;
  }

  const alerts = [];
  if (!store.available) {
    alerts.push(h("div", { class: "alert warn" }, healthBadge("warn"), h("span", {}, tr("この PC では資格情報の保管庫が使えません。API キーとトークンは python/.env に平文で保存されます。"))));
  } else if (data.plain_secrets.length) {
    const labels = data.items.filter((i) => data.plain_secrets.includes(i.key)).map((i) => i.label).join(tr("、"));
    alerts.push(h("div", { class: "alert warn" }, healthBadge("warn"),
      h("span", {}, tr`${labels} が python/.env に平文で入っています。${store.name}へ移すと、ファイルからは消えます。`),
      h("button", { type: "button", class: "small", onclick: async () => {
        try { const r = await api("/settings/migrate_secrets", { method: "POST", body: {} }); toast(tr`${r.moved.length} 件を${store.name}へ移しました`); render(); }
        catch (err) { toast(err.message, "error"); }
      } }, tr`${store.name}へ移す`)));
  }

  root.append(
    h("p", { class: "lead" }, withCode(tr`この PC だけの設定で、リポジトリには入りません。API キーとトークンは${store.available ? store.name : "python/.env"}に保存し、画面には表示しません。`)),
    h("div", { class: "stack" }, ...alerts,
      ...groups.map((g) => card(g, null, h("div", { class: "settings-grid" }, data.items.filter((i) => i.group === g).map(field))))),
    h("div", { class: "row settings-actions" },
      h("button", { type: "button", onclick: () => {
        const values = collect();
        if (!Object.keys(values).length) { toast(tr("変わった値はありません")); return; }
        save(values);
      } }, tr("保存")),
      h("button", { type: "button", class: "ghost", onclick: () => render() }, tr("元に戻す")),
      h("span", { class: "muted small" }, tr("保存した値は、この画面とこれから起動するツールで使われます。"))));
}

/* ------------------------------------------------------------------ router */

const ROUTES = {
  overview: [tr("概要"), viewOverview],
  body: [tr("車体"), viewBody],
  data: [tr("データ"), viewData, viewSession],
  models: [tr.as("モデル", "ページ"), viewModels, viewModel],
  compare: [tr("比較・評価"), viewCompare],
  deploy: [tr("デプロイ"), viewDeploy],
  runs: [tr("走行記録"), viewRuns, viewRun],
  lineage: [tr("トレーサビリティ"), viewLineage],
  machine: [tr("機体と校正"), viewMachine],
  components: [tr("構成"), viewComponents],
  tools: [tr.as("ツール", "ページ"), viewTools],
  jobs: [tr.as("ジョブ", "ページ"), viewJobs, viewJob],
  manual: [tr("操作マニュアル"), viewManual],
  settings: [tr("設定"), viewSettings],
};
function setTitle(text) { document.getElementById("page-title").textContent = text; document.title = `${text} — PiCar-X Control Center`; }

const RECORD_PAGES = ["overview", "body", "data", "models", "compare", "deploy", "runs", "lineage"];

let renderSeq = 0;
async function render() {
  state.timers.forEach(clearTimeout);
  state.timers = [];
  hideTip();
  const seq = ++renderSeq;
  const [path, qs] = (location.hash.replace(/^#\/?/, "") || "overview").split("?");
  const [name, ...rest] = path.split("/").map(decodeURIComponent);
  const route = ROUTES[name] || ROUTES.overview;
  const routeName = ROUTES[name] ? name : "overview";
  document.querySelectorAll(".sidebar a[data-route]").forEach((/** @type {HTMLElement} */ a) => a.classList.toggle("active", a.dataset.route === routeName));
  setTitle(route[0]);
  setPagePhase(routeName);
  document.body.classList.remove("menu-open");
  const view = document.getElementById("view");
  const root = h("div");
  view.replaceChildren(h("div", { class: "loading" }, h("span", { class: "spinner" }), tr("読み込み中…")));
  try {
    const detail = rest.length && route[2];
    const fn = detail ? route[2] : route[1];
    await fn(root, rest, new URLSearchParams(qs || ""));
    // 一覧の画面には、開発の流れの中の位置と、そのフェーズのツールを上に出す
    if (!detail) {
      await loadWorkflows().catch(() => null);
      const head = phaseHeader(routeName);
      if (head) root.prepend(head);
    }
    // 記録の画面はまだ機体で分けていない。選んだ機体の記録だと思わせない
    if (RECORD_PAGES.includes(routeName) && state.machine && state.machine !== "picar-x") {
      root.prepend(h("div", { class: "alert info" }, healthBadge("unknown", tr("情報")), tr`この画面の記録は PiCar-X の物です（${machineName()} の物ではありません）`));
    }
    if (seq === renderSeq) view.replaceChildren(root);
  } catch (err) {
    if (seq === renderSeq) view.replaceChildren(h("div", { class: "alert error" }, healthBadge("error"), h("span", {}, tr`読み込めません: ${err.message}`)));
  }
}
window.addEventListener("hashchange", () => {
  if (restarted && !chat.text.value && !chat.waiting.size) return location.reload();
  render();
});
document.getElementById("refresh").addEventListener("click", async (e) => {
  const button = /** @type {HTMLButtonElement} */ (e.currentTarget);
  button.disabled = true;
  try { await loadCatalog(true); render(); toast(tr("表示を最新にしました")); } catch (err) { toast(err.message, "error"); } finally { button.disabled = false; }
});
document.getElementById("menu-toggle").addEventListener("click", () => document.body.classList.toggle("menu-open"));
// 表示の明暗の切り替え。ボタンには押すと何になるかを出す（「テーマ」だけでは分からないため）
const themeButton = document.getElementById("theme-toggle");
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => document.documentElement.dataset.theme === "dark" || (!document.documentElement.dataset.theme && darkQuery.matches);
function syncThemeButton() {
  /** @type {HTMLElement} */ (themeButton.querySelector("i")).innerHTML = iconSvg(ICONS[isDark() ? "sun" : "moon"]);
  /** @type {HTMLElement} */ (themeButton.querySelector("span")).textContent = isDark() ? tr("明るくする") : tr("暗くする");
  themeButton.title = isDark() ? tr("明るい表示に切り替え") : tr("暗い表示に切り替え");
}
themeButton.addEventListener("click", () => {
  document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  try { localStorage.setItem("picarx-theme", document.documentElement.dataset.theme); } catch { /* 保存できなくても表示は変える */ }
  syncThemeButton();
});
darkQuery.addEventListener("change", syncThemeButton);
// 言葉の切り替え。文は読み込みの時に決まるので、選んだ後に開き直す
document.getElementById("language-toggle").addEventListener("click", async () => {
  try {
    await api("/language", { method: "POST", body: { language: tr.language === "en" ? "ja" : "en" } });
    location.reload();
  } catch (err) { toast(err.message, "error"); }
});
try { const t = localStorage.getItem("picarx-theme"); if (t) document.documentElement.dataset.theme = t; } catch { /* なし */ }
syncThemeButton();

(async () => {
  try {
    state.phases = await api("/phases");
    buildNavFlow();
    await loadMachines();
  } catch { /* フェーズを読めなくても画面は出す（サーバーが止まっている時は各画面が理由を出す） */ }
  render();
  pollRobot();
  pollJobs();
})();
