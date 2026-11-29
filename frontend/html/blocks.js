"use strict";

/* PagedAttention block view.
 * Data: /blocks/<exporter> -> the exporter's /blocks, a snapshot written by the
 * kvmon_blocks vLLM plugin (serving/kvmon_blocks). Server list: Prometheus. */

const POLL_MS = 500;
const css = (name) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
const C = {
  used: css("--series-1"), shared: css("--series-2"), cached: css("--series-3"),
  free: css("--free"), surface: css("--surface-1"), text: css("--text-primary"),
  secondary: css("--text-secondary"), muted: css("--text-muted"),
};
const STATES = [
  { key: "used", name: "사용 중 (ref = 1)", color: C.used },
  { key: "shared", name: "공유 (ref ≥ 2)", color: C.shared },
  { key: "cached", name: "캐시됨 (free, prefix 해시 보존)", color: C.cached, cls: "sw-cached" },
  { key: "free", name: "빈 블록", color: C.free },
];
const STATE_IDX = { free: 0, used: 1, shared: 2, cached: 3 };
const STATE_COLOR = [C.free, C.used, C.shared, C.cached];
const STATE_NAME = ["빈 블록", "사용 중", "공유", "캐시됨 (free)"];
// cached blocks are free (reclaimable): drawn recessive so live blocks stand out
const STATE_ALPHA = [1, 1, 1, 0.45];
const STATUS_KO = {
  RUNNING: "처리 중", WAITING: "대기", PREEMPTED: "선점됨",
  WAITING_FOR_REMOTE_KVS: "대기 (원격 KV)", WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR: "대기 (문법)",
  WAITING_FOR_STREAMING_REQ: "대기 (스트리밍)",
};

/* ---------- formatting ---------- */
const MiB = 1024 ** 2, GiB = 1024 ** 3;
function fmtBytes(b) {
  if (!isFinite(b)) return "–";
  if (b >= GiB) return (b / GiB).toFixed(2) + " GiB";
  if (b >= MiB) return (b / MiB).toFixed(1) + " MiB";
  return (b / 1024).toFixed(0) + " KiB";
}
const fmtInt = (v) => (isFinite(v) ? Math.round(v).toLocaleString("en-US") : "–");
const fmtPct = (v) => (isFinite(v) ? (v < 10 ? v.toFixed(1) : v.toFixed(0)) + "%" : "–");
const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString([], { hour12: false });
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
/** vLLM request ids are long ("chatcmpl-<uuid>-<suffix>"): keep the readable part. */
function shortId(id) {
  const m = /^([a-z]+)-([0-9a-f]{6})[0-9a-f-]*?(?:-([0-9a-f]{4,}))?$/i.exec(id);
  return m ? `${m[1]}-${m[2]}…` : id.length > 18 ? id.slice(0, 16) + "…" : id;
}

/* ---------- tooltip ---------- */
const tip = document.getElementById("tooltip");
function showTip(x, y, title, rows) {
  tip.innerHTML = (title ? `<div class="t">${title}</div>` : "") + rows.map((r) =>
    `<div class="row"><span class="k">${r.color ? `<span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${r.color}"></span>` : ""}${r.name}</span><span class="v">${r.value}</span></div>`
  ).join("");
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let left = x + 14, top = y + 14;
  if (left + w > window.innerWidth - 8) left = x - w - 14;
  if (top + h > window.innerHeight - 8) top = y - h - 14;
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}
const hideTip = () => { tip.hidden = true; };

const legendHTML = (items) => items.map((it) =>
  `<span class="item"><span class="sw ${it.cls || ""}" style="background:${it.color}"></span>${it.name}${it.value != null ? ` <span class="v">${it.value}</span>` : ""}</span>`
).join("");

/* ---------- snapshot model ---------- */
/** Decode the plugin's JSON into what the views need. */
function buildModel(snap) {
  const s = snap.static;
  const raw = atob(snap.blocks);
  const n = raw.length;
  const ref = new Uint8Array(n), state = new Uint8Array(n);
  const counts = { used: 0, shared: 0, cached: 0, free: 0 };
  for (let i = 0; i < n; i++) {
    const b = raw.charCodeAt(i);
    const r = b & 0x7f, hashed = (b & 0x80) !== 0;
    ref[i] = r;
    if (i === s.null_block) { state[i] = STATE_IDX.free; continue; }
    const k = r >= 2 ? "shared" : r === 1 ? "used" : hashed ? "cached" : "free";
    state[i] = STATE_IDX[k];
    counts[k]++;
  }
  // Each request's block table. owners: physical id -> [[reqIdx, logical idx]]
  const owners = new Map();
  const bs = s.block_size;
  const fill = new Uint8Array(n); // most slots any owner has written in the block
  const reqs = snap.requests.map((r, ri) => {
    let sharedBlocks = 0;
    r.blocks.forEach((pid, li) => {
      if (pid === s.null_block) return;
      let o = owners.get(pid);
      if (!o) owners.set(pid, (o = []));
      o.push([ri, li]);
      if (ref[pid] >= 2) sharedBlocks++;
      const f = Math.max(0, Math.min(bs, r.computed - li * bs));
      if (f > fill[pid]) fill[pid] = f;
    });
    const lastFill = r.blocks.length ? Math.max(0, Math.min(bs, r.computed - (r.blocks.length - 1) * bs)) : 0;
    return { ...r, idx: ri, sharedBlocks, lastFill };
  });
  return { snap, s, n, ref, state, counts, owners, fill, reqs, bs };
}

/* ---------- block grid (canvas) ---------- */
class BlockGrid {
  constructor(el) {
    this.el = el;
    this.canvas = document.createElement("canvas");
    el.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.model = null;
    this.hoverBlock = -1;
    this.selected = null; // request id
    new ResizeObserver(() => this.draw()).observe(el);
    this.canvas.addEventListener("mousemove", (e) => this.onMove(e));
    this.canvas.addEventListener("mouseleave", () => { this.hoverBlock = -1; hideTip(); this.draw(); });
    this.canvas.addEventListener("click", () => {
      const o = this.model && this.model.owners.get(this.hoverBlock);
      if (o) selectRequest(this.model.reqs[o[0][0]].id);
    });
  }

  setModel(m) { this.model = m; this.draw(); if (this.lastEvent && this.hoverBlock >= 0) this.onMove(this.lastEvent); }

  /** Cell size so every block fits in the width and at most ~560px of height. */
  layout() {
    const w = this.el.clientWidth, n = this.model.n;
    const maxH = Math.max(240, Math.min(560, window.innerHeight * 0.6));
    let cell = Math.floor(Math.sqrt((w * maxH) / n));
    cell = Math.max(3, Math.min(cell, 18));
    const gap = cell >= 4 ? 1 : 0;
    const pitch = cell;
    const cols = Math.max(1, Math.floor((w + gap) / pitch));
    const rows = Math.ceil(n / cols);
    return { w, cell, gap, pitch, cols, rows, h: rows * pitch };
  }

  /** Requests to emphasise: the selected one, else the owners of the hovered block. */
  focus() {
    const m = this.model;
    const set = new Set();
    if (this.hoverBlock >= 0 && m.owners.has(this.hoverBlock)) {
      for (const [ri] of m.owners.get(this.hoverBlock)) set.add(ri);
    } else if (this.selected != null) {
      const r = m.reqs.find((x) => x.id === this.selected);
      if (r) set.add(r.idx);
    }
    return set;
  }

  draw() {
    const m = this.model;
    if (!m) return;
    const L = (this.L = this.layout());
    const dpr = window.devicePixelRatio || 1;
    this.el.style.height = L.h + "px";
    this.canvas.width = L.w * dpr;
    this.canvas.height = L.h * dpr;
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, L.w, L.h);

    const focus = this.focus();
    const focused = (i) => {
      const o = m.owners.get(i);
      return o ? o.some(([ri]) => focus.has(ri)) : false;
    };
    const size = L.cell - L.gap;
    const radius = size >= 8 ? 2 : 0;
    // one pass per state colour keeps fillStyle changes low for ~10^4-10^5 cells
    for (let st = 0; st < 4; st++) {
      for (const dim of [false, true]) {
        ctx.fillStyle = STATE_COLOR[st];
        ctx.globalAlpha = STATE_ALPHA[st] * (dim ? 0.22 : 1);
        ctx.beginPath();
        for (let i = 0; i < m.n; i++) {
          if (m.state[i] !== st) continue;
          const isDim = focus.size > 0 && !focused(i);
          if (isDim !== dim) continue;
          const x = (i % L.cols) * L.pitch, y = Math.floor(i / L.cols) * L.pitch;
          if (radius) ctx.roundRect(x, y, size, size, radius); else ctx.rect(x, y, size, size);
        }
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;

    // partially filled blocks: show the empty slots of the last block as a hollow top
    if (size >= 8) {
      ctx.fillStyle = C.surface;
      ctx.globalAlpha = 0.55;
      for (const [pid] of m.owners) {
        const f = m.fill[pid];
        if (f >= m.bs || m.state[pid] === STATE_IDX.free) continue;
        const x = (pid % L.cols) * L.pitch, y = Math.floor(pid / L.cols) * L.pitch;
        const emptyH = Math.round(size * (1 - f / m.bs));
        if (emptyH > 0) ctx.fillRect(x, y, size, emptyH);
      }
      ctx.globalAlpha = 1;
    }

    // selected request: connect its physical blocks in logical order
    const sel = this.selected != null && m.reqs.find((x) => x.id === this.selected);
    if (sel && sel.blocks.length) {
      const c = (pid) => [(pid % L.cols) * L.pitch + size / 2, Math.floor(pid / L.cols) * L.pitch + size / 2];
      ctx.strokeStyle = C.text; ctx.lineWidth = 1.5; ctx.lineJoin = "round";
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      sel.blocks.forEach((pid, i) => { const [x, y] = c(pid); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.globalAlpha = 1;
      // start marker (logical block 0) with a surface ring
      const [x0, y0] = c(sel.blocks[0]);
      ctx.beginPath(); ctx.arc(x0, y0, 4, 0, Math.PI * 2);
      ctx.fillStyle = C.text; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke();
    }

    // hovered block outline
    if (this.hoverBlock >= 0) {
      const i = this.hoverBlock;
      ctx.strokeStyle = C.text; ctx.lineWidth = 1.5;
      ctx.strokeRect((i % L.cols) * L.pitch - 1, Math.floor(i / L.cols) * L.pitch - 1, size + 2, size + 2);
    }
  }

  onMove(e) {
    this.lastEvent = e;
    const m = this.model, L = this.L;
    if (!m || !L) return;
    const rect = this.canvas.getBoundingClientRect();
    const col = Math.floor((e.clientX - rect.left) / L.pitch), row = Math.floor((e.clientY - rect.top) / L.pitch);
    const i = row * L.cols + col;
    if (col < 0 || col >= L.cols || i < 0 || i >= m.n) { this.hoverBlock = -1; hideTip(); this.draw(); return; }
    if (i !== this.hoverBlock) { this.hoverBlock = i; this.draw(); }
    this.canvas.style.cursor = m.owners.has(i) ? "pointer" : "default";
    const st = m.state[i];
    const rows = [{ name: "상태", value: i === m.s.null_block ? "null 블록 (예약)" : STATE_NAME[st], color: STATE_COLOR[st] }];
    if (st !== STATE_IDX.free) rows.push({ name: "ref_cnt", value: m.ref[i] });
    const o = m.owners.get(i) || [];
    if (o.length) rows.push({ name: "채운 슬롯", value: `${m.fill[i]} / ${m.bs}` });
    for (const [ri, li] of o.slice(0, 6)) rows.push({ name: shortId(m.reqs[ri].id), value: `논리 블록 ${li}` });
    if (o.length > 6) rows.push({ name: `외 ${o.length - 6}개 요청`, value: "" });
    showTip(e.clientX, e.clientY, `물리 블록 #${i}`, rows);
  }
}

/* ---------- requests table + block table ---------- */
function renderRequests(m) {
  const tbody = document.getElementById("reqs");
  const order = { RUNNING: 0, PREEMPTED: 1 };
  const reqs = [...m.reqs].sort((a, b) =>
    (order[a.status] ?? 2) - (order[b.status] ?? 2) || a.arrival - b.arrival);
  if (!reqs.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">진행 중인 요청이 없습니다. <code>./bench.sh</code>로 부하를 걸어보세요.</td></tr>`;
    return;
  }
  tbody.innerHTML = reqs.map((r) => `
    <tr data-id="${esc(r.id)}" class="${r.id === grid.selected ? "sel" : ""}">
      <td title="${esc(r.id)}"><code>${esc(shortId(r.id))}</code></td>
      <td>${esc(STATUS_KO[r.status] || r.status)}</td>
      <td class="num">${fmtInt(r.computed)} / ${fmtInt(r.tokens)}</td>
      <td class="num">${r.blocks.length}</td>
      <td class="num">${r.blocks.length ? `${r.lastFill} / ${m.bs}` : "–"}</td>
      <td class="num">${r.sharedBlocks || ""}</td>
    </tr>`).join("");
}

function renderBlockTable(m) {
  const box = document.getElementById("bt");
  const r = grid.selected != null && m.reqs.find((x) => x.id === grid.selected);
  document.getElementById("bt-title").textContent = r ? `Block table · ${shortId(r.id)}` : "Block table";
  document.getElementById("bt-hint").textContent = r ? `논리 블록 i = 토큰 [i·${m.bs}, (i+1)·${m.bs})` : "";
  if (!r) {
    box.innerHTML = `<div class="bt-empty">${grid.selected ? "이 요청은 끝났습니다." : "왼쪽 표나 블록을 클릭해 요청을 고르세요."}</div>`;
    return;
  }
  if (!r.blocks.length) { box.innerHTML = `<div class="bt-empty">아직 블록이 없습니다 (${esc(STATUS_KO[r.status] || r.status)}).</div>`; return; }
  box.innerHTML = `<div class="bt-head"><span>논리</span><span>→ 물리</span></div>` + r.blocks.map((pid, li) => {
    const f = Math.max(0, Math.min(m.bs, r.computed - li * m.bs));
    const st = m.state[pid];
    return `<div class="bt-chip" data-pid="${pid}" style="--c:${STATE_COLOR[st]}">
      <span class="bt-l">${li}</span><span class="bt-p">#${pid}</span>
      <span class="bt-fill" title="${f}/${m.bs} 슬롯"><i style="width:${(f / m.bs) * 100}%"></i></span>
      ${m.ref[pid] >= 2 ? `<span class="bt-ref" title="ref_cnt">×${m.ref[pid]}</span>` : ""}
    </div>`;
  }).join("");
}

function renderCow(m) {
  const ev = m.snap.cow || [];
  document.getElementById("cow").hidden = !ev.length;
  if (!ev.length) return;
  document.getElementById("cow-list").innerHTML = ev.slice(-8).reverse().map((e) =>
    `<div>${fmtTime(e.t)} <code>${esc(shortId(e.req))}</code> 논리 ${e.logical}: #${e.src} → #${e.dst} 복사</div>`).join("");
}

/* ---------- contiguous vs paged ---------- */
function renderCompare(m) {
  const s = m.s, bs = m.bs, perTok = s.bytes_per_block / bs;
  const active = m.reqs.filter((r) => r.blocks.length);
  const capacity = (m.n - 1) * s.bytes_per_block; // minus the null block

  // PagedAttention: physical blocks in use, split into written slots and empty slots
  let usedBlocks = 0, filled = 0;
  for (const [pid] of m.owners) {
    if (m.state[pid] === STATE_IDX.used || m.state[pid] === STATE_IDX.shared) { usedBlocks++; filled += m.fill[pid]; }
  }
  const logicalBlocks = active.reduce((a, r) => a + r.blocks.length, 0);
  const paged = { tokens: filled * perTok, slack: (usedBlocks * bs - filled) * perTok };
  // Contiguous (the paper's baseline): every request reserves max_model_len slots up front
  const tokens = active.reduce((a, r) => a + r.computed, 0);
  const contig = { tokens: tokens * perTok, slack: (active.length * s.max_model_len - tokens) * perTok };
  const pagedTotal = paged.tokens + paged.slack, contigTotal = contig.tokens + contig.slack;
  // scale to the larger bar; the capacity marker only shows when it falls inside
  const scale = Math.max(pagedTotal, contigTotal) || 1;
  const capInside = capacity <= scale;

  const SEG = [
    { key: "tokens", name: "KV가 실제로 쓰인 슬롯", cls: "c-tokens", color: C.used },
    { key: "slack", name: "할당됐지만 빈 슬롯", cls: "c-slack", color: "" },
  ];
  const bar = (label, v, total) => `
    <div class="cmp-row">
      <div class="cmp-label">${label}</div>
      <div class="cmp-track">
        <div class="cmp-bar">${SEG.map((g) => v[g.key] > 0
          ? `<div class="${g.cls}" data-k="${g.key}" data-v="${v[g.key]}" style="flex:0 0 calc(${(v[g.key] / scale) * 100}% - 2px)"></div>` : "").join("")}</div>
        ${capInside ? `<div class="cap" style="left:${(capacity / scale) * 100}%" title="KV cache 전체 용량 ${fmtBytes(capacity)}"></div>` : ""}
      </div>
      <div class="cmp-val"><b>${fmtBytes(total)}</b> · 낭비 ${fmtPct(total ? (v.slack / total) * 100 : NaN)}</div>
    </div>`;
  const cmp = document.getElementById("cmp");
  cmp.innerHTML = bar("PagedAttention (지금)", paged, pagedTotal) + bar(`연속 할당 (요청마다 ${fmtInt(s.max_model_len)} 토큰 예약)`, contig, contigTotal);
  cmp.querySelectorAll(".cmp-bar > div").forEach((el) => {
    const g = SEG.find((x) => x.key === el.dataset.k);
    el.addEventListener("mousemove", (e) => showTip(e.clientX, e.clientY, el.closest(".cmp-row").querySelector(".cmp-label").textContent,
      [{ name: g.name, color: g.key === "slack" ? C.free : g.color, value: `${fmtBytes(+el.dataset.v)} (${fmtInt(+el.dataset.v / perTok)} 토큰)` }]));
    el.addEventListener("mouseleave", hideTip);
  });

  document.getElementById("cmp-legend").innerHTML = legendHTML([
    { name: SEG[0].name, color: C.used },
    { name: SEG[1].name, color: "", cls: "sw-slack" },
    capInside ? { name: `KV cache 전체 용량 (${fmtBytes(capacity)})`, color: C.secondary, cls: "sw-cap" }
      : { name: `KV cache 전체 용량 ${fmtBytes(capacity)} (막대 범위 밖)`, color: C.secondary, cls: "sw-cap" },
  ]);
  document.getElementById("cmp-hint").textContent = `블록을 가진 요청 ${active.length}개 기준 · 토큰 1개 = ${fmtBytes(perTok)}${s.tp > 1 ? " (GPU 1장)" : ""}`;
  const fits = Math.floor(capacity / (s.max_model_len * perTok));
  const saved = logicalBlocks - usedBlocks;
  document.getElementById("cmp-note").innerHTML = active.length
    ? `연속 할당이었다면 이 KV cache에는 요청을 최대 <b>${fits}개</b>까지만 동시에 넣을 수 있습니다. 지금은 <b>${active.length}개</b>가 들어가 있습니다.` +
      (saved > 0 ? ` 블록 공유로 아낀 블록: <b>${fmtInt(saved)}개</b> (${fmtBytes(saved * s.bytes_per_block)}).` : "")
    : `블록을 가진 요청이 없습니다. 연속 할당이었다면 이 KV cache에는 요청을 최대 <b>${fits}개</b>까지만 동시에 넣을 수 있습니다.`;
}

/* ---------- tiles ---------- */
function renderTiles(m) {
  const s = m.s, total = m.n - 1;
  const set = (id, v) => { document.getElementById(id).textContent = v; };
  set("t-total", fmtInt(total));
  set("t-total-u", `${s.block_size} 토큰 · ${fmtBytes(s.bytes_per_block)} / 블록`);
  const inUse = m.counts.used + m.counts.shared;
  set("t-used", fmtInt(inUse));
  set("t-used-u", `${fmtPct((inUse / total) * 100)} · ${fmtBytes(inUse * s.bytes_per_block)}`);
  set("t-shared", fmtInt(m.counts.shared));
  set("t-shared-u", s.prefix_caching ? "prefix caching으로 공유" : "prefix caching 꺼짐");
  set("t-cached", fmtInt(m.counts.cached));
  set("t-free", fmtInt(m.counts.free));
  set("t-free-u", `${fmtPct((m.counts.free / total) * 100)}`);
  const active = m.reqs.filter((r) => r.blocks.length).length;
  set("t-reqs", fmtInt(active));
  set("t-reqs-u", `대기 ${m.reqs.filter((r) => !r.blocks.length).length}개`);
  document.getElementById("grid-hint").textContent =
    `${s.model} · 블록 ${fmtInt(total)}개 · 1칸 = ${s.block_size} 토큰` + (s.kv_cache_groups > 1 ? ` · KV cache 그룹 ${s.kv_cache_groups}개 중 0번` : "");
}

/* ---------- selection ---------- */
const grid = new BlockGrid(document.getElementById("grid"));
let model = null;

function selectRequest(id) {
  grid.selected = grid.selected === id ? null : id;
  if (model) render(model);
}
document.getElementById("reqs").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-id]");
  if (tr) selectRequest(tr.dataset.id);
});
document.getElementById("bt").addEventListener("mousemove", (e) => {
  const chip = e.target.closest(".bt-chip");
  const pid = chip ? +chip.dataset.pid : -1;
  if (pid !== grid.hoverBlock) { grid.hoverBlock = pid; grid.draw(); }
});
document.getElementById("bt").addEventListener("mouseleave", () => { grid.hoverBlock = -1; grid.draw(); });
document.getElementById("grid-legend").innerHTML = legendHTML(STATES);

function render(m) {
  renderTiles(m);
  grid.setModel(m);
  renderRequests(m);
  renderBlockTable(m);
  renderCow(m);
  renderCompare(m);
}

/* ---------- server list (Prometheus) + polling ---------- */
const select = document.getElementById("server");
const status = document.getElementById("status");
const statusText = document.getElementById("status-text");
let server = new URLSearchParams(location.hash.slice(1)).get("server") || "";
let exporters = {}; // server name -> exporter host:port
let optionsKey = "";
let paused = false;
let generation = 0;

async function refreshServers() {
  const res = await fetch("/api/v1/query?" + new URLSearchParams({ query: 'up{job="gpu", server!=""}' }));
  if (!res.ok) throw new Error(`Prometheus ${res.status}`);
  const body = await res.json();
  const list = body.data.result.map((r) => ({ name: r.metric.server, addr: r.metric.instance, up: r.value[1] === "1" }))
    .sort((a, b) => a.name.localeCompare(b.name));
  exporters = Object.fromEntries(list.map((s) => [s.name, s.addr]));
  const key = JSON.stringify(list) + server;
  if (key === optionsKey) return;
  optionsKey = key;
  select.replaceChildren(new Option("서버 선택…", ""),
    ...list.map((s) => new Option(`${s.name} (exporter ${s.addr})${s.up ? "" : " — 응답 없음"}`, s.name)));
  if (server && !exporters[server]) select.append(new Option(`${server} — 목록에 없음`, server));
  select.value = server;
}

async function poll() {
  const my = generation;
  document.getElementById("pick").hidden = !!server;
  if (!server) { document.getElementById("view").hidden = true; document.getElementById("nodata").hidden = true; return; }
  const addr = exporters[server];
  if (!addr) throw new Error("exporter 주소를 모릅니다");
  const res = await fetch(`/blocks/${addr}`, { cache: "no-store" });
  if (my !== generation) return;
  const nodata = document.getElementById("nodata");
  if (!res.ok) {
    let msg = `exporter ${addr} 응답 ${res.status}`;
    try { msg = (await res.json()).error || msg; } catch { /* not JSON */ }
    nodata.innerHTML = `블록 스냅샷이 없습니다: ${esc(msg)}<br>serving 이미지를 다시 빌드했는지(<code>docker compose up -d --build serving</code>), vLLM 로그에 <code>kvmon_blocks</code> 줄이 있는지 확인하세요.`;
    nodata.hidden = false;
    document.getElementById("view").hidden = true;
    return "nodata";
  }
  const snap = await res.json();
  if (my !== generation) return;
  nodata.hidden = true;
  document.getElementById("view").hidden = false;
  if (!model || snap.seq !== model.snap.seq || snap.ts !== model.snap.ts) {
    model = buildModel(snap);
    render(model);
  }
  return snap;
}

async function tick() {
  if (paused) return;
  try {
    await refreshServers();
    const snap = await poll();
    status.className = "status ok";
    if (snap && snap !== "nodata") {
      const age = Date.now() / 1000 - snap.ts;
      statusText.textContent = `스냅샷 #${snap.seq} · ${fmtTime(snap.ts)}` + (age > 3 ? ` (${Math.round(age)}초 전, 엔진 유휴)` : "");
    } else if (!snap) statusText.textContent = "서버를 고르세요";
    else { status.className = "status err"; statusText.textContent = "스냅샷 없음"; }
  } catch (err) {
    status.className = "status err";
    statusText.textContent = `연결 실패 (${err.message})`;
  } finally {
    setTimeout(tick, POLL_MS);
  }
}

select.addEventListener("change", () => {
  server = select.value;
  generation++;
  model = null;
  grid.selected = null;
  history.replaceState(null, "", server ? `#server=${encodeURIComponent(server)}` : location.pathname);
  syncDashLink();
});

const pauseBtn = document.getElementById("pause");
pauseBtn.addEventListener("click", () => {
  paused = !paused;
  pauseBtn.textContent = paused ? "다시 시작" : "일시정지";
  pauseBtn.setAttribute("aria-pressed", paused);
  pauseBtn.classList.toggle("on", paused);
  if (paused) { status.className = "status"; statusText.textContent = "일시정지됨"; } else tick();
});

function syncDashLink() {
  document.getElementById("to-dash").href = "index.html" + (server ? `#server=${encodeURIComponent(server)}` : "");
}
syncDashLink();
window.addEventListener("resize", () => grid.draw());
tick();
