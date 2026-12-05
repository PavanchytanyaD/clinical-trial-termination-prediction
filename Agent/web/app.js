"use strict";

// ---------- small helpers ----------
const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => (x == null || isNaN(x) ? "n/a" : `${(x * 100).toFixed(d)}%`);
const ctgov = (id) => `https://clinicaltrials.gov/study/${id}`;
const nice = (s) => String(s || "").replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
const phaseText = (p) => (!p || p === "NA" ? "No phase" : String(p).replace("EARLY_PHASE1", "Early phase 1").replace(/PHASE/g, "Phase ").replace("/", " / "));
const BAND = { low: "Low risk", moderate: "Moderate risk", high: "High risk" };
const STEP_ORDER = ["load_trial", "score_trial", "retrieve", "group_reasons", "compare_design", "write_report", "review_draft", "check_citations", "render_report"];
const STEP_TEXT = {
  load_trial: "Reading the trial design", score_trial: "Scoring the stop risk",
  retrieve: "Finding similar past trials", group_reasons: "Grouping their stop reasons",
  compare_design: "Comparing the designs", write_report: "Writing the explanation",
  review_draft: "Checking it against the evidence", check_citations: "Checking every citation",
  render_report: "Finishing the report",
};

const state = { meta: null, trials: [], selected: null, running: null };
const storage = {
  get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* private mode */ } },
};

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw Object.assign(new Error(`${r.status}`), { status: r.status });
  return r.json();
}

// ---------- top bar and intro ----------
async function loadMeta() {
  try {
    state.meta = await getJSON("/api/meta");
  } catch { state.meta = null; }
  const m = state.meta;
  if (!m) return;
  $("#barMeta").innerHTML = `
    <span><span class="dot${m.llm === "on" ? "" : " off"}"></span>Writer <b>${m.llm === "on" ? "on" : "off"}</b></span>
    <span>Data version <b class="mono">${esc(m.data_version)}</b></span>
    <span>Model <b class="mono">${esc(m.model?.name || "")}</b></span>
    <span>Index <b>${(m.index_trials || 0).toLocaleString()}</b> past trials</span>`;
}

function showIntro() {
  const doc = $("#doc");
  doc.replaceChildren($("#tpl-empty").content.cloneNode(true));
  const m = state.meta, ev = m?.evaluation;
  const cells = [];
  if (m?.model?.test_metrics?.roc_auc) cells.push([m.model.test_metrics.roc_auc.toFixed(3), "Model ROC-AUC, held-out test"]);
  if (m?.model?.test_metrics?.pr_auc) cells.push([m.model.test_metrics.pr_auc.toFixed(3), "Model PR-AUC (random 0.185)"]);
  if (ev?.citation_validity != null) cells.push([pct(ev.citation_validity), "Citations valid (target 98%)"]);
  if (ev?.reason_match != null) cells.push([pct(ev.reason_match), "Reason match (target 70%)"]);
  $("#numbers", doc).innerHTML = cells.map(([b, s]) => `<div class="num"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join("");
}

// ---------- trial list ----------
let searchTimer;
async function loadTrials(q = "") {
  try {
    const data = await getJSON(`/api/trials?limit=120&q=${encodeURIComponent(q)}`);
    state.trials = data.trials;
    $("#count").textContent = q
      ? `${data.total.toLocaleString()} match${data.total === 1 ? "" : "es"}`
      : `${data.total.toLocaleString()} held-out trials · newest registrations first`;
    renderList();
  } catch {
    $("#count").textContent = "Could not load trials";
  }
}

function renderList() {
  $("#trials").innerHTML = state.trials.map((t) => `
    <li><button class="trial" role="option" data-id="${esc(t.nct_id)}" aria-selected="${t.nct_id === state.selected}">
      <span class="trial-top"><span class="trial-id">${esc(t.nct_id)}</span>${t.saved ? '<span class="ready">Report ready</span>' : ""}</span>
      <span class="trial-title">${esc(t.title)}</span>
      <span class="trial-sub">${esc(phaseText(t.phase))}${t.sponsor ? " · " + esc(t.sponsor) : ""}</span>
    </button></li>`).join("");
}

$("#trials").addEventListener("click", (e) => {
  const b = e.target.closest(".trial");
  if (b) open(b.dataset.id);
});
$("#q").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadTrials(e.target.value), 220);
});

// ---------- open a trial ----------
async function open(id, { push = true } = {}) {
  if (state.running) state.running.abort();
  state.selected = id;
  renderList();
  if (push && location.hash !== `#${id}`) history.pushState(null, "", `#${id}`);
  const doc = $("#doc");
  doc.scrollTop = 0;
  try {
    const rep = await getJSON(`/api/report/${id}`);
    renderReport(rep);
  } catch (e) {
    if (e.status === 404) renderAsk(id);
    else doc.innerHTML = `<div class="run"><p class="notice">Could not load ${esc(id)}.</p></div>`;
  }
}

function trialFromList(id) { return state.trials.find((t) => t.nct_id === id) || { nct_id: id, title: "" }; }

function renderAsk(id, message) {
  const t = trialFromList(id);
  const needCode = state.meta?.passcode_required;
  $("#doc").innerHTML = `
    <div class="run">
      <p class="eyebrow mono">${esc(id)}</p>
      <h1>${esc(t.title || id)}</h1>
      <p class="lede">No report has been written for this trial yet. Writing one takes about a minute: the agent scores the trial, retrieves similar past trials and has Claude explain the likely reasons, then checks every citation.</p>
      ${message ? `<p class="notice">${esc(message)}</p>` : ""}
      ${needCode ? `<label class="sr-only" for="code">Access code</label>
      <div class="code-row"><input id="code" type="password" placeholder="Access code" value="${esc(storage.get("code") || "")}"><button class="btn primary" id="go">Write report</button></div>
      <p class="fine">Writing new reports uses the team's Claude account, so it needs the demo access code. Reports already written are open to everyone.</p>`
      : `<div class="actions"><button class="btn primary" id="go">Write report</button></div>`}
    </div>`;
  $("#go").addEventListener("click", () => {
    const code = $("#code")?.value || "";
    if (needCode) storage.set("code", code);
    run(id, code);
  });
}

// ---------- run the agent, streamed ----------
async function run(id, code) {
  const ctrl = new AbortController();
  state.running = ctrl;
  const t = trialFromList(id);
  const done = new Set();
  let current = "load_trial", early = null, declined = false;
  const started = Date.now();
  const doc = $("#doc");
  const draw = () => {
    const order = declined ? ["load_trial", "score_trial", "retrieve", "group_reasons", "compare_design", "render_report"] : STEP_ORDER;
    doc.innerHTML = `
      <div class="run">
        <p class="eyebrow mono">${esc(id)}</p>
        <h1>${esc(t.title || id)}</h1>
        <ol class="steps">${order.map((s) => `<li class="${done.has(s) ? "done" : s === current ? "now" : ""}"><span class="mark"></span>${esc(STEP_TEXT[s])}</li>`).join("")}</ol>
        ${early ? `<div class="early"><b>${pct(early.probability)}</b><span>${esc(BAND[early.band] || "")} · the model's score, before the explanation</span></div>` : ""}
        <p class="elapsed" id="elapsed"></p>
      </div>`;
  };
  draw();
  const tick = setInterval(() => { const el = $("#elapsed"); if (el) el.textContent = `${Math.round((Date.now() - started) / 1000)} s`; }, 500);
  try {
    const r = await fetch("/api/explain/stream", {
      method: "POST", signal: ctrl.signal,
      headers: { "Content-Type": "application/json", ...(code ? { "X-Access-Code": code } : {}) },
      body: JSON.stringify({ nct_id: id }),
    });
    if (r.status === 401) { renderAsk(id, "That access code is not right."); return; }
    if (!r.ok) { renderAsk(id, `The service answered ${r.status}.`); return; }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1];
        const data = JSON.parse((block.match(/^data: (.*)$/m) || [, "{}"])[1]);
        if (ev === "step") {
          if (data.node === "decline") declined = true;
          const key = data.node === "code_writer" ? "write_report" : data.node === "repair" ? "check_citations" : data.node;
          done.add(key);
          if (data.score) early = data.score;
          const order = declined ? ["load_trial", "score_trial", "retrieve", "group_reasons", "compare_design", "render_report"] : STEP_ORDER;
          current = order.find((s) => !done.has(s)) || "";
          draw();
        } else if (ev === "report") {
          renderReport(data);
          const row = state.trials.find((x) => x.nct_id === id);
          if (row) { row.saved = true; renderList(); }
          return;
        } else if (ev === "error") {
          renderAsk(id, data.detail);
          return;
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") renderAsk(id, "The connection dropped before the report was finished.");
  } finally {
    clearInterval(tick);
    if (state.running === ctrl) state.running = null;
  }
}

// ---------- the report ----------
function scale(s, sim) {
  const p = Math.max(0, Math.min(1, s.probability || 0));
  const avg = sim?.index_stop_rate;
  return `<div class="scale" role="img" aria-label="Risk ${pct(p)} on a 0 to 100% scale">
      <div class="ends"><span>0%</span><span>100%</span></div>
      <div class="fill ${esc(s.band)}" style="width:${(p * 100).toFixed(1)}%"></div>
      ${avg != null ? `<div class="tick" style="left:${(avg * 100).toFixed(1)}%"><span>average past trial ${pct(avg)}</span></div>` : ""}
    </div>`;
}

function drivers(d) {
  const all = [...(d?.up || []), ...(d?.down || [])].map((x) => Math.abs(x.contribution));
  const max = Math.max(...all, 1e-9);
  const rows = (list, cls) => list.length
    ? list.map((x) => `<div class="drv ${cls}"><span>${esc(String(x.element || "").replace(/^\w/, (c) => c.toUpperCase()))}</span><i style="width:${Math.max(6, (Math.abs(x.contribution) / max) * 70)}px"></i></div>`).join("")
    : '<p class="none">Nothing notable</p>';
  return `<div class="drivers">
      <div><h4>Raises the score</h4>${rows(d?.up || [], "up")}</div>
      <div><h4>Lowers the score</h4>${rows(d?.down || [], "down")}</div>
    </div>`;
}

function renderReport(r) {
  const s = r.score || {}, sim = r.similar || {}, cc = r.citation_check || {};
  const themeShare = Object.fromEntries((r.themes || []).map((t) => [t.theme, t]));
  const facts = [
    ["Phase", phaseText(r.phase)], ["Sponsor", r.lead_sponsor || nice(r.sponsor_class)],
    ["Conditions", r.conditions || "Not listed"], ["Registered", r.registered], ["Planned start", r.planned_start],
  ].filter(([, v]) => v);

  const reasons = (r.likely_reasons || []).map((x) => {
    const sh = themeShare[x.theme];
    return `<li class="reason"><div>
        <h3>${esc(x.label || nice(x.theme))}</h3>
        ${sh ? `<p class="share">${pct(sh.share_similar)} of similar stopped trials · ${pct(sh.share_all_stopped)} of all stopped trials</p>` : ""}
        <p>${esc(x.explanation)}</p>
        ${(x.citations || []).length ? `<ul class="cites">${x.citations.map((c) => `<li><a class="mono" href="${ctgov(c.nct_id)}" target="_blank" rel="noopener">${esc(c.nct_id)}</a><q>${esc(c.quote)}</q></li>`).join("")}</ul>` : ""}
      </div></li>`;
  }).join("");

  const factors = (r.risk_factors || []).map((f) => `<li><b>${esc(f.factor)}</b><span>${esc(f.explanation)}</span></li>`).join("");
  const sugg = (r.design_suggestions || []).map((x) => `<li>${esc(x)}</li>`).join("");
  const ev = (r.evidence || []).slice(0, 10).map((e) => `<tr>
      <td><a class="mono" href="${ctgov(e.nct_id)}" target="_blank" rel="noopener">${esc(e.nct_id)}</a></td>
      <td>${esc(e.brief_title)}<div class="st">${esc(nice(e.overall_status))} · ${esc(phaseText(e.phase))}</div></td>
      <td>${esc(e.why_stopped)}</td>
      <td class="sim">${e.similarity != null ? Number(e.similarity).toFixed(2) : ""}</td></tr>`).join("");

  $("#doc").innerHTML = `
    <article class="doc">
      <header class="doc-head">
        <div class="doc-id">${esc(r.nct_id)} <a href="${ctgov(r.nct_id)}" target="_blank" rel="noopener">ClinicalTrials.gov record</a></div>
        <h1>${esc(r.title)}</h1>
        <dl class="facts">${facts.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
      </header>

      <section class="risk" aria-label="Risk score">
        <div class="risk-num">
          <span class="label">Probability of stopping early</span>
          <span class="pct">${pct(s.probability)}</span>
          <span class="band ${esc(s.band)}">${esc(BAND[s.band] || s.band || "")}</span>
        </div>
        <div>
          ${scale(s, sim)}
          <div class="risk-lines">
            <div><span>Flagged by the model</span>${s.flagged ? "Yes" : "No"} (score ${Number(s.raw_score ?? 0).toFixed(2)}, threshold ${Number(s.threshold ?? 0.5).toFixed(2)})</div>
            <div><span>Stopped among the ${esc(sim.pool_size ?? "")} most similar past trials</span>${pct(sim.pool_stop_rate)}</div>
          </div>
          ${drivers(s.drivers)}
        </div>
      </section>

      ${r.declined
        ? `<p class="notice">${esc(r.decline_reason || "There is too little close evidence among past trials to explain this score.")} The score above still stands.</p>`
        : `<p class="summary">${esc(r.summary)}</p>`}

      ${reasons ? `<section class="section"><h2>Likely reasons, most likely first</h2><ol class="reasons">${reasons}</ol></section>` : ""}
      ${factors ? `<section class="section"><h2>Design differences that matter</h2><ul class="factors">${factors}</ul></section>` : ""}
      ${sugg ? `<section class="section"><h2>What to look at before launch</h2><ul class="sugg">${sugg}</ul></section>` : ""}
      ${ev ? `<section class="section"><h2>Closest past trials that stopped</h2><div class="table-wrap"><table class="ev">
          <thead><tr><th>Trial</th><th>Title</th><th>Recorded reason</th><th>Similarity</th></tr></thead><tbody>${ev}</tbody></table></div></section>` : ""}

      <div class="checks">
        ${r.declined ? "" : `<span>Citations <b class="${cc.ok ? "ok" : ""}">${esc(cc.n_valid ?? 0)}/${esc(cc.n_citations ?? 0)} valid</b></span>`}
        ${r.reviewed ? "<span>Reviewed against the evidence <b>yes</b></span>" : ""}
        <span>Writer <b class="mono">${esc(r.writer || "none")}</b></span>
        <span>Model <b class="mono">${esc(s.model || "")}</b></span>
        <span>Data version <b class="mono">${esc(r.data_version || "")}</b></span>
      </div>

      <div class="outcome" id="outcome">
        <p class="result">The trial's real outcome is hidden while you read the report.</p>
        <button class="btn" id="reveal">Show what happened</button>
      </div>
    </article>`;

  $("#reveal").addEventListener("click", async () => {
    const box = $("#outcome");
    try {
      const o = await getJSON(`/api/outcome/${r.nct_id}`);
      const stopped = ["TERMINATED", "WITHDRAWN", "SUSPENDED"].includes(o.overall_status);
      box.innerHTML = `<p class="result"><b>${esc(nice(o.overall_status || "unknown"))}</b>${stopped && o.why_stopped ? `: <q>${esc(o.why_stopped)}</q>` : stopped ? "" : ", it ran to completion."}</p>`;
    } catch { box.innerHTML = '<p class="result">Could not load the outcome.</p>'; }
  });
}

// ---------- start ----------
window.addEventListener("popstate", () => {
  const id = location.hash.slice(1);
  if (/^NCT\d{8}$/.test(id)) open(id, { push: false }); else { state.selected = null; renderList(); showIntro(); }
});

(async function start() {
  await loadMeta();
  await loadTrials();
  const id = location.hash.slice(1);
  if (/^NCT\d{8}$/.test(id)) open(id, { push: false }); else showIntro();
})();
