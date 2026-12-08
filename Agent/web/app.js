"use strict";

// The app (served only to signed-in visitors). A trial's analysis opens in a
// pop-up (the <dialog id="trial">); the address hash holds the trial shown,
// so #NCT04209790 opens it and closing the pop-up clears it.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => el.querySelectorAll(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null || isNaN(x) ? "n/a" : `${Math.round(x * 100)}%`);
const ctgov = (id) => `https://clinicaltrials.gov/study/${id}`;
const cap = (s) => String(s || "").replace(/^\w/, (c) => c.toUpperCase());
const words = (s) => cap(String(s || "").replace(/_/g, " ").toLowerCase());
const phase = (p) => (!p || p === "NA" || p === "UNKNOWN" ? "No phase" : String(p).replace("EARLY_PHASE1", "Early phase 1").replace(/PHASE(\d)/g, "Phase $1").replace("/", " / "));
const NCT = /^NCT\d{8}$/;
// a trial typed in on the page (draft.js); currentDraft = {id, draft, result}
const isDraftId = (id) => /^DRAFT[0-9A-F]{8}$/.test(String(id || ""));
let currentDraft = null;
const OPEN_LABEL = { RECRUITING: "Recruiting", NOT_YET_RECRUITING: "Not yet recruiting", ENROLLING_BY_INVITATION: "Enrolling by invitation", AVAILABLE: "Available" };

// Trials with a saved analysis worth opening first.
const EXAMPLES = [
  ["NCT04209790", "Neoadjuvant chemoradiation for resectable glioblastoma", "Phase 2"],
  ["NCT04199754", "Contrast-enhanced cone beam CT in radiotherapy", "Early phase 1"],
  ["NCT04169360", "ANS-6637 for drug craving in opioid use disorder", "Phase 2"],
  ["NCT04197219", "Pembrolizumab with axitinib in recurrent endometrial cancer", "Phase 2"],
  ["NCT04186377", "S26E for diabetic foot ulcer healing", "Phase 2"],
  ["NCT04195321", "Norepinephrine versus phenylephrine for spinal anesthesia hypotension", "Phase 4"],
  ["NCT04144426", "Meal schedule effects on circadian energy balance", "No phase"],
];

const STEPS = [
  ["load_trial", "Reading the trial registration"],
  ["score_trial", "Estimating the risk"],
  ["retrieve", "Finding similar past trials"],
  ["group_reasons", "Reading why the stopped ones stopped"],
  ["compare_design", "Comparing the designs"],
  ["write_report", "Writing the explanation"],
  ["review_draft", "Checking it against the evidence"],
  ["check_citations", "Checking every citation"],
];

let meta = null, running = null, accessCode = "";
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

// Replay mode: watching the agent replays a saved run instead of calling
// Claude. On by default, so a demo costs no Claude credits.
let replayOn = (() => { try { const v = localStorage.getItem("ts-replay"); return v === null ? true : v === "1"; } catch { return true; } })();

// A request whose session has ended goes back to the sign-in page.
const toSignIn = () => { location.href = `/signin?next=${encodeURIComponent(location.pathname + location.hash)}`; };
async function getJSON(url) {
  const r = await fetch(url, { credentials: "same-origin" });
  if (r.status === 401) { toSignIn(); throw Object.assign(new Error("401"), { status: 401 }); }
  if (!r.ok) {
    let detail = "";
    try { detail = (await r.json()).detail; } catch { /* no body */ }
    throw Object.assign(new Error(String(r.status)), { status: r.status, detail });
  }
  return r.json();
}

// ---------- the pop-up ----------
const dialog = $("#trial");
const out = $("#out");
let opener = null;

function openModal(id, label) {
  dialog.dataset.id = id;
  $("#trialTitle").textContent = label || id;
  $("#trialLink").href = ctgov(id);
  $("#trialLink").hidden = isDraftId(id);
  if (!dialog.open) {
    opener = document.activeElement;
    dialog.showModal();
    document.body.classList.add("modal-open");
    $("#trialClose").focus();
  }
}
function closeModal() {
  if (running) { running.abort(); running = null; }
  if (dialog.open) dialog.close();
}
dialog.addEventListener("close", () => {
  document.body.classList.remove("modal-open");
  if (running) { running.abort(); running = null; }
  if (NCT.test(location.hash.slice(1).toUpperCase()))
    history.replaceState(null, "", location.pathname + location.search);
  out.innerHTML = "";
  markExample(null);
  if (opener && opener.isConnected) opener.focus();
});
$("#trialClose").addEventListener("click", closeModal);
// a click on the dimmed backdrop closes it too
dialog.addEventListener("click", (e) => { if (e.target === dialog) closeModal(); });
// keep Tab inside the pop-up
dialog.addEventListener("keydown", (e) => {
  if (e.key !== "Tab") return;
  const items = [...$$('a[href], button:not([disabled]), input, select, textarea, [tabindex]:not([tabindex="-1"])', dialog)]
    .filter((el) => el.offsetParent !== null);
  if (!items.length) return;
  const first = items[0], last = items[items.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});
const toTop = () => { $(".modal-body", dialog).scrollTop = 0; };

// The hash holds the trial being shown; section links (#how...) only scroll.
window.addEventListener("hashchange", route);
function route() {
  const id = location.hash.slice(1).toUpperCase();
  if (NCT.test(id)) show(id);
  else if (dialog.open && !id) closeModal();
}
const openTrial = (id) => {
  if (location.hash.slice(1).toUpperCase() === id) show(id);
  else location.hash = id;
};

// ---------- the page frame ----------
function renderExamples() {
  $("#exampleList").innerHTML = EXAMPLES.map(([id, t, p]) =>
    `<li><a href="#${id}" data-id="${id}"><span class="ex-id"><b>${id}</b>, ${esc(p)}</span><span class="ex-t">${esc(t)}</span></a></li>`).join("");
}
function markExample(id) {
  $$("#exampleList a, #blist a").forEach((a) => a.classList.toggle("on", a.dataset.id === id));
}

async function loadMeta() {
  try { meta = await getJSON("/api/meta"); } catch { meta = null; }
  if (!meta) return;
  const tm = meta.model?.test_metrics || {}, ev = meta.evaluation || {};
  const vals = {
    index_trials: meta.index_trials && meta.index_trials.toLocaleString(),
    pr_auc: tm.pr_auc != null && tm.pr_auc.toFixed(3),
    roc_auc: tm.roc_auc != null && tm.roc_auc.toFixed(3),
    model_version: meta.model_version,
    citation_validity: ev.citation_validity != null && pct(ev.citation_validity),
    grounding: ev.grounding != null && pct(ev.grounding),
    reason_match: ev.reason_match != null && pct(ev.reason_match),
  };
  $$("[data-meta]").forEach((el) => { const v = vals[el.dataset.meta]; if (v) el.textContent = v; });
  const model = [meta.model?.name, meta.model_version && `registry version ${meta.model_version}`].filter(Boolean).join(", ");
  $("#foot").textContent = `Serving model ${model || "champion"}, with ${(meta.index_trials || 0).toLocaleString()} past trials indexed.`;
}

function hint(text, err = false) {
  const h = $("#hint");
  h.textContent = text;
  h.classList.toggle("err", err);
}
const DEFAULT_HINT = $("#hint").textContent;
$("#form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = $("#nct").value.trim().toUpperCase();
  if (!NCT.test(id)) { hint("An NCT number looks like NCT04209790: NCT and eight digits.", true); return; }
  hint(DEFAULT_HINT);
  openTrial(id);
});
$("#nct").addEventListener("input", () => hint(DEFAULT_HINT));

// ---------- one trial ----------
async function show(id) {
  if (running) { running.abort(); running = null; }
  openModal(id);
  markExample(id);
  out.innerHTML = `<div class="card"><p class="loading">Loading ${esc(id)}…</p></div>`;
  try {
    render(await getJSON(`/api/report/${id}`));
  } catch (e) {
    if (e.status === 404) liveView(id);
    else if (e.status !== 401) out.innerHTML = `<div class="card gate"><p>The service did not answer. Try again in a moment.</p></div>`;
  }
}

// The agent card: replay needs a saved run, a live run needs the code.
function offer(id, message, slot) {
  const box = slot || out;
  const head = `<h3>Full analysis by the agent</h3>`;
  if (replayOn && !message && isDraftId(id)) {
    box.innerHTML = `
      <div class="card gate">${head}
        <p>Saved runs exist only for registered trials with a saved analysis. Switch off <b>Replay saved runs</b> to have the agent analyze your trial live (about a minute, needs the team's access code).</p></div>`;
    return;
  }
  if (replayOn && !message) {
    box.innerHTML = `
      <div class="card gate">${head}
        <p>No saved run exists for this trial, so there is nothing to replay. Switch off <b>Replay saved runs</b> to have the agent analyze it live (about a minute, needs the team's access code).</p></div>`;
    return;
  }
  const needCode = meta?.passcode_required;
  box.innerHTML = `
    <div class="card gate">
      ${head}
      <p class="gate-msg">${message ? esc(message) : "The agent writes a new analysis with Claude, citing similar past trials (about a minute)."}</p>
      <form id="gate">${needCode ? `<label class="sr-only" for="code">Access code</label>
        <input id="code" type="password" placeholder="Access code" autocomplete="off">` : ""}
        <button type="submit" class="btn btn-primary">Run the agent</button></form>
      ${needCode ? `<p class="hint">Live runs use the team's Claude account, so they need the team's access code. Without it, use <b>Replay saved runs</b> on trials with a saved analysis.</p>` : ""}
    </div>`;
  $("#gate", box).addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("#code", box)?.value.trim() || "";
    if (needCode && !code) {
      const m = $(".gate-msg", box);
      m.textContent = "Live runs need the team's access code. Enter it, or switch Replay saved runs on and open a trial with a saved analysis.";
      m.classList.add("err");
      $("#code", box).focus();
      return;
    }
    accessCode = code;
    write(id, code);
  });
}

// The agent's steps as it works through them (live or replayed).
function progress(id, steps, done, early, mode) {
  const next = steps.find(([k]) => !done.has(k));
  out.innerHTML = `
    <div class="card"><div class="ph"><h3>The agent is working on <span class="nct">${esc(id)}</span></h3><span class="mode ${mode}">${mode === "replay" ? "Replay of a saved run" : "Live run"}</span></div>
    <ul class="steps">${steps.map(([k, t]) => `<li class="${done.has(k) ? "done" : next && next[0] === k ? "now" : ""}">${esc(t)}</li>`).join("")}</ul>
    ${early ? `<p class="early">Model estimate so far: <b>${pct(early.probability)}</b> chance of stopping early. The explanation follows.</p>` : ""}</div>`;
}

const PACE = { load_trial: 600, score_trial: 900, retrieve: 1200, group_reasons: 900, compare_design: 900, write_report: 3400, review_draft: 2200, check_citations: 1000 };
async function replay(r) {
  if (running) running.abort();
  const ctrl = new AbortController();
  running = ctrl;
  const steps = r.declined ? STEPS.slice(0, 5) : STEPS;
  const done = new Set();
  let early = null;
  toTop();
  for (const [k] of steps) {
    progress(r.nct_id, steps, done, early, "replay");
    await sleep(PACE[k] || 800);
    if (ctrl.signal.aborted) return;
    done.add(k);
    if (k === "score_trial") early = r.score;
  }
  progress(r.nct_id, steps, done, early, "replay");
  await sleep(500);
  if (ctrl.signal.aborted) return;
  running = null;
  render(r, { replayed: true });
}

// The button on a report: replay it, or run the agent live again.
function watch(r) {
  if (replayOn) return replay(r);
  if (meta?.passcode_required && !accessCode) {
    out.insertAdjacentHTML("afterbegin", `<div id="gateSlot"></div>`);
    offer(r.nct_id, "Run the agent live on this trial. It writes a new analysis with Claude (about a minute).", $("#gateSlot"));
    toTop();
    return;
  }
  write(r.nct_id, accessCode);
}

// A failed live run goes back to the trial, with the message.
const back = (id, msg) => (isDraftId(id) && currentDraft ? renderDraft(currentDraft.result, msg) : liveView(id, msg));

async function write(id, code) {
  const ctrl = new AbortController();
  running = ctrl;
  const done = new Set();
  let early = null, declined = false;
  const draw = () => progress(id, declined ? STEPS.slice(0, 5) : STEPS, done, early, "live");
  draw();
  toTop();
  try {
    const r = await fetch("/api/explain/stream", {
      method: "POST", signal: ctrl.signal, credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(code ? { "X-Access-Code": code } : {}) },
      body: JSON.stringify(isDraftId(id) ? { nct_id: id, draft: currentDraft?.draft } : { nct_id: id }),
    });
    if (r.status === 401) { accessCode = ""; return back(id, "That access code is not right."); }
    if (r.status === 404) return back(id, `ClinicalTrials.gov has no study ${id}.`);
    if (!r.ok) return back(id, `The service answered ${r.status}. Try again in a moment.`);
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
          done.add({ code_writer: "write_report", repair: "check_citations" }[data.node] || data.node);
          if (data.score) early = data.score;
          draw();
        } else if (ev === "report") { render(data); return; }
        else if (ev === "error") { back(id, data.detail); return; }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") back(id, "The connection dropped before the analysis was finished.");
  } finally {
    if (running === ctrl) running = null;
  }
}

// ---------- the report ----------
function riskCard(p, band, avg, extra = "") {
  return `<div class="card risk">${extra}
      <div class="risk-num">${Math.round(p * 100) < 1 ? "&lt;1" : Math.round(p * 100)}<small>%</small></div>
      <div class="risk-side">
        <p class="risk-what">chance this trial stops early</p>
        <span class="band ${band}">${cap(band)} risk</span>
      </div>
      <div class="meter" role="img" aria-label="${pct(p)} on a scale from 0 to 100%"><i style="width:${(p * 100).toFixed(1)}%"></i>${avg != null ? `<s style="left:${(avg * 100).toFixed(1)}%" title="Average trial: ${pct(avg)}"></s>` : ""}</div>
      <div class="meter-key"><span>0%</span>${avg != null ? `<span class="avg">Average trial: ${pct(avg)}</span>` : ""}<span>100%</span></div>
    </div>`;
}
const bandOf = (b) => (["low", "moderate", "high"].includes(b) ? b : "moderate");

function render(r, opts = {}) {
  const s = r.score || {}, sim = r.similar || {}, cc = r.citation_check || {};
  const share = Object.fromEntries((r.themes || []).map((t) => [t.theme, t]));
  const facts = [phase(r.phase), r.lead_sponsor || words(r.sponsor_class), r.conditions, r.registered && `Registered ${r.registered}`].filter(Boolean);
  const p = Math.max(0, Math.min(1, s.probability || 0));
  const up = (s.drivers?.up || []).map((d) => d.element).slice(0, 4);
  const down = (s.drivers?.down || []).map((d) => d.element).slice(0, 3);
  const nThemes = (r.themes || []).length;

  const did = [
    "Read the trial registration",
    `Scored it with the champion model`,
    `Found the ${esc(sim.pool_size ?? 100)} most similar past trials`,
    nThemes ? `Grouped their recorded stop reasons into ${nThemes} themes` : "Read their recorded stop reasons",
    r.declined ? "Found too little close evidence to explain, so it did not guess"
      : `Wrote the explanation${r.reviewed ? " and reviewed it against the evidence" : ""}`,
    !r.declined && cc.n_citations != null ? `Checked ${cc.n_valid ?? 0} of ${cc.n_citations} citations against the registry` : null,
  ].filter(Boolean);

  const reasons = (r.likely_reasons || []).map((x) => {
    const sh = share[x.theme];
    return `<li><div class="head"><b>${esc(x.label || words(x.theme))}</b>${sh ? `<span class="sh">${pct(sh.share_similar)} of similar stopped trials</span>` : ""}</div>
      <p>${esc(x.explanation)}</p>
      ${(x.citations || []).length ? `<div class="chips">${x.citations.map((c) => `<span class="chip"><a href="${ctgov(c.nct_id)}" target="_blank" rel="noopener" title="Open ${esc(c.nct_id)} on ClinicalTrials.gov">${esc(c.nct_id)}</a><q title="${esc(c.quote)}">${esc(c.quote)}</q></span>`).join("")}</div>` : ""}</li>`;
  }).join("");
  const factors = (r.risk_factors || []).map((f) => `<li><b>${esc(f.factor)}</b>${esc(f.explanation)}</li>`).join("");
  const sugg = (r.design_suggestions || []).map((x) => `<li>${esc(x)}</li>`).join("");
  const ev = (r.evidence || []).slice(0, 8).map((e) => {
    const sv = e.similarity != null ? Number(e.similarity) : null;
    return `<tr>
      <td><a href="${ctgov(e.nct_id)}" target="_blank" rel="noopener">${esc(e.nct_id)}</a></td>
      <td>${esc(e.why_stopped)}<span class="sub">${esc(e.brief_title)}</span></td>
      <td>${sv != null ? `<span class="sim" aria-hidden="true"><i style="width:${Math.max(0, Math.min(1, sv)) * 100}%"></i></span>${sv.toFixed(2)}` : ""}</td></tr>`;
  }).join("");

  out.innerHTML = `
    <div class="card t-head">
      <h3 class="t-title">${esc(r.title)}</h3>
      <ul class="t-facts">${facts.map((f) => `<li title="${esc(f)}">${esc(f)}</li>`).join("")}</ul>
    </div>

    ${riskCard(p, bandOf(s.band), sim.index_stop_rate)}

    <div class="card">
      <div class="ph"><h3>What the agent did</h3><button type="button" class="btn btn-quiet btn-sm" id="watch">
        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 1.5v9l8-4.5z" fill="currentColor"/></svg>Watch the agent work</button></div>
      <ul class="steps">${did.map((d) => `<li class="done">${d}</li>`).join("")}</ul>
      ${opts.replayed ? `<p class="replayed">Replayed from the saved run${r.generated_at ? ` of ${esc(String(r.generated_at).slice(0, 10))}` : ""}. No Claude call was made.</p>` : ""}
    </div>

    <div class="card why">
      <h3>Why the model says ${pct(p)}</h3>
      ${r.declined
        ? `<p class="note">${esc(r.decline_reason || "Too few close past trials stopped to explain this estimate with confidence, so the agent does not guess at reasons.")}</p>`
        : `<p class="summary">${esc(r.summary)}</p>`}
      <div class="drivers">
        <div><b>Similar past trials</b>${pct(sim.pool_stop_rate)} of the ${esc(sim.pool_size ?? 100)} most similar stopped early.</div>
        ${up.length ? `<div class="up"><b>Raises the estimate</b>${esc(up.join(", "))}</div>` : ""}
        ${down.length ? `<div class="down"><b>Lowers it</b>${esc(down.join(", "))}</div>` : ""}
      </div>
    </div>

    ${reasons ? `<div class="card sec"><h3>Likely reasons, with evidence</h3><ol class="reasons">${reasons}</ol></div>` : ""}
    ${factors ? `<div class="card sec"><h3>Design differences that matter</h3><ul class="plain">${factors}</ul></div>` : ""}
    ${sugg ? `<div class="card sec"><h3>Worth checking before launch</h3><ul class="plain checks">${sugg}</ul></div>` : ""}
    ${ev ? `<div class="card sec"><h3>Closest past trials that stopped</h3><div class="tbl-wrap"><table class="ev">
      <thead><tr><th scope="col">Trial</th><th scope="col">Recorded reason</th><th scope="col">Similarity</th></tr></thead><tbody>${ev}</tbody></table></div></div>` : ""}

    <div class="card enroll" id="enroll" aria-live="polite"></div>
    ${isDraftId(r.nct_id) ? "" : outcomeCard(r)}`;

  $("#watch").addEventListener("click", () => watch(r));
  $("#watch").title = replayOn ? "Replays the saved run step by step (no Claude call)" : "Runs the agent live with Claude and writes a new analysis";
  if (!isDraftId(r.nct_id)) { wireReveal(r.nct_id); liveLine(r); }
  enrollBox(r.nct_id, r.conditions);
  toTop();
}

const outcomeCard = (r) => `<div class="card outcome">
      <div id="outcome" class="reveal"><p>Made up your mind? See what happened to this trial.</p><button type="button" class="btn btn-primary btn-sm" id="reveal">Reveal the outcome</button></div>
      ${r && r.writer ? `<p class="meta">Written by ${esc(r.writer)}${r.generated_at ? ` on ${esc(String(r.generated_at).slice(0, 10))}` : ""}.</p>` : ""}
    </div>`;

function wireReveal(id) {
  $("#reveal").addEventListener("click", async () => {
    const box = $("#outcome");
    try {
      const o = await getJSON(`/api/outcome/${id}`);
      const s = o.overall_status;
      const stopped = ["TERMINATED", "WITHDRAWN", "SUSPENDED"].includes(s);
      box.className = "revealed";
      box.innerHTML = `<b>${esc(words(s || "Unknown"))}</b>${stopped ? (o.why_stopped ? `. Recorded reason: <q>${esc(o.why_stopped)}</q>` : ".") : s === "COMPLETED" ? ". It ran to completion." : s === "UNKNOWN" ? ": the registry stopped getting updates." : "."}`;
    } catch { box.className = "revealed"; box.textContent = "Could not load the outcome. Try again in a moment."; }
  });
}

// A saved report shows the score saved with it; add the score the serving
// model gives the trial now.
async function liveLine(r) {
  let l = null;
  try { l = await getJSON(`/api/live/${r.nct_id}`); } catch { return; }
  const card = $(".risk", out);
  if (!card || !card.isConnected || dialog.dataset.id !== r.nct_id) return;
  const then = r.score?.probability;
  card.insertAdjacentHTML("beforeend", `<p class="live-now"><span class="live-dot" aria-hidden="true"></span>Live score now: <b>${pct(l.score?.probability)}</b>. The analysis was written with the score at the time${then != null ? ` (${pct(then)})` : ""}.</p>`);
}

// No saved report: the live score and the trial's details, then the agent.
async function liveView(id, message) {
  out.innerHTML = `<div class="card"><p class="loading">Scoring ${esc(id)}…</p></div>`;
  toTop();
  let l;
  try { l = await getJSON(`/api/live/${id}`); }
  catch (e) {
    if (e.status === 401) return;
    out.innerHTML = `<div class="card gate"><p>${e.status === 404
      ? `ClinicalTrials.gov has no study ${esc(id)}. Check the number and try again.`
      : esc(e.detail || "The service did not answer. Try again in a moment.")}</p></div>`;
    return;
  }
  if (dialog.dataset.id !== id || !dialog.open) return;
  const s = l.score || {}, d = l.design || {};
  const p = Math.max(0, Math.min(1, s.probability || 0));
  const facts = [phase(l.phase), l.lead_sponsor || words(l.sponsor_class), l.conditions, l.registered && `Registered ${l.registered}`].filter(Boolean);
  const yn = (v) => (v == null ? null : v ? "Yes" : "No");
  const num = (v) => (v == null ? null : Number(v).toLocaleString());
  const lo = d.min_age_years_missing ? null : d.min_age_years, hi = d.max_age_years_missing ? null : d.max_age_years;
  const age = lo && hi ? `${num(lo)} to ${num(hi)}` : lo ? `${num(lo)} and older` : hi ? `Up to ${num(hi)}` : null;
  const blind = d.masking_missing ? null : d.masking_none ? "None (open label)" : d.n_masked_roles ? `${num(d.n_masked_roles)} roles masked` : "Masked";
  const design = [
    ["Arms", d.n_arms_missing ? null : num(d.n_arms)], ["Randomized", yn(d.allocation_randomized)],
    ["Blinding", blind],
    ["Treatment purpose", yn(d.primary_purpose_treatment)], ["Monitoring committee", yn(d.has_dmc)],
    ["Ages (years)", age], ["Healthy volunteers", yn(d.healthy_volunteers)],
    ["Inclusion / exclusion criteria", d.n_inclusion != null ? `${num(d.n_inclusion)} / ${num(d.n_exclusion)}` : null],
    ["Primary / secondary outcomes", d.n_primary_outcomes != null ? `${num(d.n_primary_outcomes)} / ${num(d.n_secondary_outcomes)}` : null],
    ["Interventions", num(d.n_interventions)],
  ].filter(([, v]) => v != null);
  const when = l.scored_at ? new Date(l.scored_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";

  out.innerHTML = `
    <div class="card t-head">
      <h3 class="t-title">${esc(l.title)}</h3>
      <ul class="t-facts">${facts.map((f) => `<li title="${esc(f)}">${esc(f)}</li>`).join("")}</ul>
    </div>

    ${riskCard(p, bandOf(s.band), l.index_stop_rate, `<p class="live-label"><span class="live-dot" aria-hidden="true"></span>Live score${when ? `, ${esc(when)}` : ""}</p>`)}

    <div class="card sec">
      <h3>The trial</h3>
      ${l.summary ? `<p class="t-sum clamp" id="tsum">${esc(l.summary)}</p><button type="button" class="link-btn" id="tsumMore" hidden>Show the full summary</button>` : ""}
      ${design.length ? `<dl class="design">${design.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>` : ""}
    </div>

    <div id="gateSlot"></div>
    <div class="card enroll" id="enroll" aria-live="polite"></div>
    ${outcomeCard(null)}`;
  const sum = $("#tsum"), more = $("#tsumMore");
  if (sum && sum.scrollHeight > sum.clientHeight + 2) {
    more.hidden = false;
    more.addEventListener("click", () => {
      const clamped = sum.classList.toggle("clamp");
      more.textContent = clamped ? "Show the full summary" : "Show less";
    });
  }
  offer(id, message || null, $("#gateSlot"));
  if (message) $("#gateSlot").scrollIntoView({ block: "center" });
  wireReveal(id);
  enrollBox(id, l.conditions);
}

// ---------- joining a trial ----------
const ICON_PEOPLE = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3.2"/><path d="M3.5 19c.6-3.2 2.8-5 5.5-5s4.9 1.8 5.5 5"/><circle cx="17" cy="9" r="2.4"/><path d="M15.8 14.2c2.3.1 4 1.6 4.6 4.3"/></svg>`;
const ICON_SEARCH = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg>`;
const condList = (s) => String(s || "").split(/\s*;\s*/).map((c) => c.trim()).filter(Boolean).slice(0, 3);

// The join box in the pop-up: open trials point to their contacts; others
// to recruiting trials on the same conditions, listed in the app.
async function enrollBox(id, conditionsText) {
  const slot = $("#enroll");
  if (!slot) return;
  let info = null;
  if (!isDraftId(id)) { try { info = await getJSON(`/api/enrollment/${id}`); } catch { info = null; } }
  if (!slot.isConnected) return;
  const conds = condList(info?.conditions || conditionsText);
  const similar = conds.length ? `<button type="button" class="btn ${info?.recruiting ? "btn-quiet" : "btn-primary"} btn-sm" id="similar">Find similar recruiting trials</button>` : "";
  if (info?.recruiting) {
    slot.className = "card enroll open";
    slot.innerHTML = `<span class="enroll-ico">${ICON_PEOPLE}</span><div>
      <h3>This trial is ${esc((OPEN_LABEL[info.status] || "open").toLowerCase())}</h3>
      <p>Talk to your doctor first, then check the eligibility criteria and the study team's contacts on its ClinicalTrials.gov page. TrialSight cannot enroll you.</p>
      <div class="enroll-act"><a class="btn btn-amber btn-sm" href="${ctgov(id)}#contacts-and-locations" target="_blank" rel="noopener">How to join this trial</a>${similar}</div></div>`;
  } else {
    slot.className = "card enroll";
    slot.innerHTML = `<span class="enroll-ico">${ICON_SEARCH}</span><div>
      <h3>Looking for a trial like this one?</h3>
      <p>${isDraftId(id) ? "" : "This trial is not taking new participants. "}Find studies on ${conds.length ? esc(conds.join(", ")) : "the same conditions"} that are recruiting now, then check eligibility and talk to your doctor.</p>
      <div class="enroll-act">${similar}</div></div>`;
  }
  $("#similar")?.addEventListener("click", () => {
    closeModal();
    $("#cond").value = conds[0] || "";
    joinSearch(true);
    $("#join").scrollIntoView({ behavior: "smooth" });
  });
}

// "Find a trial to join": ClinicalTrials.gov through the service, ten a page.
const join = { tokens: [null], page: 0, seq: 0 };
function joinRow(t) {
  const st = OPEN_LABEL[t.status] || words(t.status);
  const ph = t.phases?.length ? phase(t.phases.join("/")) : "No phase";
  const locs = (t.locations || []).map((l) => `<li>${esc(l.facility || l.place)}${l.facility && l.place ? `<span>, ${esc(l.place)}</span>` : ""}</li>`).join("");
  const more = t.n_locations > (t.locations || []).length ? `<li class="more">and ${(t.n_locations - t.locations.length).toLocaleString()} more site${t.n_locations - t.locations.length === 1 ? "" : "s"}</li>` : "";
  return `<li class="jr">
    <div class="jr-top"><b class="nct">${esc(t.nct_id)}</b><span class="jr-st ${t.status === "RECRUITING" ? "rec" : ""}">${esc(st)}</span><span class="jr-ph">${esc(ph)}</span></div>
    <h4 class="jr-t">${esc(t.title)}</h4>
    <p class="jr-sp">${esc(t.sponsor)}</p>
    ${locs || more ? `<ul class="jr-loc">${locs}${more}</ul>` : ""}
    <div class="jr-act">
      <button type="button" class="btn btn-primary btn-sm" data-analyze="${esc(t.nct_id)}">Analyze risk</button>
      <a class="btn btn-quiet btn-sm" href="${ctgov(t.nct_id)}" target="_blank" rel="noopener">Open on ClinicalTrials.gov</a>
      <button type="button" class="btn btn-quiet btn-sm" data-copy="${esc(t.nct_id)}">Copy NCT</button>
    </div></li>`;
}
async function joinSearch(fresh) {
  const cond = $("#cond").value.trim(), loc = $("#loc").value.trim(), status = $("#jstatus").value;
  const h = $("#joinHint"), list = $("#joinList");
  if (!cond) { h.textContent = "Enter a condition or disease, for example breast cancer."; h.classList.add("err"); $("#cond").focus(); return; }
  h.classList.remove("err");
  if (fresh) { join.tokens = [null]; join.page = 0; }
  const seq = ++join.seq;
  h.textContent = "Searching ClinicalTrials.gov…";
  const q = new URLSearchParams({ cond, loc, status });
  const token = join.tokens[join.page];
  if (token) q.set("page", token);
  let res;
  try { res = await getJSON(`/api/join?${q}`); }
  catch (e) {
    if (seq !== join.seq || e.status === 401) return;
    h.textContent = e.detail || "The search failed. Try again in a moment.";
    h.classList.add("err");
    return;
  }
  if (seq !== join.seq) return;
  join.tokens[join.page + 1] = res.next;
  const total = res.total ?? res.studies.length;
  const from = join.page * 10 + 1;
  h.textContent = total ? `${total.toLocaleString()} matching ${total === 1 ? "study" : "studies"}${total > 10 ? `, showing ${from} to ${from + res.studies.length - 1}` : ""}. Data from ClinicalTrials.gov.` : "No studies match. Try a broader condition or another place.";
  list.innerHTML = res.studies.map(joinRow).join("");
  $("#joinPager").hidden = !(join.page > 0 || res.next);
  $("#jprev").disabled = join.page === 0;
  $("#jnext").disabled = !res.next;
  if (!fresh) $("#join").scrollIntoView({ behavior: "smooth" });
}
$("#joinForm").addEventListener("submit", (e) => { e.preventDefault(); joinSearch(true); });
$("#jprev").addEventListener("click", () => { if (join.page > 0) { join.page -= 1; joinSearch(false); } });
$("#jnext").addEventListener("click", () => { join.page += 1; joinSearch(false); });
$$(".shortcuts a[data-cond]").forEach((a) => a.addEventListener("click", (e) => {
  e.preventDefault();
  $("#cond").value = a.dataset.cond;
  joinSearch(true);
}));
$("#joinList").addEventListener("click", async (e) => {
  const an = e.target.closest("[data-analyze]");
  if (an) { openTrial(an.dataset.analyze); return; }
  const cp = e.target.closest("[data-copy]");
  if (!cp) return;
  let ok = false;
  try { await navigator.clipboard.writeText(cp.dataset.copy); ok = true; }
  catch {
    // older browsers, or no clipboard permission: copy from a hidden field
    const t = document.createElement("textarea");
    t.value = cp.dataset.copy;
    t.setAttribute("readonly", "");
    t.style.cssText = "position:fixed;opacity:0;top:0;left:0";
    document.body.appendChild(t);
    t.select();
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    t.remove();
  }
  cp.textContent = ok ? "Copied" : cp.dataset.copy;
  setTimeout(() => { cp.textContent = "Copy NCT"; }, 1600);
});

// ---------- search the trials the model knows, scored live ----------
const browse = { q: "", offset: 0, timer: null, seq: 0 };
function browseCard() {
  const run = () => { browse.q = $("#bq").value.trim(); browse.offset = 0; loadBrowse(false); };
  $("#bform").addEventListener("submit", (e) => { e.preventDefault(); clearTimeout(browse.timer); run(); });
  $("#bq").addEventListener("input", () => { clearTimeout(browse.timer); browse.timer = setTimeout(run, 300); });
  $("#bmore").addEventListener("click", () => { browse.offset += 20; loadBrowse(true); });
  $$("#browse [data-q]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); $("#bq").value = a.dataset.q; run(); }));
  loadBrowse(false);
}
async function loadBrowse(append) {
  const seq = ++browse.seq;
  const q = new URLSearchParams({ q: browse.q, limit: "20", offset: String(browse.offset) });
  if (!append) $("#btotal").textContent = "Searching…";
  let res;
  try { res = await getJSON(`/api/browse?${q}`); }
  catch (e) { if (seq === browse.seq && e.status !== 401) $("#btotal").textContent = "Search failed. Try again."; return; }
  if (seq !== browse.seq) return;
  const cur = location.hash.slice(1).toUpperCase();
  let rows = res.trials.map((t) => {
    const sc = t.score;
    const b = sc ? bandOf(sc.band) : "";
    return `<li><a href="#${t.nct_id}" data-id="${t.nct_id}" class="${t.nct_id === cur ? "on" : ""}">
      <span class="b-top"><span class="ex-id"><b>${t.nct_id}</b>, ${esc(phase(t.phase))}${t.saved ? ` · <span class="b-saved">saved analysis</span>` : ""}</span>
      ${sc ? `<span class="b-score ${b}" title="${esc(cap(b))} risk, scored just now">${pct(sc.probability)}</span>` : ""}</span>
      <span class="ex-t">${esc(t.title)}</span></a></li>`;
  }).join("");
  // an NCT number the list does not hold: look it up on ClinicalTrials.gov
  const exact = browse.q.toUpperCase().replace(/\s/g, "");
  if (!append && NCT.test(exact) && !res.trials.some((t) => t.nct_id === exact))
    rows = `<li><a href="#${exact}" data-id="${exact}" class="b-lookup"><span class="b-top"><span class="ex-id"><b>${exact}</b></span></span><span class="ex-t">Score this trial from its ClinicalTrials.gov record</span></a></li>` + rows;
  const list = $("#blist");
  if (append) list.insertAdjacentHTML("beforeend", rows); else list.innerHTML = rows;
  const shown = browse.offset + res.trials.length;
  $("#btotal").textContent = res.total ? `${res.total.toLocaleString()} trial${res.total === 1 ? "" : "s"}` : NCT.test(exact) ? "" : "No trials match";
  $("#bmore").hidden = shown >= res.total;
}

// ---------- replay switches (analyzer header and footer stay in step) ----------
const replayInputs = $$(".replay-input");
replayInputs.forEach((inp) => {
  inp.checked = replayOn;
  inp.addEventListener("change", () => {
    replayOn = inp.checked;
    replayInputs.forEach((o) => { o.checked = replayOn; });
    try { localStorage.setItem("ts-replay", replayOn ? "1" : "0"); } catch { /* ignore */ }
    if (dialog.open && NCT.test(location.hash.slice(1).toUpperCase())) route();
  });
});

// ---------- nav: current section highlighted (nav.js does the rest) ----------
const nav = $("#nav");
const sections = [...$$(".nav-links a")].map((a) => [a, document.getElementById(a.getAttribute("href").slice(1))]).filter(([, el]) => el);
function markSection() {
  const line = nav.offsetHeight + window.innerHeight * .35;
  let cur = null;
  sections.forEach(([a, el]) => { if (el.getBoundingClientRect().top <= line) cur = a; });
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) cur = sections[sections.length - 1][0];
  sections.forEach(([a]) => a.classList.toggle("on", a === cur));
}
window.addEventListener("scroll", markSection, { passive: true });
window.addEventListener("resize", markSection);
markSection();

renderExamples();
if (document.getElementById("browse")) browseCard();
loadMeta().then(route);
