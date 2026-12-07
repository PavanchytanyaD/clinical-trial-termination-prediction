"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null || isNaN(x) ? "n/a" : `${Math.round(x * 100)}%`);
const ctgov = (id) => `https://clinicaltrials.gov/study/${id}`;
const cap = (s) => String(s || "").replace(/^\w/, (c) => c.toUpperCase());
const words = (s) => cap(String(s || "").replace(/_/g, " ").toLowerCase());
const phase = (p) => (!p || p === "NA" ? "No phase" : String(p).replace("EARLY_PHASE1", "Early phase 1").replace(/PHASE(\d)/g, "Phase $1"));
const NCT = /^NCT\d{8}$/;

// ClinicalTrials.gov search for studies that are recruiting or about to
// ("status:rec not" = recruiting + not yet recruiting).
const ctgovSearch = (cond, loc) => {
  const q = new URLSearchParams();
  if (cond) q.set("cond", cond);
  if (loc) q.set("locStr", loc);
  q.set("aggFilters", "status:rec not");
  return `https://clinicaltrials.gov/search?${q.toString().replace(/\+/g, "%20")}`;
};
const OPEN_LABEL = { RECRUITING: "recruiting", NOT_YET_RECRUITING: "not yet recruiting", ENROLLING_BY_INVITATION: "enrolling by invitation", AVAILABLE: "available" };

// Held-out trials worth looking at: correct high-risk calls with different
// stop reasons, a mid-range recruitment failure, and trials that completed.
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

let meta = null, running = null, user = { signed_in: false };
const signedIn = () => !!user.signed_in;
const SPLIT = { test: "Held out", val: "Validation", train: "Training", unfinished: "Still running" };
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

// Replay mode (the switch above the analyzer and in the footer): watching the
// agent replays a saved run step by step instead of calling Claude. On by
// default, so a demo costs no Claude credits; switch it off to run live.
let replayOn = (() => { try { const v = localStorage.getItem("ts-replay"); return v === null ? true : v === "1"; } catch { return true; } })();
const store = {
  get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* ignore */ } },
};
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw Object.assign(new Error(String(r.status)), { status: r.status });
  return r.json();
}

// Bring the analyzer into view (after picking an example from far away),
// with its heading just below the sticky bar.
function toAnalyzer() {
  const head = $("#analyze .sec-head");
  const bar = $("#nav").offsetHeight;
  const top = head.getBoundingClientRect().top - bar - 12;
  const outTop = $("#out").getBoundingClientRect().top - bar - 8;
  if (top > 80 || top < -400 || outTop < 0)
    window.scrollTo({ top: window.scrollY + top, behavior: "smooth" });
}

// ---------- page frame ----------
function renderExamples() {
  $("#exampleList").innerHTML = EXAMPLES.map(([id, t, p]) =>
    `<li><a href="#${id}" data-id="${id}"><span class="ex-id"><b>${id}</b>, ${esc(p)}</span><span class="ex-t">${esc(t)}</span></a></li>`).join("");
}
function markExample(id) {
  $$("#exampleList a, #blist a").forEach((a) => a.classList.toggle("on", a.dataset.id === id));
}

// The analyzer before a trial is chosen: what a report holds.
function intro() {
  markExample(null);
  $("#out").innerHTML = `
    <div class="card empty">
      <h3>Choose a trial to see its risk and the reasons behind it</h3>
      <p>Each report is checked against the registry before it is shown. The real outcome stays hidden until you ask for it, so you can judge the prediction first.</p>
      <ul class="gets">
        <li><b>A calibrated risk</b>The chance the trial is terminated, withdrawn or suspended.</li>
        <li><b>Likely reasons</b>Each one cites past trials and the reasons they recorded.</li>
        <li><b>Design differences</b>Where this design departs from trials that finished.</li>
        <li><b>The real outcome</b>Revealed on request, after you have read the prediction.</li>
      </ul>
      <a class="btn btn-primary" href="#NCT04209790">Open the glioblastoma example</a>
    </div>`;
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
    data_version: meta.data_version,
    citation_validity: ev.citation_validity != null && pct(ev.citation_validity),
    grounding: ev.grounding != null && pct(ev.grounding),
    reason_match: ev.reason_match != null && pct(ev.reason_match),
    declined: ev.n_declined != null && ev.n_trials && `${ev.n_declined} of ${ev.n_trials}`,
  };
  $$("[data-meta]").forEach((el) => { const v = vals[el.dataset.meta]; if (v) el.textContent = v; });
  const model = [meta.model?.name, meta.model_version && `registry version ${meta.model_version}`].filter(Boolean).join(", ");
  $("#foot").textContent = `Serving data version ${meta.data_version}${model ? `, model ${model}` : ""}, with ${(meta.index_trials || 0).toLocaleString()} past trials indexed.`;
}

function hint(text, err = false) {
  const h = $("#hint");
  h.textContent = text;
  h.classList.toggle("err", err);
}
let DEFAULT_HINT = $("#hint").textContent;

$("#form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = $("#nct").value.trim().toUpperCase();
  if (!NCT.test(id)) { hint("An NCT number looks like NCT04209790: NCT and eight digits.", true); return; }
  if (location.hash.slice(1).toUpperCase() === id) show(id);
  else location.hash = id;
});
$("#nct").addEventListener("input", () => hint(DEFAULT_HINT));

// The hash holds the trial being shown. Section links (#how, #about...)
// only scroll, and leave the analyzer as it is.
window.addEventListener("hashchange", route);
function route() {
  const id = location.hash.slice(1).toUpperCase();
  if (NCT.test(id)) show(id);
  else if (!id) { if (running) { running.abort(); running = null; } intro(); $("#nct").value = ""; hint(DEFAULT_HINT); }
  else if (!$("#out").innerHTML.trim()) intro();
}

// ---------- one trial ----------
async function show(id) {
  if (running) { running.abort(); running = null; }
  $("#nct").value = id;
  hint(DEFAULT_HINT);
  markExample(id);
  try {
    render(await getJSON(`/api/report/${id}`));
  } catch (e) {
    if (e.status === 404) { if (signedIn()) liveView(id); else offer(id); }
    else { intro(); hint("The service did not answer. Try again in a moment.", true); }
  }
}

function offer(id, message, slot) {
  const box = slot || $("#out");
  const head = slot ? `<h3>Full analysis by the agent</h3>` : `<h3 class="nct">${esc(id)}</h3>`;
  const signNote = !slot && !signedIn() && !message
    ? `<p class="hint"><a href="/signin?next=${encodeURIComponent(`/#${id}`)}">Sign in</a> to see this trial's score right away.</p>` : "";
  if (replayOn && !message) {
    box.innerHTML = `
      <div class="card gate">${head}
        <p>There is no saved run for this trial, and replay mode only replays saved runs. ${slot ? "Switch" : "Pick one of the examples, or switch"} off <b>Replay saved runs</b> above the analyzer to run the agent live${slot ? " with the access code (about a minute)" : ""}.</p>${signNote}</div>`;
    if (!slot) toAnalyzer();
    return;
  }
  const needCode = meta?.passcode_required;
  box.innerHTML = `
    <div class="card gate">
      ${head}
      <p>${message ? esc(message) : "There is no report for this trial yet. The agent takes about a minute to write one."}</p>
      ${needCode ? `<form id="gate"><label class="sr-only" for="code">Access code</label>
        <input id="code" type="password" placeholder="Access code" autocomplete="off" value="${esc(store.get("code") || "")}">
        <button type="submit" class="btn btn-primary">Write report</button></form>
        <p class="hint">New reports use the team's Claude account, so they need the demo access code.</p>`
      : `<form id="gate"><button type="submit" class="btn btn-primary">Write report</button></form>`}${signNote}
    </div>`;
  $("#gate").addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("#code")?.value || "";
    store.set("code", code);
    write(id, code);
  });
  if (!slot) toAnalyzer();
}

// The agent's steps as it works through them (live or replayed).
function progress(id, steps, done, early, mode) {
  const next = steps.find(([k]) => !done.has(k));
  $("#out").innerHTML = `
    <div class="card"><div class="ph"><h3>The agent is working on <span class="nct">${esc(id)}</span></h3><span class="mode ${mode}">${mode === "replay" ? "Replay of a saved run" : "Live run"}</span></div>
    <ul class="steps">${steps.map(([k, t]) => `<li class="${done.has(k) ? "done" : next && next[0] === k ? "now" : ""}">${esc(t)}</li>`).join("")}</ul>
    ${early ? `<p class="early">Model estimate so far: <b>${pct(early.probability)}</b> chance of stopping early. The explanation follows.</p>` : ""}</div>`;
}

// Replay a saved run: the same steps, paced like a real run, no Claude call.
const PACE = { load_trial: 600, score_trial: 900, retrieve: 1200, group_reasons: 900, compare_design: 900, write_report: 3400, review_draft: 2200, check_citations: 1000 };
async function replay(r) {
  if (running) running.abort();
  const ctrl = new AbortController();
  running = ctrl;
  const steps = r.declined ? STEPS.slice(0, 5) : STEPS;
  const done = new Set();
  let early = null;
  progress(r.nct_id, steps, done, early, "replay");
  toAnalyzer();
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
  if (meta?.passcode_required) return offer(r.nct_id, "Run the agent live on this trial. It writes a new report with Claude (about a minute).");
  write(r.nct_id, "");
}

// A failed live run goes back to where it started, with the message.
const back = (id, msg) => (signedIn() ? liveView(id, msg) : offer(id, msg));

async function write(id, code) {
  const ctrl = new AbortController();
  running = ctrl;
  const done = new Set();
  let early = null, declined = false;
  const draw = () => progress(id, declined ? STEPS.slice(0, 5) : STEPS, done, early, "live");
  draw();
  toAnalyzer();
  try {
    const r = await fetch("/api/explain/stream", {
      method: "POST", signal: ctrl.signal,
      headers: { "Content-Type": "application/json", ...(code ? { "X-Access-Code": code } : {}) },
      body: JSON.stringify({ nct_id: id }),
    });
    if (r.status === 401) return back(id, "That access code is not right.");
    if (r.status === 404) return back(id, `${id} is not one of the trials this service covers (2019 registrations in the data version).`);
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
    if (e.name !== "AbortError") back(id, "The connection dropped before the report was finished.");
  } finally {
    if (running === ctrl) running = null;
  }
}

// ---------- joining a trial ----------
const ICON_PEOPLE = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3.2"/><path d="M3.5 19c.6-3.2 2.8-5 5.5-5s4.9 1.8 5.5 5"/><circle cx="17" cy="9" r="2.4"/><path d="M15.8 14.2c2.3.1 4 1.6 4.6 4.3"/></svg>`;
const ICON_SEARCH = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg>`;
const condList = (s) => String(s || "").split(/\s*;\s*/).map((c) => c.trim()).filter(Boolean).slice(0, 3);

// The join box on a report. Open trials link to their contacts; closed ones
// to recruiting trials on the same conditions. Only the open status is ever
// shown, so the real outcome of a finished trial stays hidden.
async function enrollBox(r) {
  const slot = $("#enroll");
  if (!slot) return;
  let info = null;
  try { info = await getJSON(`/api/enrollment/${r.nct_id}`); } catch { info = null; }
  if (!slot.isConnected) return;
  const conds = condList(info?.conditions || r.conditions);
  const similar = conds.length ? ctgovSearch(conds.join(" OR ")) : ctgovSearch("");
  const per = conds.length > 1 ? `<span class="more">Or one condition: ${conds.map((c) => `<a href="${ctgovSearch(c)}" target="_blank" rel="noopener">${esc(c)}</a>`).join(", ")}</span>` : "";
  if (info?.recruiting) {
    slot.className = "card enroll open";
    slot.innerHTML = `<span class="enroll-ico">${ICON_PEOPLE}</span><div>
      <h3>This trial is ${esc(OPEN_LABEL[info.status] || "open")}</h3>
      <p>Talk to your doctor first, then check the eligibility criteria and the study team's contacts on its ClinicalTrials.gov page. TrialSight cannot enroll you.</p>
      <div class="enroll-act"><a class="btn btn-amber btn-sm" href="${ctgov(r.nct_id)}#contacts-and-locations" target="_blank" rel="noopener">How to join this trial</a>
      <a class="btn btn-quiet btn-sm" href="${similar}" target="_blank" rel="noopener">Find similar recruiting trials</a></div></div>`;
  } else {
    slot.className = "card enroll";
    slot.innerHTML = `<span class="enroll-ico">${ICON_SEARCH}</span><div>
      <h3>Looking for a trial like this one?</h3>
      <p>This trial is not taking new participants. Studies on ${conds.length ? esc(conds.join(", ")) : "the same conditions"} that are recruiting now are listed on ClinicalTrials.gov; check eligibility there and talk to your doctor.</p>
      <div class="enroll-act"><a class="btn btn-primary btn-sm" href="${similar}" target="_blank" rel="noopener">Find similar recruiting trials</a>${per}</div></div>`;
  }
}

$("#joinForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const cond = $("#cond").value.trim(), loc = $("#loc").value.trim();
  const h = $("#joinHint");
  if (!cond) { h.textContent = "Enter a condition or disease, for example breast cancer."; h.classList.add("err"); $("#cond").focus(); return; }
  h.textContent = "The search opens on ClinicalTrials.gov in a new tab. Nothing you type is sent to or stored by TrialSight.";
  h.classList.remove("err");
  window.open(ctgovSearch(cond, loc), "_blank", "noopener");
});
$$(".shortcuts a[data-cond]").forEach((a) => {
  a.href = ctgovSearch(a.dataset.cond);
  a.target = "_blank";
  a.rel = "noopener";
});

// ---------- the report ----------
function render(r, opts = {}) {
  const s = r.score || {}, sim = r.similar || {}, cc = r.citation_check || {};
  const share = Object.fromEntries((r.themes || []).map((t) => [t.theme, t]));
  const facts = [phase(r.phase), r.lead_sponsor || words(r.sponsor_class), r.conditions, r.registered && `Registered ${r.registered}`].filter(Boolean);
  const p = Math.max(0, Math.min(1, s.probability || 0)), avg = sim.index_stop_rate;
  const band = ["low", "moderate", "high"].includes(s.band) ? s.band : "moderate";
  const up = (s.drivers?.up || []).map((d) => d.element).slice(0, 4);
  const down = (s.drivers?.down || []).map((d) => d.element).slice(0, 3);
  const nThemes = (r.themes || []).length;

  const did = [
    "Read the trial registration",
    `Scored it with the champion model (${esc(s.model || "model")})`,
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

  $("#out").innerHTML = `
    <div class="card t-head">
      <p class="t-id"><span class="nct">${esc(r.nct_id)}</span><a href="${ctgov(r.nct_id)}" target="_blank" rel="noopener">Registry record</a></p>
      <h3 class="t-title">${esc(r.title)}</h3>
      <ul class="t-facts">${facts.map((f) => `<li title="${esc(f)}">${esc(f)}</li>`).join("")}</ul>
    </div>

    <div class="card risk">
      <div class="risk-num">${Math.round(p * 100)}<small>%</small></div>
      <div class="risk-side">
        <p class="risk-what">chance this trial stops early</p>
        <span class="band ${band}">${cap(band)} risk</span>
      </div>
      <div class="meter" role="img" aria-label="${pct(p)} on a scale from 0 to 100%"><i style="width:${(p * 100).toFixed(1)}%"></i>${avg != null ? `<s style="left:${(avg * 100).toFixed(1)}%" title="Average 2019 trial: ${pct(avg)}"></s>` : ""}</div>
      <div class="meter-key"><span>0%</span>${avg != null ? `<span class="avg">Average 2019 trial: ${pct(avg)}</span>` : ""}<span>100%</span></div>
    </div>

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

    <div class="card outcome">
      <div id="outcome" class="reveal"><p>Made up your mind? See what really happened to this trial.</p><button type="button" class="btn btn-primary btn-sm" id="reveal">Reveal the outcome</button></div>
      <p class="meta">Written by ${esc(r.writer || "code only")}${r.generated_at ? ` on ${esc(String(r.generated_at).slice(0, 10))}` : ""}. Data version ${esc(r.data_version || "")}.</p>
    </div>`;

  $("#watch").addEventListener("click", () => watch(r));
  $("#watch").title = replayOn ? "Replays the saved run step by step (no Claude call)" : "Runs the agent live with Claude and writes a new report";
  wireReveal(r.nct_id);
  enrollBox(r);
  if (signedIn()) liveLine(r);
  toAnalyzer();
}

function wireReveal(id) {
  $("#reveal").addEventListener("click", async () => {
    const box = $("#outcome");
    try {
      const o = await getJSON(`/api/outcome/${id}`);
      const stopped = ["TERMINATED", "WITHDRAWN", "SUSPENDED"].includes(o.overall_status);
      box.className = "revealed";
      box.innerHTML = `<b>${esc(words(o.overall_status || "Unknown"))}</b>${stopped ? (o.why_stopped ? `. Recorded reason: <q>${esc(o.why_stopped)}</q>` : ".") : o.overall_status === "COMPLETED" ? ". It ran to completion." : o.overall_status === "UNKNOWN" ? ": the registry stopped getting updates." : ", as of the data snapshot."}`;
    } catch { box.className = "revealed"; box.textContent = "Could not load the outcome. Try again in a moment."; }
  });
}

// ---------- live scores (signed-in users) ----------
const modelName = (v) => `model v${v || meta?.model_version || "?"}${meta?.model?.name ? ` (${meta.model.name})` : ""}`;
const splitNote = (split) => split === "test" ? "Held out from training: the model never saw this trial."
  : split === "unfinished" ? "Still running in the snapshot, so the model never saw an outcome for it."
  : "This trial was used to build the model, so its score is optimistic: the model saw its outcome in training.";

// A saved report shows the score saved with it; add the score the serving
// model gives the trial now.
async function liveLine(r) {
  let l = null;
  try { l = await getJSON(`/api/live/${r.nct_id}`); } catch { return; }
  const card = $("#out .risk");
  if (!card || !card.isConnected || $("#out .t-id .nct")?.textContent !== r.nct_id) return;
  const p = l.score?.probability;
  const then = r.score?.probability;
  card.insertAdjacentHTML("beforeend", `<p class="live-now"><span class="live-dot" aria-hidden="true"></span>Live score now from ${esc(modelName(l.model_version))}: <b>${pct(p)}</b>. The report was written with the score saved at the time${then != null ? ` (${pct(then)})` : ""}.</p>`);
}

// No saved report: the live score and the trial's details, then the agent.
async function liveView(id, message) {
  $("#out").innerHTML = `<div class="card"><p class="loading">Scoring ${esc(id)}…</p></div>`;
  toAnalyzer();
  let l;
  try { l = await getJSON(`/api/live/${id}`); }
  catch (e) {
    if (e.status === 401) { user = { signed_in: false }; return offer(id); }
    $("#out").innerHTML = `<div class="card gate"><h3 class="nct">${esc(id)}</h3><p>${e.status === 404
      ? `${esc(id)} is not in this service's data: it covers trials registered on ClinicalTrials.gov in 2019 (data version ${esc(meta?.data_version || "")}).`
      : "The service did not answer. Try again in a moment."}</p></div>`;
    return;
  }
  if (location.hash.slice(1).toUpperCase() !== id) return;
  const s = l.score || {}, d = l.design || {};
  const p = Math.max(0, Math.min(1, s.probability || 0)), avg = l.index_stop_rate;
  const band = ["low", "moderate", "high"].includes(s.band) ? s.band : "moderate";
  const facts = [phase(l.phase), l.lead_sponsor || words(l.sponsor_class), l.conditions, l.registered && `Registered ${l.registered}`].filter(Boolean);
  const yn = (v) => (v == null ? null : v ? "Yes" : "No");
  const num = (v) => (v == null ? null : Number(v).toLocaleString());
  const age = (lo, hi) => (lo && hi ? `${num(lo)} to ${num(hi)}` : lo ? `${num(lo)} and older` : hi ? `Up to ${num(hi)}` : null);
  const design = [
    ["Arms", num(d.n_arms)], ["Randomized", yn(d.allocation_randomized)],
    ["Blinding", d.masking_none == null ? null : d.masking_none ? "None (open label)" : `${num(d.n_masked_roles) || "Some"} roles masked`],
    ["Treatment purpose", yn(d.primary_purpose_treatment)], ["Monitoring committee", yn(d.has_dmc)],
    ["Ages (years)", age(d.min_age_years, d.max_age_years)], ["Healthy volunteers", yn(d.healthy_volunteers)],
    ["Inclusion / exclusion criteria", d.n_inclusion != null ? `${num(d.n_inclusion)} / ${num(d.n_exclusion)}` : null],
    ["Primary / secondary outcomes", d.n_primary_outcomes != null ? `${num(d.n_primary_outcomes)} / ${num(d.n_secondary_outcomes)}` : null],
    ["Interventions", num(d.n_interventions)],
  ].filter(([, v]) => v != null);
  const when = l.scored_at ? new Date(l.scored_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";

  $("#out").innerHTML = `
    <div class="card t-head">
      <p class="t-id"><span class="nct">${esc(l.nct_id)}</span><span class="split-tag ${esc(l.split)}">${esc(SPLIT[l.split] || l.split)}</span><a href="${ctgov(l.nct_id)}" target="_blank" rel="noopener">Registry record</a></p>
      <h3 class="t-title">${esc(l.title)}</h3>
      <ul class="t-facts">${facts.map((f) => `<li title="${esc(f)}">${esc(f)}</li>`).join("")}</ul>
    </div>

    <div class="card risk">
      <p class="live-label"><span class="live-dot" aria-hidden="true"></span>Live score${when ? `, ${esc(when)}` : ""}</p>
      <div class="risk-num">${Math.round(p * 100)}<small>%</small></div>
      <div class="risk-side">
        <p class="risk-what">chance this trial stops early</p>
        <span class="band ${band}">${cap(band)} risk</span>
      </div>
      <div class="meter" role="img" aria-label="${pct(p)} on a scale from 0 to 100%"><i style="width:${(p * 100).toFixed(1)}%"></i>${avg != null ? `<s style="left:${(avg * 100).toFixed(1)}%" title="Average 2019 trial: ${pct(avg)}"></s>` : ""}</div>
      <div class="meter-key"><span>0%</span>${avg != null ? `<span class="avg">Average 2019 trial: ${pct(avg)}</span>` : ""}<span>100%</span></div>
      <p class="live-src">Scored just now by the serving ${esc(modelName(l.model_version))} from this trial's registry record in data version ${esc(l.data_version)} (the ClinicalTrials.gov snapshot the model was built from). ${esc(splitNote(l.split))}</p>
    </div>

    <div class="card sec">
      <h3>The trial</h3>
      ${l.summary ? `<p class="t-sum clamp" id="tsum">${esc(l.summary)}</p><button type="button" class="link-btn" id="tsumMore" hidden>Show the full summary</button>` : ""}
      ${design.length ? `<dl class="design">${design.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>` : ""}
    </div>

    <div id="gateSlot"></div>

    <div class="card enroll" id="enroll" aria-live="polite"></div>

    <div class="card outcome">
      <div id="outcome" class="reveal"><p>Made up your mind? See what really happened to this trial.</p><button type="button" class="btn btn-primary btn-sm" id="reveal">Reveal the outcome</button></div>
    </div>`;
  const sum = $("#tsum"), more = $("#tsumMore");
  if (sum && sum.scrollHeight > sum.clientHeight + 2) {
    more.hidden = false;
    more.addEventListener("click", () => {
      const open = sum.classList.toggle("clamp");
      more.textContent = open ? "Show the full summary" : "Show less";
    });
  }
  offer(id, message || null, $("#gateSlot"));
  if (message) $("#gateSlot").scrollIntoView({ block: "center" });
  wireReveal(id);
  enrollBox({ nct_id: id, conditions: l.conditions });
}

// ---------- browse every trial (signed-in users) ----------
const browse = { q: "", split: "", offset: 0, timer: null, seq: 0 };
function browseCard() {
  const box = $("#browse");
  box.hidden = false;
  if (!signedIn()) {
    box.className = "card card-browse locked";
    box.innerHTML = `<h3 class="card-title">Score any trial</h3>
      <p class="lock-p">Sign in to search all 24,235 trials registered in 2019, by NCT number, keyword or number range, and score any of them in real time.</p>
      <div class="lock-act"><a class="btn btn-primary btn-sm" href="/signin?next=${encodeURIComponent("/#analyze")}">Sign in</a><a class="btn btn-quiet btn-sm" href="/signup?next=${encodeURIComponent("/#analyze")}">Create account</a></div>`;
    return;
  }
  box.className = "card card-browse";
  box.innerHTML = `<h3 class="card-title">All trials, scored live</h3>
    <form id="bform" role="search" autocomplete="off">
      <label class="sr-only" for="bq">Search trials</label>
      <input id="bq" type="search" placeholder="Keyword, NCT number or range" maxlength="200" spellcheck="false">
      <div class="b-row">
        <label class="sr-only" for="bsplit">Which trials</label>
        <select id="bsplit">
          <option value="">All 2019 trials</option>
          <option value="test">Held out (test)</option>
          <option value="training">Used in training</option>
          <option value="unfinished">Still running</option>
        </select>
        <span class="b-total" id="btotal" aria-live="polite"></span>
      </div>
    </form>
    <p class="hint b-hint">Try <a href="#" data-q="glioblastoma">glioblastoma</a>, <a href="#" data-q="NCT0420">NCT0420</a> or <a href="#" data-q="NCT04100000-NCT04100500">NCT04100000-NCT04100500</a>.</p>
    <ul class="examples b-list" id="blist"></ul>
    <button type="button" class="btn btn-quiet btn-sm b-more" id="bmore" hidden>Show more</button>`;
  const run = () => { browse.q = $("#bq").value.trim(); browse.split = $("#bsplit").value; browse.offset = 0; loadBrowse(false); };
  $("#bform").addEventListener("submit", (e) => { e.preventDefault(); clearTimeout(browse.timer); run(); });
  $("#bq").addEventListener("input", () => { clearTimeout(browse.timer); browse.timer = setTimeout(run, 300); });
  $("#bsplit").addEventListener("change", run);
  $("#bmore").addEventListener("click", () => { browse.offset += 20; loadBrowse(true); });
  box.querySelectorAll("[data-q]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); $("#bq").value = a.dataset.q; run(); }));
  loadBrowse(false);
}

async function loadBrowse(append) {
  const seq = ++browse.seq;
  const q = new URLSearchParams({ q: browse.q, split: browse.split, limit: "20", offset: String(browse.offset) });
  if (!append) $("#btotal").textContent = "Searching…";
  let res;
  try { res = await getJSON(`/api/browse?${q}`); }
  catch (e) {
    if (seq !== browse.seq) return;
    if (e.status === 401) { user = { signed_in: false }; browseCard(); return; }
    $("#btotal").textContent = "Search failed. Try again.";
    return;
  }
  if (seq !== browse.seq) return;
  const cur = location.hash.slice(1).toUpperCase();
  const rows = res.trials.map((t) => {
    const sc = t.score;
    const b = sc && ["low", "moderate", "high"].includes(sc.band) ? sc.band : "";
    return `<li><a href="#${t.nct_id}" data-id="${t.nct_id}" class="${t.nct_id === cur ? "on" : ""}">
      <span class="b-top"><span class="ex-id"><b>${t.nct_id}</b>, ${esc(phase(t.phase))} · ${esc(SPLIT[t.split] || t.split)}${t.saved ? ` · <span class="b-saved">report</span>` : ""}</span>
      ${sc ? `<span class="b-score ${b}" title="${esc(cap(b))} risk, scored just now">${pct(sc.probability)}</span>` : ""}</span>
      <span class="ex-t">${esc(t.title)}</span></a></li>`;
  }).join("");
  const list = $("#blist");
  if (append) list.insertAdjacentHTML("beforeend", rows); else list.innerHTML = rows;
  const shown = browse.offset + res.trials.length;
  $("#btotal").textContent = res.total ? `${res.total.toLocaleString()} trial${res.total === 1 ? "" : "s"}` : "No trials match";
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
    if (NCT.test(location.hash.slice(1).toUpperCase())) route();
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
intro();
Promise.all([loadMeta(), window.tsUser.then((u) => { user = u || { signed_in: false }; })]).then(() => {
  if (signedIn()) {
    $("#anLede").textContent = "Signed in: search all 24,235 trials registered in 2019 and score any of them now, or open a held-out example with its saved analysis.";
    DEFAULT_HINT = "Any NCT number from 2019 works. Without a saved report you get the live score and the trial's details.";
    hint(DEFAULT_HINT);
  }
  browseCard();
  route();
});
