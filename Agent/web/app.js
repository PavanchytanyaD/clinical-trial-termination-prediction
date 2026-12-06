"use strict";

const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null || isNaN(x) ? "n/a" : `${Math.round(x * 100)}%`);
const ctgov = (id) => `https://clinicaltrials.gov/study/${id}`;
const cap = (s) => String(s || "").replace(/^\w/, (c) => c.toUpperCase());
const words = (s) => cap(String(s || "").replace(/_/g, " ").toLowerCase());
const phase = (p) => (!p || p === "NA" ? "No phase" : String(p).replace("EARLY_PHASE1", "Early phase 1").replace(/PHASE(\d)/g, "Phase $1").replace("/", "/"));
const NCT = /^NCT\d{8}$/;

// Held-out trials worth looking at: correct high-risk calls with different
// stop reasons, a mid-range recruitment failure, and trials that completed.
const EXAMPLES = [
  ["NCT04199754", "Contrast-enhanced cone beam CT in radiotherapy", "Early phase 1"],
  ["NCT04169360", "ANS-6637 for drug craving in opioid use disorder", "Phase 2"],
  ["NCT04209790", "Neoadjuvant chemoradiation for resectable glioblastoma", "Phase 2"],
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

let meta = null, running = null;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

// Replay mode (the small switch in the footer): watching the agent replays
// a saved run step by step instead of calling Claude. On by default, so a
// demo costs no Claude credits; switch it off to run the agent live.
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

// ---------- page frame ----------
function renderExamples() {
  $("#exampleList").innerHTML = EXAMPLES.map(([id, t, p]) =>
    `<li><a href="#${id}"><span class="id">${id} · ${esc(p)}</span><span class="t">${esc(t)}</span></a></li>`).join("");
}

// Right-hand side before a trial is chosen: what TrialSight does.
function intro() {
  const tm = meta?.model?.test_metrics || {}, ev = meta?.evaluation || {};
  const stats = [
    tm.roc_auc != null && [tm.roc_auc.toFixed(2), "ROC-AUC on unseen trials"],
    meta?.index_trials && [meta.index_trials.toLocaleString(), "past trials the agent searches"],
    ev.citation_validity != null && [pct(ev.citation_validity), "of citations valid in testing"],
  ].filter(Boolean);
  $("#out").innerHTML = `
    <div class="panel intro">
      <h2>See why a clinical trial might stop, before it starts</h2>
      <p class="lede" style="margin:0">Pick an example or enter an NCT number. The agent works through these steps and shows its evidence.</p>
      <ol class="how">
        <li><b>Score the design</b>The model estimates the chance the trial stops early.</li>
        <li><b>Find past trials</b>It searches for the most similar finished trials.</li>
        <li><b>Read why they stopped</b>Their recorded reasons are grouped into themes.</li>
        <li><b>Explain, with citations</b>Claude writes the report; every citation is checked.</li>
      </ol>
      ${stats.length ? `<div class="stats">${stats.map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("")}</div>` : ""}
    </div>`;
}

async function loadMeta() {
  try { meta = await getJSON("/api/meta"); } catch { meta = null; }
  if (!meta) return;
  const tm = meta.model?.test_metrics || {}, ev = meta.evaluation || {};
  $("#foot").textContent = `Data version ${meta.data_version} · model ${meta.model?.name || ""} · ${(meta.index_trials || 0).toLocaleString()} past trials indexed`;
  const bits = [];
  if (tm.roc_auc) bits.push(`On trials it never saw, the model reaches a ROC-AUC of ${tm.roc_auc.toFixed(2)} and a PR-AUC of ${tm.pr_auc.toFixed(2)}, where guessing would give 0.18.`);
  if (ev.citation_validity != null) bits.push(`On 50 test trials, ${pct(ev.citation_validity)} of the agent's citations were valid and its top reasons matched the recorded reason ${pct(ev.reason_match)} of the time.`);
  $("#aboutNumbers").textContent = bits.join(" ");
}

$("#aboutLink").addEventListener("click", (e) => {
  e.preventDefault();
  const a = $("#about");
  a.hidden = !a.hidden;
  if (!a.hidden) a.scrollIntoView({ behavior: "smooth", block: "start" });
});

function hint(text, err = false) {
  const h = $("#hint");
  h.textContent = text;
  h.classList.toggle("err", err);
}
const DEFAULT_HINT = $("#hint").textContent;

$("#form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = $("#nct").value.trim().toUpperCase();
  if (!NCT.test(id)) { hint("An NCT number looks like NCT04199754.", true); return; }
  location.hash = id;
});
$("#nct").addEventListener("input", () => hint(DEFAULT_HINT));

window.addEventListener("hashchange", route);
function route() {
  const id = location.hash.slice(1).toUpperCase();
  if (NCT.test(id)) show(id);
  else if (!id) { if (running) running.abort(); intro(); $("#nct").value = ""; hint(DEFAULT_HINT); }
}

// ---------- one trial ----------
async function show(id) {
  if (running) running.abort();
  $("#nct").value = id;
  hint(DEFAULT_HINT);
  try {
    render(await getJSON(`/api/report/${id}`));
  } catch (e) {
    if (e.status === 404) offer(id);
    else { $("#out").innerHTML = ""; hint("The service did not answer. Try again in a moment.", true); }
  }
}

function offer(id, message) {
  if (replayOn && !message) {
    $("#out").innerHTML = `
      <div class="panel gate"><h2>${esc(id)}</h2>
        <p>There is no saved run for this trial, and replay mode only replays saved runs. Pick one of the examples, or switch off <b>Replay saved runs</b> at the bottom of the page to run the agent live.</p></div>`;
    return;
  }
  const needCode = meta?.passcode_required;
  $("#out").innerHTML = `
    <div class="panel gate">
      <h2>${esc(id)}</h2>
      <p>${message ? esc(message) : "There is no report for this trial yet. The agent takes about a minute to write one."}</p>
      ${needCode ? `<form id="gate"><label class="sr-only" for="code">Access code</label>
        <input id="code" type="password" placeholder="Access code" value="${esc(store.get("code") || "")}" style="text-transform:none;font-family:var(--sans)">
        <button type="submit">Write report</button></form>
        <p class="hint">New reports use the team's Claude account, so they need the demo access code.</p>`
      : `<form id="gate"><button type="submit">Write report</button></form>`}
    </div>`;
  $("#gate").addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("#code")?.value || "";
    store.set("code", code);
    write(id, code);
  });
}

// The agent's steps as it works through them (live or replayed).
function progress(id, steps, done, early, mode) {
  const next = steps.find(([k]) => !done.has(k));
  $("#out").innerHTML = `
    <div class="panel"><div class="ph"><h2>What the agent is doing · ${esc(id)}</h2><span class="mode ${mode}">${mode === "replay" ? "replay of a saved run" : "live"}</span></div>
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

async function write(id, code) {
  const ctrl = new AbortController();
  running = ctrl;
  const done = new Set();
  let early = null, declined = false;
  const draw = () => progress(id, declined ? STEPS.slice(0, 5) : STEPS, done, early, "live");
  draw();
  try {
    const r = await fetch("/api/explain/stream", {
      method: "POST", signal: ctrl.signal,
      headers: { "Content-Type": "application/json", ...(code ? { "X-Access-Code": code } : {}) },
      body: JSON.stringify({ nct_id: id }),
    });
    if (r.status === 401) return offer(id, "That access code is not right.");
    if (r.status === 404) return offer(id, `${id} is not one of the trials this service covers (2019 registrations in the held-out set).`);
    if (!r.ok) return offer(id, `The service answered ${r.status}. Try again in a moment.`);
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
        else if (ev === "error") { offer(id, data.detail); return; }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") offer(id, "The connection dropped before the report was finished.");
  } finally {
    if (running === ctrl) running = null;
  }
}

// ---------- the report ----------
function render(r, opts = {}) {
  const s = r.score || {}, sim = r.similar || {}, cc = r.citation_check || {};
  const share = Object.fromEntries((r.themes || []).map((t) => [t.theme, t]));
  const facts = [phase(r.phase), r.lead_sponsor || words(r.sponsor_class), r.conditions, r.registered && `registered ${r.registered}`].filter(Boolean);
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
      ${(x.citations || []).length ? `<div class="chips">${x.citations.map((c) => `<span class="chip"><a href="${ctgov(c.nct_id)}" target="_blank" rel="noopener">${esc(c.nct_id)}</a><q title="${esc(c.quote)}">${esc(c.quote)}</q></span>`).join("")}</div>` : ""}</li>`;
  }).join("");
  const factors = (r.risk_factors || []).map((f) => `<li><b>${esc(f.factor)}</b>${esc(f.explanation)}</li>`).join("");
  const sugg = (r.design_suggestions || []).map((x) => `<li>${esc(x)}</li>`).join("");
  const ev = (r.evidence || []).slice(0, 8).map((e) => `<tr>
      <td><a class="mono" href="${ctgov(e.nct_id)}" target="_blank" rel="noopener">${esc(e.nct_id)}</a></td>
      <td>${esc(e.why_stopped)}<span class="sub">${esc(e.brief_title)}</span></td>
      <td>${e.similarity != null ? Number(e.similarity).toFixed(2) : ""}</td></tr>`).join("");

  $("#out").innerHTML = `
    <div class="panel">
      <p class="r-id">${esc(r.nct_id)}<a href="${ctgov(r.nct_id)}" target="_blank" rel="noopener">Registry record</a></p>
      <h2 class="title">${esc(r.title)}</h2>
      <p class="r-facts">${facts.map((f) => `<span>${esc(f)}</span>`).join("")}</p>
    </div>

    <div class="panel">
      <div class="ph"><h2>What the agent did</h2><button type="button" class="ghost" id="watch">▶ Watch the agent work</button></div>
      <ul class="steps">${did.map((d) => `<li class="done">${d}</li>`).join("")}</ul>
      ${opts.replayed ? `<p class="hint" style="margin-top:8px">Replayed from the saved run${r.generated_at ? ` of ${esc(String(r.generated_at).slice(0, 10))}` : ""}; no Claude call was made.</p>` : ""}
    </div>

    <div class="panel">
      <div class="risk-top"><span class="big">${pct(p)}</span><span class="what">chance of stopping early</span><span class="band ${band}">${cap(band)} risk</span></div>
      <div class="meter" role="img" aria-label="${pct(p)} on a scale from 0 to 100%"><i style="width:${(p * 100).toFixed(1)}%"></i>${avg != null ? `<s style="left:${(avg * 100).toFixed(1)}%" title="Average 2019 trial"></s>` : ""}</div>
      <div class="meter-key"><span>0%</span>${avg != null ? `<span>amber line: average 2019 trial, ${pct(avg)}</span>` : ""}<span>100%</span></div>
    </div>

    <div class="panel">
      <h2>Why the model says ${pct(p)}</h2>
      ${r.declined
        ? `<p class="note">${esc(r.decline_reason || "Too few close past trials stopped to explain this estimate with confidence, so the agent does not guess at reasons.")}</p>`
        : `<p class="summary">${esc(r.summary)}</p>`}
      <div class="drivers">
        <div><b>Similar past trials</b>${pct(sim.pool_stop_rate)} of the ${esc(sim.pool_size ?? 100)} most similar stopped early.</div>
        ${up.length ? `<div><b>Raises the estimate</b>${esc(up.join(", "))}</div>` : ""}
        ${down.length ? `<div><b>Lowers it</b>${esc(down.join(", "))}</div>` : ""}
      </div>
    </div>

    ${reasons ? `<div class="panel"><h2>Likely reasons, with evidence</h2><ol class="reasons">${reasons}</ol></div>` : ""}
    ${factors ? `<div class="panel"><h2>Design differences that matter</h2><ul class="plain">${factors}</ul></div>` : ""}
    ${sugg ? `<div class="panel"><h2>Worth checking before launch</h2><ul class="plain">${sugg}</ul></div>` : ""}
    ${ev ? `<div class="panel"><h2>Closest past trials that stopped</h2><div class="wrap"><table class="ev"><tbody>${ev}</tbody></table></div></div>` : ""}

    <div class="panel">
      <p class="meta">Written by ${esc(r.writer || "code only")}${r.generated_at ? ` on ${esc(String(r.generated_at).slice(0, 10))}` : ""}. Data version ${esc(r.data_version || "")}.</p>
      <div id="outcome" style="margin-top:8px"><button class="linkbtn" id="reveal">What actually happened to this trial?</button></div>
    </div>`;

  $("#watch").addEventListener("click", () => watch(r));
  $("#watch").title = replayOn ? "Replays the saved run step by step (no Claude call)" : "Runs the agent live with Claude and writes a new report";
  $("#reveal").addEventListener("click", async () => {
    try {
      const o = await getJSON(`/api/outcome/${r.nct_id}`);
      const stopped = ["TERMINATED", "WITHDRAWN", "SUSPENDED"].includes(o.overall_status);
      $("#outcome").innerHTML = `<p style="margin:0">${esc(words(o.overall_status || "Unknown"))}${stopped ? (o.why_stopped ? `. Recorded reason: <q>${esc(o.why_stopped)}</q>` : ".") : ", it ran to completion."}</p>`;
    } catch { $("#outcome").innerHTML = "<p style=\"margin:0\">Could not load the outcome.</p>"; }
  });
  if (window.innerWidth < 900) window.scrollTo({ top: $("#out").offsetTop - 16, behavior: "smooth" });
  else window.scrollTo({ top: 0, behavior: "smooth" });
}

const rp = $("#replay");
rp.checked = replayOn;
rp.addEventListener("change", () => {
  replayOn = rp.checked;
  try { localStorage.setItem("ts-replay", replayOn ? "1" : "0"); } catch { /* ignore */ }
  route();
});

renderExamples();
loadMeta().then(route);

