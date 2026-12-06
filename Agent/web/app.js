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
    `<li><a href="#${id}"><span class="id">${id}</span><span class="t">${esc(t)}</span><span class="p">${esc(p)}</span></a></li>`).join("");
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
  else if (!id) { if (running) running.abort(); $("#out").innerHTML = ""; $("#examples").hidden = false; $("#nct").value = ""; hint(DEFAULT_HINT); }
}

// ---------- one trial ----------
async function show(id) {
  if (running) running.abort();
  $("#nct").value = id;
  hint(DEFAULT_HINT);
  $("#examples").hidden = true;
  try {
    render(await getJSON(`/api/report/${id}`));
  } catch (e) {
    if (e.status === 404) offer(id);
    else { $("#out").innerHTML = ""; hint("The service did not answer. Try again in a moment.", true); }
  }
}

function offer(id, message) {
  const needCode = meta?.passcode_required;
  $("#out").innerHTML = `
    <div class="gate">
      <p>${message ? esc(message) : `There is no report for ${id} yet. Writing one takes about a minute.`}</p>
      ${needCode ? `<form id="gate" class="field"><label class="sr-only" for="code">Access code</label>
        <input id="code" type="password" placeholder="Access code" value="${esc(store.get("code") || "")}" style="text-transform:none;font-family:var(--sans)">
        <button type="submit">Write report</button></form>
        <p class="hint">New reports use the team's Claude account, so they need the demo access code.</p>`
      : `<form id="gate"><button class="btn" type="submit">Write report</button></form>`}
    </div>`;
  $("#gate").addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("#code")?.value || "";
    store.set("code", code);
    write(id, code);
  });
}

async function write(id, code) {
  const ctrl = new AbortController();
  running = ctrl;
  const done = new Set();
  let early = null, declined = false;
  const draw = () => {
    const steps = declined ? STEPS.slice(0, 5) : STEPS;
    const next = steps.find(([k]) => !done.has(k));
    $("#out").innerHTML = `
      <ul class="progress">${steps.map(([k, t]) => `<li class="${done.has(k) ? "done" : next && next[0] === k ? "now" : ""}">${esc(t)}</li>`).join("")}</ul>
      ${early ? `<p class="progress-note">Model estimate: ${pct(early.probability)} chance of stopping early. The explanation follows.</p>` : ""}`;
  };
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
function render(r) {
  const s = r.score || {}, sim = r.similar || {}, cc = r.citation_check || {};
  const share = Object.fromEntries((r.themes || []).map((t) => [t.theme, t]));
  const facts = [phase(r.phase), r.lead_sponsor || words(r.sponsor_class), r.conditions, r.registered && `registered ${r.registered}`].filter(Boolean);
  const p = Math.max(0, Math.min(1, s.probability || 0)), avg = sim.index_stop_rate;
  const level = { low: "low", moderate: "moderate", high: "high" }[s.band] || s.band;

  const reasons = (r.likely_reasons || []).map((x) => {
    const sh = share[x.theme];
    return `<li><b>${esc(x.label || words(x.theme))}</b>${sh ? `<span class="sh">${pct(sh.share_similar)} of similar stopped trials</span>` : ""}
      <p>${esc(x.explanation)}</p>
      ${(x.citations || []).length ? `<ul class="cites">${x.citations.map((c) => `<li><a href="${ctgov(c.nct_id)}" target="_blank" rel="noopener">${esc(c.nct_id)}</a><q>${esc(c.quote)}</q></li>`).join("")}</ul>` : ""}</li>`;
  }).join("");
  const factors = (r.risk_factors || []).map((f) => `<li><b>${esc(f.factor)}</b>${esc(f.explanation)}</li>`).join("");
  const sugg = (r.design_suggestions || []).map((x) => `<li>${esc(x)}</li>`).join("");
  const ev = (r.evidence || []).slice(0, 8).map((e) => `<tr>
      <td><a class="mono" href="${ctgov(e.nct_id)}" target="_blank" rel="noopener">${esc(e.nct_id)}</a></td>
      <td>${esc(e.why_stopped)}<span class="sub">${esc(e.brief_title)}</span></td>
      <td>${e.similarity != null ? Number(e.similarity).toFixed(2) : ""}</td></tr>`).join("");
  const up = (s.drivers?.up || []).map((d) => d.element).slice(0, 4);
  const down = (s.drivers?.down || []).map((d) => d.element).slice(0, 3);

  $("#out").innerHTML = `
    <article class="report">
      <p class="r-id">${esc(r.nct_id)}<a href="${ctgov(r.nct_id)}" target="_blank" rel="noopener">Registry record</a></p>
      <h3>${esc(r.title)}</h3>
      <p class="r-facts">${facts.map((f) => `<span>${esc(f)}</span>`).join("")}</p>

      <div class="risk">
        <p class="risk-line"><b>${pct(p)}</b>chance of stopping early, ${esc(level)} risk.</p>
        <div class="meter" role="img" aria-label="${pct(p)} on a scale from 0 to 100%"><i style="width:${(p * 100).toFixed(1)}%"></i>${avg != null ? `<s style="left:${(avg * 100).toFixed(1)}%" title="Average 2019 trial"></s>` : ""}</div>
        <div class="meter-key"><span>0%</span>${avg != null ? `<span>average 2019 trial: ${pct(avg)}</span>` : ""}<span>100%</span></div>
        <ul class="risk-notes">
          <li>${pct(sim.pool_stop_rate)} of the ${esc(sim.pool_size ?? 100)} most similar past trials stopped early.</li>
          ${up.length ? `<li>Raises the estimate: ${esc(up.join(", "))}.</li>` : ""}
          ${down.length ? `<li>Lowers it: ${esc(down.join(", "))}.</li>` : ""}
        </ul>
      </div>

      ${r.declined
        ? `<p class="note">${esc(r.decline_reason || "Too few close past trials stopped to explain this estimate with confidence, so the agent does not guess at reasons.")}</p>`
        : `<p class="summary">${esc(r.summary)}</p>`}

      ${reasons ? `<div class="block"><h4>Likely reasons</h4><ol class="reasons">${reasons}</ol></div>` : ""}
      ${factors ? `<div class="block"><h4>Design differences that matter</h4><ul class="plain">${factors}</ul></div>` : ""}
      ${sugg ? `<div class="block"><h4>Worth checking before launch</h4><ul class="plain">${sugg}</ul></div>` : ""}
      ${ev ? `<div class="block"><h4>Closest past trials that stopped</h4><div class="wrap"><table class="ev"><tbody>${ev}</tbody></table></div></div>` : ""}

      <p class="meta">${r.declined ? "" : `${cc.n_valid ?? 0} of ${cc.n_citations ?? 0} citations checked against the registry. `}Written by ${esc(r.writer || "code only")}${r.reviewed ? ", reviewed against the evidence" : ""}.</p>

      <div class="outcome" id="outcome"><button class="linkbtn" id="reveal">What actually happened to this trial?</button></div>
    </article>`;

  $("#reveal").addEventListener("click", async () => {
    try {
      const o = await getJSON(`/api/outcome/${r.nct_id}`);
      const stopped = ["TERMINATED", "WITHDRAWN", "SUSPENDED"].includes(o.overall_status);
      $("#outcome").innerHTML = `<p>${esc(words(o.overall_status || "Unknown"))}${stopped ? (o.why_stopped ? `. Recorded reason: <q>${esc(o.why_stopped)}</q>` : ".") : ", it ran to completion."}</p>`;
    } catch { $("#outcome").innerHTML = "<p>Could not load the outcome.</p>"; }
  });
  window.scrollTo({ top: $("#out").offsetTop - 24, behavior: "smooth" });
}

renderExamples();
loadMeta().then(route);
