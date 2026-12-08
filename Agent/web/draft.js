"use strict";

// "Enter trial details": a form with every input the model uses, rendered
// from /api/draft/form. It can be filled from an example, an NCT number or a
// protocol PDF; the result opens in the same pop-up as a registered trial.
// Uses the helpers of app.js (loaded first).

(() => {
  const tabs = { nct: $("#tabNct"), form: $("#tabForm") };
  const panes = { nct: $("#paneNct"), form: $("#paneForm") };
  const formEl = $("#draftForm");
  let spec = null, fields = {}, source = "manual", loaded = false;

  // ---------- the toggle ----------
  function setMode(mode, focus) {
    for (const k of ["nct", "form"]) {
      const on = k === mode;
      tabs[k].setAttribute("aria-selected", String(on));
      tabs[k].tabIndex = on ? 0 : -1;
      panes[k].hidden = !on;
    }
    try { localStorage.setItem("ts-mode", mode); } catch { /* ignore */ }
    if (mode === "form") load();
    if (focus) tabs[mode].focus();
  }
  tabs.nct.addEventListener("click", () => setMode("nct"));
  tabs.form.addEventListener("click", () => setMode("form"));
  $(".seg").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft")
      setMode(tabs.nct.getAttribute("aria-selected") === "true" ? "form" : "nct", true);
  });

  // ---------- the form ----------
  const id = (k) => `df-${k}`;
  const ROWS = { brief_summary: 4, detailed_description: 6, inclusion: 6, exclusion: 5, outcomes: 5 };
  const WIDE = new Set(["textarea", "multi", "lines"]);

  function field(f) {
    const help = f.help ? `<p class="dhelp" id="${id(f.key)}-h">${esc(f.help)}</p>` : "";
    const desc = f.help ? ` aria-describedby="${id(f.key)}-h"` : "";
    let input;
    if (f.kind === "select") {
      input = `<select id="${id(f.key)}" name="${f.key}"${desc}>${f.options.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("")}</select>`;
    } else if (f.kind === "multi") {
      input = `<div class="dchecks" role="group" aria-labelledby="${id(f.key)}-l"${desc}>${f.options.map(([v, l]) =>
        `<label class="dcheck"><input type="checkbox" name="${f.key}" value="${esc(v)}"><span>${esc(l)}</span></label>`).join("")}</div>`;
      return `<div class="df wide" data-key="${f.key}"><span class="lab" id="${id(f.key)}-l">${esc(f.label)}<span class="pdf-tag">From PDF</span></span>${input}${help}</div>`;
    } else if (f.kind === "check") {
      return `<div class="df" data-key="${f.key}"><label class="dcheck dcheck-one"><input type="checkbox" id="${id(f.key)}" name="${f.key}"${desc}><span>${esc(f.label)}</span><span class="pdf-tag">From PDF</span></label>${help}</div>`;
    } else if (f.kind === "textarea" || f.kind === "lines") {
      const count = ["inclusion", "exclusion"].includes(f.key) ? `<span class="dcount" id="${id(f.key)}-n"></span>` : "";
      input = `<textarea id="${id(f.key)}" name="${f.key}" rows="${ROWS[f.key] || 3}"${desc}></textarea>${count}`;
    } else if (f.kind === "number") {
      input = `<input type="number" id="${id(f.key)}" name="${f.key}" min="0" step="${/age/.test(f.key) ? "any" : "1"}" inputmode="decimal"${desc}>`;
    } else if (f.kind === "date") {
      input = `<input id="${id(f.key)}" name="${f.key}" placeholder="YYYY-MM-DD" maxlength="10" inputmode="numeric"${desc}>`;
    } else {
      input = `<input id="${id(f.key)}" name="${f.key}" maxlength="1000"${desc}>`;
    }
    const wide = WIDE.has(f.kind) || ["official_title", "brief_title", "lead_sponsor"].includes(f.key) ? " wide" : "";
    return `<div class="df${wide}" data-key="${f.key}"><label class="lab" for="${id(f.key)}">${esc(f.label)}<span class="pdf-tag">From PDF</span></label>${input}${help}</div>`;
  }

  function render() {
    formEl.innerHTML = spec.groups.map((g) => `
      <fieldset class="card dgroup">
        <legend>${esc(g.group)}</legend>
        <div class="dgrid">${g.fields.map((f) => field(f)).join("")}</div>
      </fieldset>`).join("") + `
      <div class="draft-actions">
        <button type="submit" class="btn btn-primary">Score this trial</button>
        <button type="button" class="btn btn-quiet" id="dReset">Start over</button>
        <p class="hint" id="dError" role="alert"></p>
      </div>`;
    $("#dReset").addEventListener("click", () => { fill(spec.defaults, "manual"); hintTop(""); });
    formEl.addEventListener("input", (e) => {
      const box = e.target.closest(".df");
      if (box) box.classList.remove("from-pdf");
      if (["df-inclusion", "df-exclusion"].includes(e.target.id)) counts();
    });
  }

  const lines = (t) => String(t || "").split("\n").map((x) => x.trim()).filter(Boolean);
  function counts() {
    for (const k of ["inclusion", "exclusion"]) {
      const n = lines($(`#${id(k)}`).value).length;
      $(`#${id(k)}-n`).textContent = n ? `${n} ${k} criteri${n === 1 ? "on" : "a"}` : "";
    }
  }

  function setField(k, v) {
    const f = fields[k];
    if (!f) return;
    if (f.kind === "multi") {
      const on = new Set(v || []);
      $$(`input[name="${k}"]`, formEl).forEach((c) => { c.checked = on.has(c.value); });
    } else if (f.kind === "check") {
      $(`#${id(k)}`).checked = !!v;
    } else if (f.kind === "lines") {
      $(`#${id(k)}`).value = Array.isArray(v) ? v.join("\n") : (v ?? "");
    } else {
      $(`#${id(k)}`).value = v ?? "";
    }
  }
  function fill(values, src, highlight = []) {
    for (const k of Object.keys(fields)) setField(k, values[k] ?? spec.defaults[k]);
    formEl.dataset.split = values.criteria_split === false ? "0" : "1";
    $$(".df", formEl).forEach((b) => b.classList.toggle("from-pdf", highlight.includes(b.dataset.key)));
    source = src;
    if (src !== "example") $("#dExample").value = "";
    counts();
    $("#dError").textContent = "";
  }
  function read() {
    const out = { criteria_split: formEl.dataset.split !== "0" };
    for (const [k, f] of Object.entries(fields)) {
      if (f.kind === "multi") out[k] = [...$$(`input[name="${k}"]:checked`, formEl)].map((c) => c.value);
      else if (f.kind === "check") out[k] = $(`#${id(k)}`).checked;
      else if (f.kind === "lines") out[k] = lines($(`#${id(k)}`).value);
      else out[k] = $(`#${id(k)}`).value.trim();
    }
    return out;
  }

  async function load() {
    if (loaded) return;
    loaded = true;
    try { spec = await getJSON("/api/draft/form"); }
    catch { loaded = false; hintTop("The form could not be loaded. Try again in a moment.", true); return; }
    for (const g of spec.groups) for (const f of g.fields) fields[f.key] = f;
    render();
    fill(spec.defaults, "manual");
    $("#dExample").insertAdjacentHTML("beforeend", spec.examples.map((x) => `<option value="${x.nct_id}">${esc(x.title)} (${x.nct_id})</option>`).join(""));
    const p = spec.pdf;
    $("#dPdfHint").textContent = p.enabled
      ? `AI reads the PDF and fills only what it states; check the highlighted fields. Up to ${p.per_day} a day, ${p.max_mb} MB and ${p.max_pages} pages. The file is not kept.`
      : "Reading PDFs needs Claude, which is off on this server.";
    $("#dPdf").disabled = !p.enabled;
  }

  function hintTop(text, err = false) {
    const h = $("#dHint");
    h.textContent = text;
    h.classList.toggle("err", err);
  }

  // ---------- prefill ----------
  async function prefill(nct, src) {
    hintTop(`Reading ${nct} from ClinicalTrials.gov…`);
    try {
      const r = await getJSON(`/api/draft/prefill/${nct}`);
      fill(r.draft, src);
      hintTop(`Filled with ${nct} from ClinicalTrials.gov. Edit any field, then score it.`);
    } catch (e) {
      if (e.status !== 401) hintTop(e.detail || "That trial could not be read. Try again in a moment.", true);
    }
  }
  $("#dExample").addEventListener("change", (e) => { if (e.target.value) prefill(e.target.value, "example"); });
  $("#dNctForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const nct = $("#dNct").value.trim().toUpperCase();
    if (!NCT.test(nct)) { hintTop("An NCT number looks like NCT04209790: NCT and eight digits.", true); return; }
    $("#dExample").value = "";
    prefill(nct, "example");
  });

  $("#dPdf").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const p = spec.pdf;
    if (file.type && file.type !== "application/pdf") { hintTop("Choose a PDF file.", true); return; }
    if (file.size > p.max_mb * 1048576) { hintTop(`The PDF is larger than ${p.max_mb} MB.`, true); return; }
    hintTop(`Reading ${file.name}… this takes up to a minute.`);
    $("#dPdf").disabled = true;
    try {
      const r = await fetch("/api/draft/pdf", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/pdf" }, body: file });
      if (r.status === 401) return toSignIn();
      const body = await r.json().catch(() => ({}));
      if (!r.ok) { hintTop(body.detail || `The PDF could not be read (${r.status}).`, true); return; }
      fill({ ...spec.defaults, ...body.values }, "pdf", body.filled);
      const n = body.filled.length;
      hintTop(n ? `Filled ${n} field${n === 1 ? "" : "s"} from the PDF (highlighted). Check them and fill in the rest before scoring. ${body.uses_left_today} PDF${body.uses_left_today === 1 ? "" : "s"} left today.`
        : "The PDF did not state any of the form's fields clearly, so nothing was filled.", !n);
      const first = $(".df.from-pdf", formEl);
      if (first) first.scrollIntoView({ block: "center", behavior: "smooth" });
    } catch { hintTop("The upload failed. Try again in a moment.", true); }
    finally { $("#dPdf").disabled = !spec.pdf.enabled; }
  });

  // ---------- score ----------
  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    const err = $("#dError"), btn = $('button[type="submit"]', formEl);
    err.textContent = "";
    btn.disabled = true;
    try {
      const r = await fetch("/api/draft/score", {
        method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft: read(), source }),
      });
      if (r.status === 401) return toSignIn();
      const body = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = body.detail;
        err.textContent = typeof d === "string" ? d : "Check the form and try again.";
        return;
      }
      currentDraft = { id: body.draft_id, draft: body.draft, result: body };
      renderDraft(body);
    } catch { err.textContent = "The service did not answer. Try again in a moment."; }
    finally { btn.disabled = false; }
  });

  let mode = "nct";
  try { mode = localStorage.getItem("ts-mode") === "form" ? "form" : "nct"; } catch { /* ignore */ }
  setMode(mode);
})();

// The result of a typed-in trial, in the pop-up: the score as for a
// registered trial, labelled with its source, then the agent.
function renderDraft(l, message) {
  const label = l.source === "pdf" ? "From PDF" : "Entered by you";
  openModal(l.draft_id, "Your trial");
  const s = l.score || {}, d = l.design || {};
  const p = Math.max(0, Math.min(1, s.probability || 0));
  const facts = [phase(l.phase), l.lead_sponsor, l.conditions].filter(Boolean);
  const yn = (v) => (v == null ? null : v ? "Yes" : "No");
  const num = (v) => (v == null ? null : Number(v).toLocaleString());
  const design = [
    ["Arms", d.n_arms_missing ? null : num(d.n_arms)], ["Randomized", yn(d.allocation_randomized)],
    ["Blinding", d.masking_missing ? null : d.masking_none ? "None (open label)" : d.n_masked_roles ? `${num(d.n_masked_roles)} roles masked` : "Masked"],
    ["Monitoring committee", yn(d.has_dmc)], ["Healthy volunteers", yn(d.healthy_volunteers)],
    ["Inclusion / exclusion criteria", `${num(d.n_inclusion)} / ${num(d.n_exclusion)}`],
    ["Primary / secondary outcomes", `${num(d.n_primary_outcomes)} / ${num(d.n_secondary_outcomes)}`],
    ["Interventions", num(d.n_interventions)],
  ].filter(([, v]) => v != null);
  out.innerHTML = `
    <div class="card t-head">
      <p class="t-src"><span class="src-tag${l.source === "pdf" ? " pdf" : ""}">${label}</span></p>
      <h3 class="t-title">${esc(l.title)}</h3>
      ${facts.length ? `<ul class="t-facts">${facts.map((f) => `<li title="${esc(f)}">${esc(f)}</li>`).join("")}</ul>` : ""}
    </div>
    ${riskCard(p, bandOf(s.band), l.index_stop_rate, `<p class="live-label"><span class="live-dot" aria-hidden="true"></span>${l.source === "pdf" ? "Score from your PDF" : "Score from your details"}</p>`)}
    <div class="card sec">
      <h3>The trial</h3>
      ${l.summary ? `<p class="t-sum clamp" id="tsum">${esc(l.summary)}</p><button type="button" class="link-btn" id="tsumMore" hidden>Show the full summary</button>` : ""}
      ${design.length ? `<dl class="design">${design.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>` : ""}
    </div>
    <div id="gateSlot"></div>
    <div class="card enroll" id="enroll" aria-live="polite"></div>`;
  const sum = $("#tsum"), more = $("#tsumMore");
  if (sum && sum.scrollHeight > sum.clientHeight + 2) {
    more.hidden = false;
    more.addEventListener("click", () => {
      const clamped = sum.classList.toggle("clamp");
      more.textContent = clamped ? "Show the full summary" : "Show less";
    });
  }
  offer(l.draft_id, message || null, $("#gateSlot"));
  if (message) $("#gateSlot").scrollIntoView({ block: "center" });
  enrollBox(l.draft_id, l.conditions);
  toTop();
}
