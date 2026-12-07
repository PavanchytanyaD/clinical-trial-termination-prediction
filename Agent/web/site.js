"use strict";

// Shared bits for pages without the analyzer (the About page): the light/dark
// switch, the bar's border once scrolled, the Replay switch in the footer, and
// the live numbers from /api/meta.
const $ = (s) => document.querySelector(s);
const pct = (x) => `${Math.round(x * 100)}%`;

const darkNow = () => document.documentElement.dataset.theme === "dark" ||
  (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
const themeLabel = () => $("#theme").setAttribute("aria-label", darkNow() ? "Switch to light mode" : "Switch to dark mode");
$("#theme").addEventListener("click", () => {
  const next = darkNow() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("ts-theme", next); } catch { /* ignore */ }
  themeLabel();
});
themeLabel();

const nav = $("#nav");
const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 8);
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();

document.querySelectorAll(".replay-input").forEach((inp) => {
  try { const v = localStorage.getItem("ts-replay"); inp.checked = v === null ? true : v === "1"; } catch { inp.checked = true; }
  inp.addEventListener("change", () => { try { localStorage.setItem("ts-replay", inp.checked ? "1" : "0"); } catch { /* ignore */ } });
});

fetch("/api/meta").then((r) => (r.ok ? r.json() : null)).then((meta) => {
  if (!meta) return;
  const ev = meta.evaluation || {};
  const vals = {
    data_version: meta.data_version,
    citation_validity: ev.citation_validity != null && pct(ev.citation_validity),
    grounding: ev.grounding != null && pct(ev.grounding),
    reason_match: ev.reason_match != null && pct(ev.reason_match),
    declined: ev.n_declined != null && ev.n_trials && `${ev.n_declined} of ${ev.n_trials}`,
  };
  document.querySelectorAll("[data-meta]").forEach((el) => { const v = vals[el.dataset.meta]; if (v) el.textContent = v; });
  const model = [meta.model?.name, meta.model_version && `registry version ${meta.model_version}`].filter(Boolean).join(", ");
  $("#foot").textContent = `Serving data version ${meta.data_version}${model ? `, model ${model}` : ""}, with ${(meta.index_trials || 0).toLocaleString()} past trials indexed.`;
}).catch(() => {});
