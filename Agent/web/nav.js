"use strict";

// The top bar on every page: it shrinks once the page is scrolled, the
// light/dark switch, and the account button. window.tsUser is a promise of
// {signed_in, email} that the page scripts can wait for.
(() => {
  const nav = document.getElementById("nav");

  // The bar is position: fixed and the page keeps a constant space for it
  // (body padding), so shrinking it never moves the page content. When it
  // was sticky, its height change moved the content, the browser's scroll
  // anchoring moved the scroll position back across the threshold, and the
  // bar flipped between big and small. Two thresholds (shrink past 24px,
  // grow back under 4px) also keep a slow trackpad scroll from flipping it.
  const SHRINK_AT = 24, GROW_AT = 4;
  let small = null, queued = false;
  function update() {
    queued = false;
    const y = window.scrollY;
    const next = small ? y > GROW_AT : y > SHRINK_AT;
    if (next !== small) { small = next; nav.classList.toggle("scrolled", small); }
  }
  const onScroll = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("pageshow", update);
  update();

  // Light or dark, remembered in localStorage (applied in <head> before paint).
  const themeBtn = document.getElementById("theme");
  const darkNow = () => document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  const themeLabel = () => themeBtn.setAttribute("aria-label", darkNow() ? "Switch to light mode" : "Switch to dark mode");
  themeBtn.addEventListener("click", () => {
    const next = darkNow() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("ts-theme", next); } catch { /* ignore */ }
    themeLabel();
  });
  themeLabel();

  // Account: "Sign in" or the signed-in email, linking to /account.
  window.tsUser = fetch("/api/auth/me", { cache: "no-store", credentials: "same-origin" })
    .then((r) => (r.ok ? r.json() : { signed_in: false }))
    .catch(() => ({ signed_in: false }));
  const acct = document.getElementById("acct");
  if (!acct) return;
  window.tsUser.then((u) => {
    const label = acct.querySelector(".acct-t");
    if (u.signed_in) {
      acct.href = "/account";
      acct.classList.add("in");
      label.textContent = u.email;
      acct.setAttribute("aria-label", `Your account (${u.email})`);
      acct.title = u.email;
    } else {
      const next = location.pathname + location.hash;
      acct.href = `/signin${next && next !== "/" ? `?next=${encodeURIComponent(next)}` : ""}`;
    }
  });
})();
