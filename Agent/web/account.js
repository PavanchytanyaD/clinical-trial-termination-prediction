"use strict";

// /signin, /signup, /forgot and /account: one page, the path picks the view.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const params = new URLSearchParams(location.search);
  // Only same-site paths are followed after signing in.
  const raw = params.get("next") || "";
  const next = /^\/(?!\/)[^\s\\]*$/.test(raw) ? raw : "/#analyze";

  const TITLES = { signin: "Sign in", signup: "Create an account", forgot: "Forgot password", account: "Your account", signedout: "Signed out" };
  function view(name) {
    document.querySelectorAll("[data-view]").forEach((s) => { s.hidden = s.dataset.view !== name; });
    document.title = `${TITLES[name]} · TrialSight`;
    const first = $(`[data-view="${name}"] input`);
    if (first && name !== "account") first.focus();
  }

  // Links between sign-in and sign-up keep the page to return to.
  document.querySelectorAll("[data-keep-next]").forEach((a) => {
    if (raw) a.href = `${a.getAttribute("href")}?next=${encodeURIComponent(next)}`;
  });

  async function post(url, body) {
    const r = await fetch(url, {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await r.json(); } catch { /* no body */ }
    if (!r.ok) {
      const d = data.detail;
      const msg = typeof d === "string" ? d : r.status === 422 ? "Check the email and password." : `Something went wrong (${r.status}). Try again.`;
      throw new Error(msg);
    }
    return data;
  }

  function wire(name, url, check, done) {
    const form = $(`[data-form="${name}"]`);
    const msg = $(".form-msg", form), btn = $("button[type=submit]", form);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const body = Object.fromEntries(new FormData(form));
      const problem = check(body);
      msg.classList.remove("ok");
      if (problem) { msg.textContent = problem; return; }
      msg.textContent = "";
      btn.disabled = true;
      try { done(await post(url, body), form, msg); }
      catch (err) { msg.textContent = err.message; }
      finally { btn.disabled = false; }
    });
  }

  const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  const checkCreds = (b) => (!EMAIL.test((b.email || "").trim()) ? "Enter a valid email address."
    : (b.password || "").length < 8 ? "The password needs at least 8 characters." : null);
  const goNext = () => { location.href = next; };

  wire("signin", "/api/auth/signin", (b) => (!EMAIL.test((b.email || "").trim()) ? "Enter a valid email address." : !b.password ? "Enter your password." : null), goNext);
  wire("signup", "/api/auth/signup", checkCreds, goNext);
  wire("password", "/api/auth/password", (b) => (!b.current ? "Enter your current password." : (b.new || "").length < 8 ? "The new password needs at least 8 characters." : null),
    (_, form, msg) => { form.reset(); msg.textContent = "Password changed. Other devices are signed out."; msg.classList.add("ok"); });

  $("#signout").addEventListener("click", async () => {
    try { await post("/api/auth/signout"); } catch { /* the cookie is cleared anyway */ }
    history.replaceState(null, "", "/account");
    view("signedout");
    const a = document.getElementById("acct");
    a.classList.remove("in"); a.href = "/signin"; a.querySelector(".acct-t").textContent = "Sign in"; a.setAttribute("aria-label", "Sign in"); a.removeAttribute("title");
  });

  const path = location.pathname.replace(/\/$/, "").slice(1) || "signin";
  window.tsUser.then((u) => {
    if (path === "account") {
      if (!u.signed_in) { location.replace("/signin?next=/account"); return; }
      $("#acct-email").textContent = u.email;
      view("account");
    } else if (u.signed_in && (path === "signin" || path === "signup")) {
      $("#acct-email").textContent = u.email;
      view("account");
    } else view(TITLES[path] ? path : "signin");
  });
})();
