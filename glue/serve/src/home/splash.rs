//! The page shown at /open/<id>/ while the model is not up yet: a spinner and "please wait while the model is loaded",
//! answered at once instead of the browser waiting on a blank tab for the whole load (user 2026-12-12). The door starts
//! the load (`load_async`); the page asks `internal_api/ready` (this door's, not the model's server) every second and
//! reloads itself when the model answers, so the model's own page comes up in its place. A failed load is shown with
//! its message and a button to try again.

/// HTML-escaped text
fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

/// The splash page for model `id` (`about`: its registry description, shown small; may be empty)
pub(super) fn page(id: &str, about: &str) -> String {
    PAGE.replace("{ID}", &esc(id)).replace("{ABOUT}", &esc(about))
}

/// The page for /open/<id>/ when no registered model has that id, for a browser (an API client still gets the JSON
/// error): says so plainly instead of a raw `{"error": ...}`. `card`: the card's title when a model card has that id
/// but it was never registered (2026-12-12: auk-int8, breeze-tts-2-q4, ming3-tts-int8 had cards, no entry) - the
/// command that adds it is shown.
pub(super) fn missing(id: &str, card: Option<&str>) -> String {
    let what = match card {
        Some(title) => format!(
            "<p>{} has a model card ({}) but is not registered on this box, so it has no page yet.</p><p class=\"about\">To add it: <code>nextsycl models pull {}</code></p>",
            esc(id),
            esc(title),
            esc(id)
        ),
        None => format!("<p>No model called {} is registered here.</p>", esc(id)),
    };
    MISSING.replace("{ID}", &esc(id)).replace("{WHAT}", &what)
}

const MISSING: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{ID}: not registered</title>
<style>
:root { --bg: #f6f7f9; --fg: #1b1f24; --muted: #5b6470; --accent: #1f6feb; --card: #fff; }
@media (prefers-color-scheme: dark) { :root { --bg: #0f1115; --fg: #e6e8eb; --muted: #9aa3ad; --accent: #4c8dff; --card: #171a20; } }
body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: var(--bg); color: var(--fg);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 16px; box-sizing: border-box; }
main { background: var(--card); border-radius: 12px; padding: 32px 28px; max-width: 520px; width: 100%; text-align: center;
       box-shadow: 0 1px 3px rgba(0,0,0,.12); }
h1 { font-size: 18px; margin: 0 0 12px; word-break: break-all; }
.about { color: var(--muted); font-size: 13px; }
code { font-size: 13px; }
a { color: var(--accent); }
</style></head><body><main>
<h1>{ID}</h1>
{WHAT}
<p><a href="/">Back to the models</a></p>
</main></body></html>
"#;

const PAGE: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{ID}: loading</title>
<style>
:root { --bg: #f6f7f9; --fg: #1b1f24; --muted: #5b6470; --accent: #1f6feb; --track: #d8dde3; --err: #b42318; --card: #fff; }
@media (prefers-color-scheme: dark) { :root { --bg: #0f1115; --fg: #e6e8eb; --muted: #9aa3ad; --accent: #4c8dff; --track: #2a2f37; --err: #ff6b5e; --card: #171a20; } }
* { box-sizing: border-box; }
body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: var(--bg); color: var(--fg);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 16px; }
main { background: var(--card); border-radius: 12px; padding: 32px 28px; max-width: 520px; width: 100%; text-align: center;
       box-shadow: 0 1px 3px rgba(0,0,0,.12); }
.spin { width: 48px; height: 48px; margin: 0 auto 20px; border-radius: 50%; border: 4px solid var(--track);
        border-top-color: var(--accent); animation: r 0.9s linear infinite; }
@keyframes r { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .spin { animation-duration: 3s; } }
h1 { font-size: 18px; margin: 0 0 6px; font-weight: 600; }
.id { font-family: ui-monospace, monospace; font-size: 13px; color: var(--muted); word-break: break-all; }
.about { color: var(--muted); font-size: 13px; margin: 10px 0 0; }
.state { margin-top: 16px; font-size: 14px; color: var(--muted); min-height: 1.5em; }
.err { color: var(--err); white-space: pre-wrap; text-align: left; font-size: 13px; margin-top: 16px; }
button { margin-top: 16px; font: inherit; padding: 8px 16px; border-radius: 8px; border: 0; background: var(--accent); color: #fff; cursor: pointer; }
.hidden { display: none; }
</style></head>
<body><main>
<div class="spin" id="spin" role="progressbar" aria-label="loading"></div>
<h1 id="title">Please wait while the model is loaded…</h1>
<div class="id">{ID}</div>
<p class="about">{ABOUT}</p>
<div class="state" id="state" aria-live="polite">starting</div>
<div class="err hidden" id="err"></div>
<button type="button" class="hidden" id="again">Try again</button>
</main>
<script>
(() => {
  const t0 = Date.now();
  const $ = (id) => document.getElementById(id);
  const secs = () => Math.round((Date.now() - t0) / 1000) + " s";
  let failed = false;
  async function ask(method) {
    const r = await fetch("internal_api/ready", { method, cache: "no-store" });
    return r.json();
  }
  function fail(msg) {
    failed = true;
    $("spin").classList.add("hidden");
    $("title").textContent = "The model did not load";
    $("err").textContent = msg;
    $("err").classList.remove("hidden");
    $("again").classList.remove("hidden");
    $("state").textContent = "";
  }
  async function poll() {
    if (failed) return;
    try {
      const s = await ask("GET");
      if (s.up) { $("state").textContent = "ready: opening the page"; location.reload(); return; }
      if (s.error && !s.loading) { fail(s.error); return; }
      $("state").textContent = (s.loading ? "loading" : (s.waiting || "waiting for room on its card")) + " · " + secs();
      if (!s.loading) await ask("POST");
    } catch (e) {
      $("state").textContent = "the server does not answer yet · " + secs();
    }
    setTimeout(poll, 1000);
  }
  $("again").addEventListener("click", async () => {
    failed = false;
    $("spin").classList.remove("hidden");
    $("title").textContent = "Please wait while the model is loaded…";
    $("err").classList.add("hidden");
    $("again").classList.add("hidden");
    try { const s = await ask("POST"); if (s.error) { fail(s.error); return; } } catch (e) { /* poll says */ }
    poll();
  });
  poll();
})();
</script>
</body></html>
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn the_splash_names_its_model_escaped_and_asks_the_door() {
        let p = super::page("a<b", "x & y");
        assert!(p.contains("a&lt;b") && !p.contains("a<b"));
        assert!(p.contains("x &amp; y"));
        assert!(p.contains("Please wait while the model is loaded"));
        assert!(p.contains(r#"fetch("internal_api/ready""#), "relative: under /open/<id>/");
    }

    #[test]
    fn an_unregistered_id_gets_a_page_that_says_so() {
        let p = super::missing("auk-int8", Some("AuK <int8>"));
        assert!(p.contains("not registered") && p.contains("nextsycl models pull auk-int8"));
        assert!(p.contains("AuK &lt;int8&gt;") && !p.contains("<int8>"));
        let q = super::missing("x<y", None);
        assert!(q.contains("x&lt;y") && !q.contains("x<y") && q.contains("No model called"));
    }
}
