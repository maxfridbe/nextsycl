//! Restart when idle, and drain-and-shutdown: serve asked to end itself at the first idle moment so systemd
//! (Restart=always) starts it on the new binary - a deployer no longer polls system.busy and kills it.
//!
//! `system.restart_when_idle` leaves the box open: new work is taken, serve ends at the first gap. `system.drain_and_shutdown`
//! refuses NEW work from the call (503 `draining`, Retry-After; what maintenance refuses: maint::starts_work), lets
//! what runs finish, then ends. Both end through the same path as `system.restart serve` (config.rs: exit 0 after the
//! answer; the servers serve started stay up, as they do on that path).
//!
//! The decisions are pure functions (`step`, `refuses`) so tests pin them without a box.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use super::api::rpc_error;
use super::maint::starts_work;
use super::Home;
use crate::http::{self, Conn, Request};

/// What was asked
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// end at the first idle gap; new work still taken
    WhenIdle,
    /// refuse new work, finish what runs, end
    Drain,
}

/// Consecutive idle looks needed before serve ends: a request that just arrived is not cut off
pub(super) const IDLE_LOOKS: u32 = 2;
/// Seconds between looks
const TICK: Duration = Duration::from_secs(2);
/// Retry-After for work refused while draining
pub(super) const RETRY_AFTER_S: u64 = 60;

/// One look: the idle looks in a row after it, and whether serve ends now
pub(super) fn step(mode: Mode, busy: bool, idle_looks: u32) -> (u32, bool) {
    if mode == Mode::Off || busy {
        return (0, false);
    }
    let n = idle_looks + 1;
    (n, n >= IDLE_LOOKS)
}

/// Whether a request is refused: only a drain, and only what starts work
pub(super) fn refuses(mode: Mode, starts_work: bool) -> bool {
    mode == Mode::Drain && starts_work
}

#[derive(Default)]
struct State {
    mode: Option<Mode>,
    idle: u32,
    ending: bool,
}

/// The request and its looks
#[derive(Default)]
pub(super) struct Gate {
    st: Mutex<State>,
    wake: Condvar,
}

impl Gate {
    pub(super) fn mode(&self) -> Mode {
        self.st.lock().unwrap().mode.unwrap_or(Mode::Off)
    }

    /// Something finished: look now instead of at the next tick
    pub(super) fn poke(&self) {
        self.wake.notify_all();
    }
}

fn openai_refused(method: &str, path: &str) -> bool {
    super::maint::openai_starts_work(method, path)
}

impl Home {
    /// system.restart_when_idle / system.drain_and_shutdown {cancel}: set (or clear) the request; answers at once
    pub(super) fn restart_ask(self: &Arc<Self>, mode: Mode, b: &Value) -> Result<Value, (u16, String)> {
        let cancel = b["cancel"] == true;
        {
            let mut s = self.restart.st.lock().unwrap();
            if s.ending {
                return Err((409, "serve is already ending for a restart".into()));
            }
            s.mode = Some(if cancel { Mode::Off } else { mode });
            s.idle = 0;
        }
        eprintln!("{}", if cancel { "restart request cancelled".to_string() } else { format!("{} requested", if mode == Mode::Drain { "drain and shutdown" } else { "restart when idle" }) });
        self.restart.poke();
        Ok(self.restart_view())
    }

    /// {pending, draining, busy, reasons}
    pub(crate) fn restart_view(&self) -> Value {
        let b = self.busy(&self.models());
        let m = self.restart.mode();
        json!({"pending": m != Mode::Off, "draining": m == Mode::Drain, "busy": b["busy"], "reasons": b["reasons"]})
    }

    /// The request as system.busy and the status show it
    pub(super) fn restart_flags(&self) -> (bool, bool) {
        let m = self.restart.mode();
        (m != Mode::Off, m == Mode::Drain)
    }

    /// A request a drain refuses, answered (true): /rpc in its envelope (error.status 503), /v1 as an OpenAI error,
    /// both with Retry-After
    pub(super) fn drain_refused(&self, s: &mut Conn, req: &Request) -> bool {
        let rpc = req.path.strip_prefix("/rpc/");
        let starts = match rpc {
            Some(m) => starts_work(m),
            None => openai_refused(&req.method, &req.path),
        };
        if !refuses(self.restart.mode(), starts) {
            return false;
        }
        let m = "this server is draining for a restart: it takes no new work; try again shortly";
        let retry = format!("Retry-After: {RETRY_AFTER_S}\r\nCache-Control: no-cache\r\n");
        let (st, body) = match rpc {
            Some(method) => {
                let mut e = rpc_error(method, 503, Some("draining"), m);
                e["retry_after_s"] = json!(RETRY_AFTER_S);
                (200, json!({"ok": false, "error": e}))
            }
            None => (503, json!({"error": {"message": m, "type": "draining", "code": "draining"}})),
        };
        http::respond_bytes(s, st, "application/json", body.to_string().as_bytes(), &retry);
        true
    }

    /// The looking loop (started with the page): every tick, and when poked, while a request stands
    pub(super) fn restart_loop(self: &Arc<Self>) {
        loop {
            {
                let g = self.restart.st.lock().unwrap();
                let _ = self.restart.wake.wait_timeout(g, TICK).unwrap();
            }
            let mode = self.restart.mode();
            if mode == Mode::Off {
                continue;
            }
            let busy = self.busy(&self.models())["busy"] == true;
            let go = {
                let mut s = self.restart.st.lock().unwrap();
                // cancelled while looking
                if s.mode.unwrap_or(Mode::Off) == Mode::Off || s.ending {
                    continue;
                }
                let (n, go) = step(mode, busy, s.idle);
                s.idle = n;
                if go {
                    s.ending = true;
                }
                go
            };
            if go {
                eprintln!("restart: idle, ending for systemd to start serve again");
                self.save_state();
                // the path system.restart serve takes: exit 0 after a moment, Restart=always starts it again
                let _ = self.restart("serve");
                return;
            }
        }
    }
}

use std::sync::Arc;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_after_two_idle_looks_in_a_row() {
        let (n, go) = step(Mode::WhenIdle, false, 0);
        assert_eq!((n, go), (1, false));
        assert_eq!(step(Mode::WhenIdle, false, n), (2, true));
        assert_eq!(step(Mode::Drain, false, 1), (2, true));
    }

    #[test]
    fn busy_resets_and_off_never_ends() {
        assert_eq!(step(Mode::WhenIdle, true, 1), (0, false));
        assert_eq!(step(Mode::Drain, true, 5), (0, false));
        assert_eq!(step(Mode::Off, false, 5), (0, false));
        // idle, busy, idle: not two in a row
        let (a, _) = step(Mode::WhenIdle, false, 0);
        let (b, g) = step(Mode::WhenIdle, true, a);
        assert!(!g);
        assert_eq!(step(Mode::WhenIdle, false, b), (1, false));
    }

    #[test]
    fn only_a_drain_refuses_only_work() {
        assert!(refuses(Mode::Drain, starts_work("llm.chat")) && refuses(Mode::Drain, starts_work("image.generate")) && refuses(Mode::Drain, starts_work("system.load")));
        assert!(!refuses(Mode::Drain, starts_work("system.busy")) && !refuses(Mode::Drain, starts_work("system.restart_when_idle")) && !refuses(Mode::Drain, starts_work("system.drain_and_shutdown")));
        assert!(!refuses(Mode::WhenIdle, starts_work("llm.chat")) && !refuses(Mode::Off, starts_work("llm.chat")));
        assert!(refuses(Mode::Drain, openai_refused("POST", "/v1/chat/completions")) && !refuses(Mode::Drain, openai_refused("GET", "/v1/models")));
    }
}
