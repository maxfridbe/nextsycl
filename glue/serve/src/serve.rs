//! `nextsycl serve`: an OpenAI-compatible server for one loaded model (what the box's model switch and Open WebUI
//! talk to). /v1/models and /v1/chat/completions are OpenAI's (any OpenAI client may call them: the standard's
//! exception); every other route but /health is internal, under /internal_api/ (docs/api-standard.md).
//!
//! ```text
//! GET  /health                 {"status": "ok"} once the model is loaded
//! GET  /v1/models              the one model
//! GET  /internal_api/status    {"busy": bool, "prompt_cache": ...}
//! POST /v1/chat/completions    messages, max_tokens (none: --max-tokens, else the rest of the context),
//!                              temperature, top_p, stream, reasoning_effort (or
//!                              chat_template_kwargs.reasoning_effort): low | medium | high | max; logprobs, top_logprobs;
//!                              think_budget (both routes): this request's thinking at most that many tokens (the server's
//!                              NS_THINK_BUDGET for it), 0 the thinking closed before it starts (Qwen's non-thinking form)
//!                              (the answer's tokens, as OpenAI's choices[0].logprobs.content); usage.energy_wh;
//!                              logprob_chain: true - each entry also "chain": its logprob chained through the
//!                              attention to this turn's own earlier tokens (see chain_entry), and each
//!                              alternative a "chained_logprob" (decoded one token a pass, no draft block)
//! POST /internal_api/chat      the same for a web page, simpler: {"messages": [{"role", "content", "thinking"?}],
//!                              "effort"?, "max_tokens"?, "temperature"?, "top_p"?, "stream"? (default true)};
//!                              streamed as JSON lines - {"thinking": text} and {"content": text} as they come,
//!                              then {"done": true, "finish", "prompt_tokens", "reused", "generated",
//!                              "read_seconds", "generate_seconds", "tok_s", "energy_wh"}; not streamed, one object
//!                              with "content" and "thinking" beside those; "logprobs": true (+ "top_logprobs")
//!                              adds the answer tokens' entries ("logprobs" on the lines, or all at the end)
//! ```
//!
//! A browser may call these from a page on a loopback origin (http://localhost:*, http://127.0.0.1:*) or one
//! `--cors` names (NS_CORS; * = any): the answers carry the CORS headers, OPTIONS answers the preflight.
//!
//! The same routes and the control ones answer on a Unix socket too (`--socket`; `nextsycl start` puts it in
//! $XDG_RUNTIME_DIR/nextsycl), which the host command line talks to (client.rs), as sycl-h3 talks to h3d:
//!
//! ```text
//! GET  /internal_api/server/status          the model, its GPUs (memory, layers, expert slots), the request running, the cache
//! GET  /internal_api/server/requests        the requests: the running one and the last ones that ended (--keep-requests,
//!                              100 by default); when the model loaded (`loaded_at`) and the last request
//!                              (`last_request_at`: now while one runs, else when the last ended; null: none yet)
//! GET  /internal_api/server/requests/<id>   one of them in full: its settings, messages, timings, previews of its prompt and
//!                              answer
//! GET  /internal_api/server/cache           the prompt cache's checkpoints;  POST /internal_api/server/cache/clear  drops them
//! POST /internal_api/server/shutdown        stop once no request runs (as SIGTERM)
//! ```
//!
//! Up to `--parallel` requests (NS_PARALLEL, default 2) decode together: an engine thread owns that many sessions,
//! reads a new request's prompt into a free one, and steps every active session at once (`Engine::forward_batch`: the
//! weights read once for all of them; each row as its own pass would be) - one active request decodes alone, with
//! the draft block. An engine that decodes pairs (`Engine::pairs`: deepseek41 with NS_DS41_PAIR_SERVE=1) runs two requests
//! decoding together pipelined over its two cards instead (`step_pair`, below). The rest wait in order. The prompt cache (cache.rs, --prompt-cache-mib) keeps the
//! conversation state at three points of every prompt - the end of its first turn (a system prompt other
//! conversations share), the start of its last user turn (an edited or regenerated message), its end (the next turn
//! of the conversation) - and a request mounts the longest cached prefix of its tokens, or continues the live
//! session when that is longer, and reads only the rest. GLM's thinking comes back as `reasoning_content`, the
//! answer as `content`.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::mpsc;
use std::net::TcpListener;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_llm::{Decoder, Engine, Session};

use crate::cache::PromptCache;
use crate::telemetry::Telemetry;
use crate::http::{self, Conn};
use nextsycl_tok::{py_json, Effort, Message, Tokenizer, ToolCall};
use serde_json::{json, Value};

use nextsycl_llm::sampling::{sample, Rng};

pub mod routes;
#[cfg(test)]
mod pair_tests;

/// The chat server's routes, described (`nextsycl gen-api`: docs/api/llm.openapi.yml)
pub fn route_infos() -> Vec<rpcgen::RouteInfo> {
    routes::infos()
}

static STOP: AtomicBool = AtomicBool::new(false);

pub struct Server {
    /// the model's engine (engines/<arch>, chosen by the file's architecture)
    pub engine: Box<dyn Engine>,
    pub tok: Tokenizer,
    /// the model's chat template (its engine's)
    chat: nextsycl_llm::ChatFn,
    pub name: String,
    /// the largest session's context (a request must fit one)
    pub max_ctx: usize,
    /// each session's context
    slot_ctx: Vec<usize>,
    pub default_effort: Effort,
    /// the requests waiting for a session, and the engine's wake-up
    queue: Mutex<VecDeque<Job>>,
    wake: std::sync::Condvar,
    /// requests taken and not yet ended (the stop waits for none)
    inflight: AtomicU64,
    /// the sessions decoding together at most
    parallel: usize,
    /// the tokens a request without max_tokens may make (None: to the end of the context)
    default_max: Option<usize>,
    /// a thinking request's tokens of thought at most (NS_THINK_BUDGET): then `</think>` is its next token, forced, and it
    /// answers - a low-bit model can deliberate without end (XQ: 16,000 words of thought on a drawing, no answer)
    think_budget: Option<usize>,
    /// `</think>` when the vocabulary has it as one token (the budget needs it)
    think_end: Option<u32>,
    /// the prompt cache (the engine thread's while it reads a prompt; status calls only try)
    cache: Mutex<PromptCache>,
    /// each session's tokens held, for status
    live_lens: Mutex<Vec<usize>>,
    started: Instant,
    /// when the model finished loading (Unix seconds), and when the last request ended
    loaded_at: f64,
    last_end: Mutex<Option<f64>>,
    /// the requests running (their JSON rows, updated as they go) and the last `keep` that ended
    running: Mutex<std::collections::BTreeMap<u64, Value>>,
    done: Mutex<VecDeque<Value>>,
    next_id: AtomicU64,
    /// how many ended requests `done` keeps
    keep: usize,
    /// the GPUs' power and temperature
    tele: Arc<Telemetry>,
    /// origins beyond the loopback ones a browser may call from
    cors: Vec<String>,
    /// pair rounds run (`step_pair`) and the tokens they committed, for status
    pair_rounds: AtomicU64,
    pair_tokens: AtomicU64,
    /// NS_SERVE_TOKEN_LOG (a measurement): every committed token as a line `request n token seconds` (seconds since the
    /// server started), and each pair round's start and end as `# pair ...` lines
    token_log: Option<Mutex<std::io::BufWriter<std::fs::File>>>,
    /// NS_SERVE_ADMIT_CHUNK / NS_SERVE_ADMIT_STEPS (speed round 10, default off): a prompt read while another request
    /// decodes goes in pieces, the decoders stepping between them
    admit: Option<Admit>,
}

/// Bounded admission (speed round 10, default off): how a prompt is read while another request decodes. `every`
/// (NS_SERVE_ADMIT_MS, an engine that `yields`): the prompt is read as alone - the same passes - but a pass stops between two
/// of its layers once it has run `every` since the last stop, and the decoders step `steps` rounds there. `chunk`
/// (NS_SERVE_ADMIT_CHUNK): the prompt is read `chunk` tokens at a time and the decoders step `steps` rounds between two
/// pieces (smaller passes: other sums, and each piece reads its experts again). Neither: a prompt of a chunk or less is
/// read at once beside a decode and a longer one in three-chunk groups shared by time, as before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Admit {
    pub chunk: Option<usize>,
    pub every: Option<std::time::Duration>,
    pub steps: usize,
}

impl Admit {
    /// from NS_SERVE_ADMIT_MS (milliseconds of prompt work between two stops), NS_SERVE_ADMIT_CHUNK (tokens a piece) and
    /// NS_SERVE_ADMIT_STEPS (decode rounds at a stop or between pieces, default 1); unset or 0: off
    fn from_env() -> Option<Admit> {
        let n = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|v| *v > 0);
        let (chunk, every) = (n("NS_SERVE_ADMIT_CHUNK"), n("NS_SERVE_ADMIT_MS").map(|ms| std::time::Duration::from_millis(ms as u64)));
        (chunk.is_some() || every.is_some()).then(|| Admit { chunk, every, steps: n("NS_SERVE_ADMIT_STEPS").unwrap_or(1) })
    }
}

/// A session's place while its own is lent out (a prompt read with stops: the steps between its layers own the others)
struct Lent;
impl nextsycl_llm::SessionState for Lent {
    fn pos(&self) -> usize {
        0
    }
    fn max_ctx(&self) -> usize {
        0
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// A chat request, from either API.
/// One message of a request: its role, text, kept thinking, and an assistant turn's tool calls
struct Msg {
    role: String,
    content: String,
    /// the pictures' bytes, in the order of their markers in `content` (a vision engine's)
    images: Vec<Vec<u8>>,
    reasoning: Option<String>,
    calls: Vec<ToolCall>,
}

struct Ask {
    messages: Vec<Msg>,
    /// OpenAI's `tools` (functions the model may call; none when `tool_choice` is "none")
    tools: Vec<Value>,
    /// the same tools as the client wrote them, keys in its order (the request's JSON here has them sorted); the chat
    /// template of a model trained on schemas in their written order gets these
    tool_text: Option<Vec<String>>,
    effort: Effort,
    max: Option<usize>,
    temp: f32,
    top_p: f32,
    stream: bool,
    /// logprobs asked for: how many alternatives with each (top_logprobs, at most 20)
    logprobs: Option<usize>,
    /// LogProbChain: the logprobs also chained through the attention to this turn's own earlier tokens
    chain: bool,
    /// the request's `seed`: the same seed and prompt give the same text where the engine draws on the GPU
    seed: Option<u64>,
    /// `think_budget`: the thinking's tokens at most (0: closed at once); none: the server's NS_THINK_BUDGET
    think: Option<usize>,
}

/// LogProbChain on one generated token's entry: for its token and each alternative, the logprob plus, over this
/// turn's earlier tokens equal to it, the attention the token's position gave each times that token's own logprob -
/// p' = p * prod_j p_j^a_j: an echo of what the turn already wrote counts only as much as that earlier token was
/// sure. `att`: per position (sums to 1); `turn`: the turn's tokens so far with their own logprobs, from `base`.
fn chain_entry(e: &mut Value, att: &[f32], turn: &[(u32, f64)], base: usize, tok: &Tokenizer) {
    let echo = |id: u32| -> (f64, Vec<(usize, f64, f64)>) {
        let mut sum = 0.0;
        let mut parts = Vec::new();
        for (k, (t, lp)) in turn.iter().enumerate() {
            if *t == id {
                let a = att.get(base + k).copied().unwrap_or(0.0) as f64;
                if a > 0.0 {
                    sum += a * lp;
                    parts.push((k, a, *lp));
                }
            }
        }
        (sum, parts)
    };
    let id = e["id"].as_u64().unwrap_or(0) as u32;
    let (sum, mut parts) = echo(id);
    let lp = e["logprob"].as_f64().unwrap_or(0.0);
    parts.sort_by(|a, b| (b.1 * -b.2).total_cmp(&(a.1 * -a.2)).then(b.1.total_cmp(&a.1)));
    let turn_att: f64 = att.iter().skip(base).map(|x| *x as f64).sum();
    // OpenAI's entry keeps its logprob; the chained one beside it (and in `chain`, with what it echoes)
    e["chained_logprob"] = json!(lp + sum);
    e["chain"] = json!({
        "logprob": lp + sum,
        "attention_to_turn": turn_att,
        "echo": parts.iter().take(3).map(|(k, a, l)| json!({"turn_position": k, "token": String::from_utf8_lossy(&tok.decode_bytes(&[turn[*k].0])),
                                                          "attention": a, "logprob": l})).collect::<Vec<_>>(),
    });
    if let Some(top) = e["top_logprobs"].as_array_mut() {
        for t in top {
            let tid = t["id"].as_u64().unwrap_or(0) as u32;
            let (s2, _) = echo(tid);
            t["chained_logprob"] = json!(t["logprob"].as_f64().unwrap_or(0.0) + s2);
        }
    }
}

/// One generated token's logprob entry (OpenAI's shape): its log-probability under the model (the raw logits'
/// softmax, before temperature and top-p), its text and bytes, and the `k` likeliest tokens at that position
fn logprob_entry(tok: &Tokenizer, l: &[f32], y: u32, k: usize) -> Value {
    let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
    let one = |id: u32| {
        let b = tok.decode_bytes(&[id]);
        json!({"token": String::from_utf8_lossy(&b), "logprob": l[id as usize] as f64 - lse, "bytes": b, "id": id})
    };
    let mut e = one(y);
    let mut top: Vec<u32> = Vec::new();
    if k > 0 {
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        idx.select_nth_unstable_by(k - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]));
        idx.truncate(k);
        idx.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]));
        top = idx;
    }
    e["top_logprobs"] = json!(top.into_iter().map(one).collect::<Vec<_>>());
    e
}

/// How a chat's answer is written: OpenAI's chunks (server-sent events), or /api/chat's JSON lines.
#[derive(Clone, Copy, PartialEq)]
enum Api {
    OpenAi,
    Lines,
}

/// The CORS header lines for a request from `origin`, when that origin may call
pub(crate) fn cors_headers(origin: Option<&str>, allowed: &[String]) -> String {
    let Some(o) = origin else { return String::new() };
    let loopback = ["http://localhost", "http://127.0.0.1", "http://[::1]"].iter()
        .any(|h| o == *h || o.strip_prefix(h).is_some_and(|rest| rest.starts_with(':')));
    if loopback || allowed.iter().any(|a| a == "*" || a.trim_end_matches('/') == o) {
        format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n")
    } else {
        String::new()
    }
}

/// A request for the engine: its prompt's tokens, how to sample, where its tokens go
struct Job {
    id: u64,
    ids: Vec<u32>,
    max: usize,
    temp: f32,
    top_p: f32,
    logprobs: Option<usize>,
    /// LogProbChain: decoded one token a pass (no draft block), the attention captured
    chain: bool,
    /// the draws' seed where the engine samples on the GPU (Sampler::device)
    seed: u64,
    tx: mpsc::Sender<Ev>,
    /// the client went away: end it
    cancel: Arc<AtomicBool>,
    /// its thinking's budget in tokens (the prompt opens its thinking and NS_THINK_BUDGET is set)
    think: Option<usize>,
}

/// What the engine tells a request's thread
enum Ev {
    /// its prompt is read: tokens reused, from where, seconds reading, checkpoints saved
    Read { from: usize, source: &'static str, seconds: f64, saved: usize },
    /// a token, and its logprob entry when asked for
    Tok(u32, Option<Value>),
    /// the end: why, and the drafts accepted / proposed
    End { finish: &'static str, accepted: u64, drafted: u64 },
    Fail(String),
}

/// The tokens an answer is given room for when a session is chosen (`pick_slot`): a request that may run to the end
/// of the context asks this much at least, so a short session holding its prefix is not taken when it would cut the
/// answer off (a 25K-token chat in a 32K session ended at 7,372 tokens, 2026-11-22)
const ANSWER_ROOM: usize = 16384;

/// The free session a prompt `ids` (wanting up to `max` new tokens) goes to, from `free` = (index, its context, the
/// tokens it holds): among those it fits (16 tokens to spare), first those with room for its answer (`max`, at most
/// ANSWER_ROOM), then the one holding the longest prefix of the prompt, then the smallest (a long session kept for
/// the long prompts). A prefix only another session holds is read back from the prompt cache's disk copy, so moving
/// to a longer session costs little. None: no free session fits it.
fn pick_slot(free: &[(usize, usize, &[u32])], ids: &[u32], max: usize) -> Option<usize> {
    let want = max.min(ANSWER_ROOM);
    free.iter().filter(|(_, ctx, _)| *ctx >= ids.len() + 16)
        .max_by_key(|(_, ctx, live)| {
            let room = ctx - ids.len() > want;
            let prefix = if live.len() < ids.len() && ids.starts_with(live) { live.len() + 1 } else { 0 };
            (room, prefix, std::cmp::Reverse(*ctx))
        })
        .map(|(i, _, _)| *i)
}

/// A session of the engine's, and the tokens it holds
struct Slot {
    sess: Session,
    live: Vec<u32>,
}

/// A request decoding: its session, the state between steps, what it has made
struct Active {
    job: Job,
    slot: usize,
    /// decoding alone (with the draft block), or between batch steps: the logits to sample from, or the token
    /// committed and not fed yet
    dec: Option<Decoder>,
    logits: Option<Vec<f32>>,
    pending: Option<u32>,
    n: usize,
    committed: Vec<u32>,
    accepted: u64,
    drafted: u64,
    finish: Option<&'static str>,
    /// LogProbChain: this turn's tokens so far and their own logprobs
    turn: Vec<(u32, f64)>,
    /// its prompt still being read (a group of chunks a round while others decode)
    reading: Option<Reading>,
    /// thinking: the tokens of thought it may still make (None: not thinking, or no budget)
    think: Option<usize>,
    /// the token its next draw must be (`</think>`: the budget spent)
    force: Option<u32>,
    /// its session's state is not what it holds (a pair round cancelled or failed it with a pass in flight): the next
    /// request in that session reads its prompt from the cache or from the start
    dirty: bool,
    /// a pair round's pass of it failed: its client gets this error
    fail: Option<String>,
}

/// A prompt being read into its session: up to `at`, from `from` (`source`), the stops still ahead
struct Reading {
    at: usize,
    from: usize,
    source: &'static str,
    stops: Vec<usize>,
    t0: Instant,
    saved: usize,
}

/// Prompt tokens read a round while other requests decode: three chunks (18K; the GPUs' pipeline keeps ~75% of
/// its speed over three; a 256K prompt read at once held every other request for 4.5 minutes). Read alone, a prompt goes
/// to its end in one pipelined read, stopped at a chunk's end when a request arrives (groups of 8 alone had cost
/// 8%: the pipeline drained at each)
fn read_group(chunk: usize) -> usize {
    3 * chunk
}

/// The server's sampler for `Engine::step`: the request's temperature and top-p (speculative sampling of the drafts), each
/// committed token's logprob entry noted in order when asked for
struct ServeSampler<'a> {
    temp: f32,
    top_p: f32,
    seed: u64,
    rng: &'a mut Rng,
    tok: &'a Tokenizer,
    k: Option<usize>,
    lps: &'a mut VecDeque<Value>,
    /// the first draw's token, whatever the logits say (`</think>`: the thinking's budget spent)
    force: Option<u32>,
}

impl nextsycl_llm::Sampler for ServeSampler<'_> {
    fn sample(&mut self, logits: &[f32]) -> u32 {
        let y = match self.force.take() {
            Some(f) => f,
            None => sample(logits, self.temp, self.top_p, self.rng),
        };
        self.record(logits, y);
        y
    }
    fn dist(&mut self, logits: &[f32]) -> Option<Vec<(u32, f32)>> {
        match self.force.take() {
            Some(f) => Some(vec![(f, 1.0)]),
            None => nextsycl_llm::sampling::dist(logits, self.temp, self.top_p),
        }
    }
    fn uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }
    fn record(&mut self, logits: &[f32], token: u32) {
        if let Some(k) = self.k {
            self.lps.push_back(logprob_entry(self.tok, logits, token, k));
        }
    }
    fn greedy(&self) -> bool {
        self.temp <= 0.0 && self.k.is_none() && self.force.is_none()
    }
    fn device(&self) -> Option<nextsycl_llm::DeviceSampling> {
        (self.temp > 0.0 && self.k.is_none() && self.force.is_none()).then_some(nextsycl_llm::DeviceSampling { temperature: self.temp, top_p: self.top_p, seed: self.seed })
    }
}

/// A request's seed when it gives none: its id and the clock, mixed (splitmix64)
fn fresh_seed(id: u64) -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut z = t ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// An error `chat` already sent in its stream (the route answers nothing more)
pub(crate) const STREAMED: &str = "(sent in the stream) ";

/// Prefixes shorter than this are read again rather than cached
const MIN_CHECKPOINT: usize = 64;

/// The token runs that begin a user turn in this tokenizer's prompts: each of nextsycl_tok::USER_TURNS whose leading
/// special token the vocabulary has (a marker of another model's template would only match plain text)
pub fn user_turn_marks(tok: &Tokenizer) -> Vec<Vec<u32>> {
    turn_marks(tok, nextsycl_tok::USER_TURNS)
}

/// As user_turn_marks for the assistant's turns (nextsycl_tok::ASSISTANT_TURNS)
pub fn assistant_turn_marks(tok: &Tokenizer) -> Vec<Vec<u32>> {
    turn_marks(tok, nextsycl_tok::ASSISTANT_TURNS)
}

fn turn_marks(tok: &Tokenizer, marks: &[&str]) -> Vec<Vec<u32>> {
    // the leading special token: up to its '>', or for a bracketed one (Mistral's `[INST]`) up to its ']'
    let lead = |m: &str| if m.starts_with('[') { m.find(']') } else { m.find('>') };
    marks.iter()
        .filter(|m| lead(m).and_then(|e| tok.id(&m[..=e])).is_some())
        .map(|m| tok.encode(m))
        .collect()
}

/// Where in `ids` one of `marks` begins
pub fn turn_starts(ids: &[u32], marks: &[Vec<u32>]) -> Vec<usize> {
    (0..ids.len()).filter(|&i| marks.iter().any(|m| !m.is_empty() && ids[i..].starts_with(m))).collect()
}

fn respond(s: &mut Conn, code: u16, body: &Value) {
    http::respond(s, code, body)
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// A float32 setting as the client wrote it (0.95, not 0.949999988)
fn round4(x: f32) -> f64 {
    (x as f64 * 1e4).round() / 1e4
}

/// The start of a text for a request's record (at most PREVIEW characters)
fn preview(s: &str) -> String {
    const PREVIEW: usize = 300;
    match s.char_indices().nth(PREVIEW) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s.to_string(),
    }
}

/// A message's text: a string, or the text parts of a list.
/// An assistant message's tool calls (OpenAI's `tool_calls`: each `function` with its `arguments`, a JSON string or an
/// object), each value as the chat template writes it: a string as itself, anything else as JSON
fn calls_of(v: &Value) -> Vec<ToolCall> {
    v.as_array().map_or_else(Vec::new, |a| a.iter().filter_map(|c| {
        let f = if c["function"].is_object() { &c["function"] } else { c };
        let name = f["name"].as_str()?.to_string();
        // a JSON text of arguments keeps the order the client wrote
        if let Some(ordered) = f["arguments"].as_str().and_then(nextsycl_tok::ordered_args) {
            return Some(ToolCall { name, args: ordered });
        }
        let args = match &f["arguments"] {
            Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
            x => x.clone(),
        };
        let args = args.as_object().map_or_else(Vec::new, |o| o.iter().map(|(k, v)| {
            (k.clone(), match v { Value::String(s) => s.clone(), x => py_json(x) })
        }).collect());
        Some(ToolCall { name, args })
    }).collect())
}

/// A call's arguments as a JSON object: each value by its parameter's type in the tool's schema (a string as given;
/// numbers, booleans, objects and arrays parsed, a value that does not parse kept as a string)
fn typed_args(tools: &[Value], c: &ToolCall) -> Value {
    let props = tools.iter().map(|t| if t["function"].is_object() { &t["function"] } else { t })
        .find(|f| f["name"].as_str() == Some(&c.name)).map(|f| &f["parameters"]["properties"]);
    let mut o = serde_json::Map::new();
    for (k, raw) in &c.args {
        let ty = props.and_then(|p| p[k]["type"].as_str()).unwrap_or("string");
        let v = if ty == "string" { Value::String(raw.clone()) } else { serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.clone())) };
        o.insert(k.clone(), v);
    }
    Value::Object(o)
}

/// The marks that open a tool call in an answer: Qwen's / GLM's / Ripple's block, Mistral's token, Muse's ATEM block,
/// DeepSeek's DSML blocks (V4.1's, V4's)
const CALL_MARKS: [&str; 5] = ["<tool_call>", "[TOOL_CALLS]", "<atem:function_calls>", "<\u{ff5c}DSML\u{ff5c} calls>", "<\u{ff5c}DSML\u{ff5c}tool_calls>"];

/// Where the answer's first tool call starts (any template's mark), if it has one
fn call_start(text: &str) -> Option<usize> {
    CALL_MARKS.iter().filter_map(|m| text.find(m)).min()
}

/// The end of `text` that can go out now (from `sent`): up to a tool call's mark ("<tool_call>", Mistral's
/// "[TOOL_CALLS]"), short of any tail that could be a mark's start, and short of trailing whitespace (the blank line
/// before a call is not the answer's)
fn safe_end(text: &str, sent: usize) -> usize {
    let mut end = call_start(text).unwrap_or(text.len());
    if end == text.len() {
        // the longest tail that some mark starts with
        let longest = CALL_MARKS.iter().map(|m| m.len()).max().unwrap_or(0);
        for k in (1..longest).rev() {
            if text.len() >= k && text.is_char_boundary(text.len() - k)
                && CALL_MARKS.iter().any(|m| m.len() > k && m.starts_with(&text[text.len() - k..])) {
                end = text.len() - k;
                break;
            }
        }
    }
    text[..end].trim_end().len().max(sent)
}

/// The assistant message of a non-streamed answer: its text (null when it is only tool calls), its thinking, its calls
fn message_json(text: &str, reasoning: &str, calls: &[Value]) -> Value {
    let mut m = json!({"role": "assistant", "content": if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) },
                       "reasoning_content": reasoning});
    if !calls.is_empty() {
        m["tool_calls"] = json!(calls.iter().map(|c| { let mut c = c.clone(); c.as_object_mut().map(|o| o.remove("index")); c }).collect::<Vec<_>>());
    }
    m
}

/// A message's text and pictures: OpenAI's content parts (`image_url`: a data URL), Anthropic's (`image`: a base64
/// source), and a message's own `images` (base64, /api/chat's), each picture's place in the text the engine's marker.
/// Without a marker (an engine that reads no images) the pictures are left out, as before.
fn content_of(m: &Value, marker: Option<&str>) -> Result<(String, Vec<Vec<u8>>), String> {
    let Some(mk) = marker else { return Ok((text_of(&m["content"]), Vec::new())) };
    let (mut text, mut images) = (String::new(), Vec::new());
    let mut picture = |b64: &str, text: &mut String| -> Result<(), String> {
        images.push(http::unbase64(b64).map_err(|e| format!("an image: {e}"))?);
        text.push_str(mk);
        Ok(())
    };
    for b in m["images"].as_array().into_iter().flatten().filter_map(|v| v.as_str()) {
        picture(b, &mut text)?;
    }
    match &m["content"] {
        Value::String(s) => text.push_str(s),
        Value::Array(parts) => {
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()).or_else(|| p.as_str()) {
                    text.push_str(t);
                    continue;
                }
                let url = p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str());
                let src = (p["source"]["type"].as_str() == Some("base64")).then(|| p["source"]["data"].as_str()).flatten();
                match (url, src) {
                    (Some(u), _) if u.starts_with("data:") => picture(u, &mut text)?,
                    (Some(u), _) => return Err(format!("an image by URL ({}): send its bytes as a data: URL", u.chars().take(60).collect::<String>())),
                    (None, Some(b)) => picture(b, &mut text)?,
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Ok((text, images))
}

/// Mistral's thinking marks (one special token each): the answer opens with the first, the thinking ends at the second
const MISTRAL_THINK: (&str, &str) = ("[THINK]", "[/THINK]");

/// Where a thinking ends in `text`: the byte its closing mark starts at and the mark's length (`</think>`, or
/// Mistral's `[/THINK]`), the earlier of the two
fn think_close(text: &str) -> Option<(usize, usize)> {
    ["</think>", MISTRAL_THINK.1].iter().filter_map(|m| text.find(m).map(|i| (i, m.len()))).min()
}

/// A prompt that ends in an opened `<think>` with the thinking closed: an empty thought, then the answer
pub(crate) fn close_thinking(mut text: String) -> String {
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str("\n</think>\n\n");
    text
}

/// MiniMax-M3's prompt with its thinking closed when it is open or left to the model (`]~b]ai\n<mm:think>`, or the
/// adaptive `]~b]ai\n`): the template's own disabled form, `]~b]ai\n</mm:think>`; any other prompt as it is
pub(crate) fn close_mm_thinking(mut text: String) -> String {
    if text.ends_with("]~b]ai\n<mm:think>") {
        text.truncate(text.len() - "<mm:think>".len());
        text.push_str("</mm:think>");
    } else if text.ends_with("]~b]ai\n") {
        text.push_str("</mm:think>");
    }
    text
}

fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|p| p.get("text").and_then(|t| t.as_str()).or_else(|| p.as_str())).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

impl Server {
    #[allow(clippy::too_many_arguments)]
    pub fn new(engine: Box<dyn Engine>, tok: Tokenizer, chat: nextsycl_llm::ChatFn, name: String, slot_ctx: Vec<usize>, default_effort: Effort, cache: PromptCache,
               cors: Vec<String>, keep: usize, default_max: Option<usize>) -> Result<Server, String> {
        let tele = Telemetry::start(&engine.gpu_info().iter().map(|g| g.pci.clone()).collect::<Vec<_>>());
        let parallel = slot_ctx.len().max(1);
        let max_ctx = slot_ctx.iter().copied().max().unwrap_or(8192);
        let think_end = match tok.encode("</think>").as_slice() {
            [one] => Some(*one),
            _ => None,
        };
        let think_budget = std::env::var("NS_THINK_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0 && think_end.is_some());
        Ok(Server { engine, tok, chat, name, max_ctx, slot_ctx, default_effort, queue: Mutex::new(VecDeque::new()), wake: std::sync::Condvar::new(),
                    inflight: AtomicU64::new(0), parallel, default_max, think_budget, think_end, cache: Mutex::new(cache),
                    live_lens: Mutex::new(vec![0; parallel]), started: Instant::now(), loaded_at: crate::idle::wall(), last_end: Mutex::new(None), running: Mutex::new(Default::default()),
                    done: Mutex::new(VecDeque::new()), next_id: AtomicU64::new(1), keep, tele, cors, pair_rounds: AtomicU64::new(0), pair_tokens: AtomicU64::new(0),
                    token_log: std::env::var("NS_SERVE_TOKEN_LOG").ok().filter(|p| !p.is_empty())
                        .and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(|f| Mutex::new(std::io::BufWriter::new(f))),
                    admit: Admit::from_env() })
    }

    /// The checkpoint positions of a prompt: the end of its first turn and the start of its last user turn (each
    /// where a user turn begins, nextsycl_tok::USER_TURNS), where the reply it asks for begins (its last assistant
    /// turn, nextsycl_tok::ASSISTANT_TURNS) and its end. The end alone is seldom a prefix of the next turn's prompt -
    /// the templates rewrite the last turns (past thinking dropped, the reply's opening) - so the next turn mounts the
    /// start of this one's reply (a long first message read once: a follow-up on a pasted document read it all again)
    /// or of its last user turn.
    fn stops(&self, ids: &[u32]) -> Vec<usize> {
        let mut v = Vec::new();
        let at = turn_starts(ids, &user_turn_marks(&self.tok));
        v.extend(at.first().copied());
        v.extend(at.last().copied());
        v.extend(turn_starts(ids, &assistant_turn_marks(&self.tok)).last().copied());
        v.push(ids.len());
        v.retain(|p| *p >= MIN_CHECKPOINT);
        v.sort();
        v.dedup();
        v
    }

    /// Serves until SIGTERM / SIGINT, then ends once no request runs: a GPU process stopped inside a kernel can
    /// leave the driver stuck, so a stop never cuts a generation off.
    pub fn run(self: Arc<Self>, addr: &str, socket: Option<PathBuf>) -> Result<(), String> {
        extern "C" fn on_signal(_: i32) {
            STOP.store(true, Ordering::SeqCst);
        }
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        // SAFETY: installing a handler that only stores to an atomic.
        unsafe {
            signal(15, on_signal);
            signal(2, on_signal);
        }
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        l.set_nonblocking(true).map_err(|e| e.to_string())?;
        let u = match &socket {
            Some(p) => {
                let _ = std::fs::remove_file(p); // one from a server before
                let u = UnixListener::bind(p).map_err(|e| format!("cannot listen on {}: {e}", p.display()))?;
                u.set_nonblocking(true).map_err(|e| e.to_string())?;
                Some(u)
            }
            None => None,
        };
        let me = self.clone();
        std::thread::spawn(move || me.engine());
        eprintln!("[serving {} on http://{addr}{}, {} request(s) at once]", self.name, socket.as_ref().map_or(String::new(), |p| format!(" and {}", p.display())),
                  self.parallel);
        loop {
            if STOP.load(Ordering::SeqCst) && self.inflight.load(Ordering::SeqCst) == 0 {
                eprintln!("[stopping: no request running]");
                // the experts decode asked for, for the next load's VRAM fill (NS_EXPERT_PROFILE)
                if let Ok(p) = std::env::var("NS_EXPERT_PROFILE") {
                    match self.engine.save_profile(std::path::Path::new(&p)) {
                        Ok(n) if n > 0 => eprintln!("[expert profile: {n} experts written to {p}]"),
                        Ok(_) => {}
                        Err(e) => eprintln!("[expert profile: writing {p} failed: {e}]"),
                    }
                }
                // the checkpoints in memory onto the disk tier, for the next server
                if let Ok(mut c) = self.cache.lock() {
                    let n = c.persist_all();
                    if n > 0 {
                        eprintln!("[prompt cache: {n} checkpoint(s) written to disk]");
                    }
                }
                if let Some(p) = &socket {
                    let _ = std::fs::remove_file(p);
                }
                return Ok(());
            }
            let mut idle = true;
            match l.accept() {
                Ok((c, _)) => {
                    let _ = c.set_nonblocking(false);
                    let me = self.clone();
                    std::thread::spawn(move || me.handle(Conn::Tcp(c)));
                    idle = false;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(_) => {}
            }
            if let Some(u) = &u {
                if let Ok((c, _)) = u.accept() {
                    let _ = c.set_nonblocking(false);
                    let me = self.clone();
                    std::thread::spawn(move || me.handle(Conn::Unix(c)));
                    idle = false;
                }
            }
            if idle {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }

    /// The model, its GPUs, the requests running, the cache (the cache's figures only when the engine is not reading
    /// a prompt with it: a status call never waits).
    fn status_json(&self) -> Value {
        let rd = self.tele.readings();
        let gpus: Vec<Value> = self.engine.gpu_info().iter().enumerate().map(|(i, g)| {
            let r = rd.get(i).copied().unwrap_or_default();
            json!({"index": g.index, "name": g.name, "pci": g.pci, "total": g.total, "free": g.free, "layers": [g.layers.0, g.layers.1],
                   "expert_slots": g.expert_slots, "host_slots": g.host_slots, "watts": r.watts, "temp_c": r.temp_c, "vram_temp_c": r.vram_c})
        }).collect();
        let lives = self.live_lens.lock().unwrap().clone();
        let cache = self.cache.try_lock().ok().map(|c| json!({"entries": c.len(), "bytes": c.bytes(), "budget": c.budget(),
                                                             "evictions": c.evictions, "live_tokens": lives.iter().sum::<usize>(), "sessions": lives,
                                                             "disk": c.disk().map(|(n, b, g)| json!({"entries": n, "bytes": b, "budget": g}))}));
        let running: Vec<Value> = self.running.lock().unwrap().values().cloned().collect();
        json!({"model": self.name, "version": crate::VERSION, "uptime_seconds": self.started.elapsed().as_secs_f64(),
               "context": self.max_ctx, "contexts": self.slot_ctx, "mtp": self.engine.has_draft(), "parallel": self.parallel, "gpus": gpus,
               "busy": !running.is_empty(), "running": running.first().cloned(), "active": running,
               "waiting": self.queue.lock().unwrap().len(), "served": self.next_id.load(Ordering::Relaxed) - 1,
               "pairs": {"on": self.engine.pairs(), "rounds": self.pair_rounds.load(Ordering::Relaxed), "tokens": self.pair_tokens.load(Ordering::Relaxed)},
               "prompt_cache": cache, "stopping": STOP.load(Ordering::SeqCst)})
    }

    fn handle(&self, mut s: Conn) {
        let Ok(req) = http::read_request(match s.try_clone() {
            Ok(c) => c,
            Err(_) => return,
        }) else { return };
        // the control routes answer on the socket only: the API port may be open to the network
        if req.path.starts_with("/internal_api/server/") && s.kind() != "socket" {
            return respond(&mut s, 404, &routes::not_on_port(&req.method, &req.path));
        }
        let cors = cors_headers(req.origin.as_deref(), &self.cors);
        if req.method == "OPTIONS" {
            let _ = write!(s, "HTTP/1.1 204 No Content\r\n{cors}Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                               Access-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Max-Age: 600\r\n\
                               Content-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }
        // the API: what routes.rs declares
        let mut cx = crate::page::Cx { s, req, cors };
        if !routes::serve(self, &mut cx) {
            let m = routes::no_route(&cx.req.method, &cx.req.path);
            respond(&mut cx.s, 404, &m);
        }
    }

    fn remember(&self, row: Value) {
        *self.last_end.lock().unwrap() = Some(crate::idle::wall());
        let mut d = self.done.lock().unwrap();
        d.push_back(row);
        while d.len() > self.keep {
            d.pop_front();
        }
    }

    /// Updates a running request's row.
    fn live(&self, rid: u64, f: impl FnOnce(&mut Value)) {
        if let Some(row) = self.running.lock().unwrap().get_mut(&rid) {
            f(row);
        }
    }

    /// A request's body as an `Ask` (OpenAI's fields, or /api/chat's).
    fn ask(&self, req: &Value, api: Api) -> Result<Ask, String> {
        let thinking_key = if api == Api::Lines { "thinking" } else { "reasoning_content" };
        let marker = self.engine.image_marker();
        let mut messages = Vec::new();
        for m in req["messages"].as_array().ok_or("messages are required")? {
            let (content, images) = content_of(m, marker)?;
            messages.push(Msg { role: m["role"].as_str().unwrap_or("user").to_string(), content, images,
                                reasoning: m[thinking_key].as_str().map(str::to_string), calls: calls_of(&m["tool_calls"]) });
        }
        let tools = match (api, req["tool_choice"].as_str()) {
            (Api::OpenAi, Some("none")) | (Api::Lines, _) => Vec::new(),
            _ => req["tools"].as_array().cloned().unwrap_or_default(),
        };
        let effort = match api {
            Api::Lines => req["effort"].clone(),
            Api::OpenAi => if req["reasoning_effort"].is_null() { req["chat_template_kwargs"]["reasoning_effort"].clone() } else { req["reasoning_effort"].clone() },
        };
        // a level's name, or a number 1-100 (DeepSeek-V4.1-1214's budget; the other templates take the nearest level)
        let effort = match &effort {
            Value::Null => self.default_effort,
            Value::String(e) => Effort::parse(e).ok_or(format!("effort {e:?}: low, medium, high, max or 1-100"))?,
            Value::Number(n) => Effort::parse(&n.to_string()).ok_or(format!("effort {n}: low, medium, high, max or 1-100"))?,
            other => return Err(format!("effort {other}: low, medium, high, max or 1-100")),
        };
        let chain = req["logprob_chain"].as_bool().or_else(|| req["LogProbChain"].as_bool()).unwrap_or(false);
        Ok(Ask { messages, tools, tool_text: None, effort,
                 max: req["max_tokens"].as_u64().or_else(|| req["max_completion_tokens"].as_u64()).map(|n| n as usize),
                 temp: req["temperature"].as_f64().unwrap_or(1.0) as f32,
                 top_p: req["top_p"].as_f64().unwrap_or(0.95) as f32,
                 stream: req["stream"].as_bool().unwrap_or(api == Api::Lines),
                 logprobs: match &req["logprobs"] {
                     Value::Bool(true) => Some(req["top_logprobs"].as_u64().unwrap_or(0).min(20) as usize),
                     Value::Number(n) => Some(n.as_u64().unwrap_or(0).min(20) as usize), // the completions API's form
                     _ if chain => Some(req["top_logprobs"].as_u64().unwrap_or(5).min(20) as usize),
                     _ => None,
                 },
                 chain, seed: req["seed"].as_u64().or_else(|| req["seed"].as_i64().map(|s| s as u64)),
                 think: req["think_budget"].as_u64().map(|n| n as usize) })
    }

    // ------------------------------------------------------------------ the engine thread

    /// Owns the sessions and the prompt cache: takes waiting requests into free sessions (reading their prompts),
    /// and steps the active ones - alone with the draft block, or together in one batch pass.
    fn engine(&self) {
        let mut none = |_: &str, _: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
        let mut slots: Vec<Slot> = match self.slot_ctx.iter().map(|&c| self.engine.session(c).map(|sess| Slot { sess, live: Vec::new() }))
            .collect::<nextsycl_core::Result<Vec<_>>>() {
            Ok(v) => v,
            Err(e) => {
                // every request then fails with why (they waited for a session forever before: the server's status
                // showed them waiting and a graceful stop never ended)
                let why = format!("the engine cannot make its sessions: {}", e.0);
                eprintln!("[{why}]");
                let mut q = self.queue.lock().unwrap();
                loop {
                    while let Some(job) = q.pop_front() {
                        let _ = job.tx.send(Ev::Fail(why.clone()));
                    }
                    q = self.wake.wait(q).unwrap();
                }
            }
        };
        let mut rng = Rng(0x5DEECE66D);
        let mut active: Vec<Active> = Vec::new();
        // the next prompt group waits until then while others decode; the last group's time (a request that starts
        // decoding gets that long before the next group)
        let mut read_after = Instant::now();
        let mut last_group = std::time::Duration::from_secs(15); // ~a group on a B65 + B70 until one is timed
        // bounded admission (`admit`): the decode rounds still owed before the next prompt piece
        let mut owed = 0usize;
        loop {
            // take waiting requests while sessions are free
            while active.len() < self.parallel {
                let Some(mut job) = self.queue.lock().unwrap().pop_front() else { break };
                let used: Vec<usize> = active.iter().map(|a| a.slot).collect();
                let free: Vec<(usize, usize, &[u32])> = (0..slots.len()).filter(|i| !used.contains(i))
                    .map(|i| (i, slots[i].sess.max_ctx(), slots[i].live.as_slice())).collect();
                let slot = pick_slot(&free, &job.ids, job.max);
                let Some(slot) = slot else {
                    // only busy sessions fit it: it waits at the front
                    self.queue.lock().unwrap().push_front(job);
                    break;
                };
                // its tokens end at its session's context
                job.max = job.max.min(slots[slot].sess.max_ctx() - job.ids.len() - 1);
                match self.begin_read(&mut slots[slot], &job.ids) {
                    Ok(rd) => {
                        if self.token_log.is_some() {
                            self.log_line(&format!("read-begin {} {} slot {slot} from {} {}", job.id, job.ids.len(), rd.from, rd.source));
                        }
                        let think = job.think;
                        active.push(Active { job, slot, dec: None, logits: None, pending: None, n: 0, committed: Vec::new(), accepted: 0,
                                             drafted: 0, finish: None, turn: Vec::new(), reading: Some(rd), think, force: None, dirty: false,
                                             fail: None });
                    }
                    Err(e) => {
                        let _ = job.tx.send(Ev::Fail(e));
                        self.inflight.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                self.lives(&slots);
            }
            // the prompts being read: a group each round (new requests are taken between groups). While others decode
            // the GPUs are shared by time: after a group of t seconds they decode for t seconds (one decode step a
            // group gave a chat 0.23 tok/s beside a 256K prompt)
            let others = active.len() > 1 || !self.queue.lock().unwrap().is_empty();
            let mut decoding = active.iter().any(|a| a.reading.is_none());
            // the shortest left to read first (a chat behind a 256K prompt then starts at once)
            active.sort_by_key(|a| a.reading.as_ref().map_or(0, |r| a.job.ids.len() - r.at));
            let mut i = 0;
            while i < active.len() {
                // bounded admission with stops between layers: the prompt read as alone, the decoders stepping at its stops
                let every = self.admit.and_then(|ad| ad.every).filter(|_| decoding && active[i].reading.is_some() && self.engine.yields());
                if let Some(every) = every {
                    let a = active.remove(i);
                    self.read_beside(a, every, &mut slots, &mut active, &mut rng);
                    // (one such read a round: the others read on the next)
                    break;
                }
                // the decode share holds back long reads only: a prompt of a chunk or less reads at once (a second
                // short request waited out the first one's window - 11 s to its first token)
                let left = active[i].reading.as_ref().map_or(0, |r| active[i].job.ids.len() - r.at);
                // bounded admission: beside a decode, a piece once the decoders had their rounds (whatever the length)
                let admit = self.admit.and_then(|ad| ad.chunk).filter(|_| decoding);
                let held = match admit {
                    Some(_) => owed > 0,
                    None => decoding && left > self.engine.prefill_chunk() && Instant::now() < read_after,
                };
                if active[i].reading.is_none() || held {
                    i += 1;
                    continue;
                }
                let g0 = Instant::now();
                let a = &mut active[i];
                let limit = match admit {
                    Some(c) => c,
                    None if others => read_group(self.engine.prefill_chunk()),
                    None => usize::MAX,
                };
                let at0 = a.reading.as_ref().map_or(0, |r| r.at);
                let r = if a.job.cancel.load(Ordering::Relaxed) {
                    Err("client gone".to_string())
                } else {
                    self.read_some(a.job.id, &mut slots[a.slot].sess, &a.job.ids, a.reading.as_mut().unwrap(), limit, None, &mut none)
                };
                if admit.is_some() {
                    owed = self.admit.map_or(1, |ad| ad.steps);
                    if self.token_log.is_some() {
                        let at = a.reading.as_ref().map_or(a.job.ids.len(), |r| r.at);
                        self.log_line(&format!("admit {} {} {} {:.3}", a.job.id, at0, at, g0.elapsed().as_secs_f64()));
                    }
                }
                // the round's reading in all (a short prompt read after a long group must not shorten the share)
                read_after = read_after.max(Instant::now()) + g0.elapsed();
                if others && limit == read_group(self.engine.prefill_chunk()) && g0.elapsed() > last_group / 2 {
                    last_group = g0.elapsed();
                }
                match r {
                    Ok(Some(logits)) => {
                        // it decodes from now: a window before the next group
                        decoding = true;
                        read_after = read_after.max(Instant::now() + last_group);
                        let rd = a.reading.take().unwrap();
                        if self.token_log.is_some() {
                            self.log_line(&format!("read-end {} {} {:.3}", a.job.id, a.job.ids.len(), rd.t0.elapsed().as_secs_f64()));
                        }
                        slots[a.slot].live = a.job.ids.clone();
                        let _ = a.job.tx.send(Ev::Read { from: rd.from, source: rd.source, seconds: rd.t0.elapsed().as_secs_f64(), saved: rd.saved });
                        a.logits = Some(logits);
                        i += 1;
                    }
                    Ok(None) => i += 1,
                    Err(e) => {
                        let a = active.remove(i);
                        let _ = a.job.tx.send(Ev::Fail(e));
                        self.inflight.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                self.lives(&slots);
            }
            if active.is_empty() {
                let q = self.queue.lock().unwrap();
                if q.is_empty() {
                    let _ = self.wake.wait_timeout(q, std::time::Duration::from_millis(200));
                }
                continue;
            }
            // the big arena stays with the prompts while one is being read
            self.engine.hold_arena(active.iter().any(|a| a.reading.is_some()));
            // the ones still reading wait out this round's steps
            let mut readers: Vec<Active> = Vec::new();
            let mut i = 0;
            while i < active.len() {
                if active[i].reading.is_some() {
                    readers.push(active.remove(i));
                } else {
                    i += 1;
                }
            }
            if active.is_empty() {
                owed = 0;
                active = readers;
                continue;
            }
            owed = owed.saturating_sub(1);
            let r = self.decode_round(&mut slots, &mut active, &mut rng, &mut none, readers.is_empty());
            if let Err(e) = r {
                self.fail_all(&mut active, &e);
                active.append(&mut readers);
                self.lives(&slots);
                continue;
            }
            self.end_finished(&mut slots, &mut active);
            active.append(&mut readers);
            self.lives(&slots);
        }
    }

    /// A round of the decoders' steps (none of them reading a prompt): LogProbChain requests one at a time, the others alone,
    /// paired (`may_pair`: nothing else waits for the engine) or together; a client gone ends its request first
    fn decode_round(&self, slots: &mut [Slot], active: &mut Vec<Active>, rng: &mut Rng, none: nextsycl_llm::Tap, may_pair: bool) -> Result<(), String> {
        active.sort_by_key(|a| a.slot);
        for a in active.iter_mut() {
            if a.job.cancel.load(Ordering::Relaxed) {
                a.finish = Some("client gone");
            }
        }
        // LogProbChain requests step one at a time, their attention captured; the others alone or together
        let mut r = Ok(());
        for a in active.iter_mut() {
            if a.job.chain && a.finish.is_none() && r.is_ok() {
                r = self.step_chain(slots, a, rng, &mut *none);
            }
        }
        let mut rest: Vec<Active> = Vec::new();
        let mut i = 0;
        while i < active.len() {
            if active[i].job.chain {
                i += 1;
            } else {
                rest.push(active.remove(i));
            }
        }
        if r.is_ok() && rest.iter().any(|a| a.finish.is_none()) {
            let live = rest.iter().filter(|a| a.finish.is_none()).count();
            // two requests and nothing else to serve (no prompt being read, no LogProbChain request stepping, no free
            // session a waiting request could take): the engine's pair round, when it decodes pairs
            r = if live == 1 {
                self.step_alone(slots, &mut rest, rng, &mut *none)
            } else if live == 2 && rest.len() == 2 && active.is_empty() && may_pair && self.engine.pairs() {
                self.step_pair(slots, &mut rest, rng)
            } else {
                self.step_together(slots, &mut rest, rng, &mut *none)
            };
        }
        active.extend(rest);
        active.sort_by_key(|a| a.slot);
        r
    }

    /// A failed step: every one of them gets the error
    fn fail_all(&self, active: &mut Vec<Active>, e: &str) {
        for a in active.drain(..) {
            let _ = a.job.tx.send(Ev::Fail(e.to_string()));
            self.inflight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// The ended ones: what their sessions hold now, their end
    fn end_finished(&self, slots: &mut [Slot], active: &mut Vec<Active>) {
        let mut i = 0;
        while i < active.len() {
            if let Some(finish) = active[i].finish {
                let mut a = active.remove(i);
                if let Some(d) = a.dec.take() {
                    let (dr, ac) = d.drafts();
                    a.accepted += ac;
                    a.drafted += dr;
                }
                let sl = &mut slots[a.slot];
                if a.dirty {
                    // nothing of it is a prefix to continue from
                    sl.live.clear();
                } else {
                    let fed = sl.sess.pos().saturating_sub(a.job.ids.len()).min(a.committed.len());
                    sl.live = a.job.ids.clone();
                    sl.live.extend_from_slice(&a.committed[..fed]);
                }
                self.log_end(a.job.id, finish);
                let _ = match a.fail.take() {
                    Some(e) => a.job.tx.send(Ev::Fail(e)),
                    None => a.job.tx.send(Ev::End { finish, accepted: a.accepted, drafted: a.drafted }),
                };
                self.inflight.fetch_sub(1, Ordering::SeqCst);
            } else {
                i += 1;
            }
        }
    }

    /// Bounded admission with stops (`Admit::every`): `a`'s prompt read to its end as alone, its passes stopping between
    /// layers once `every` ran since the last stop; at a stop the requests decoding in `active` step `steps` rounds (a
    /// failed step fails them, the read goes on; an ended one ends there). `a` goes back into `active` unless its read
    /// failed. Its session is out of `slots` meanwhile (a placeholder in its place: nothing at a stop touches it).
    fn read_beside(&self, mut a: Active, every: std::time::Duration, slots: &mut [Slot], active: &mut Vec<Active>, rng: &mut Rng) {
        let steps = self.admit.map_or(1, |ad| ad.steps);
        let mut none = |_: &str, _: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
        // the big arena stays with the prompt: decode at a stop lends nothing back
        self.engine.hold_arena(true);
        let mut sess = std::mem::replace(&mut slots[a.slot].sess, Session::new(Lent));
        let resumed = std::cell::Cell::new(Instant::now());
        let anyone = std::cell::Cell::new(true);
        let due = || anyone.get() && resumed.get().elapsed() >= every;
        let rid = a.job.id;
        let r = {
            let mut between = || -> nextsycl_core::Result<()> {
                let t0 = Instant::now();
                let ran = t0.duration_since(resumed.get());
                let mut dec: Vec<Active> = Vec::new();
                let mut i = 0;
                while i < active.len() {
                    if active[i].reading.is_none() {
                        dec.push(active.remove(i));
                    } else {
                        i += 1;
                    }
                }
                let mut stepped = 0;
                for _ in 0..steps {
                    if !dec.iter().any(|d| d.finish.is_none()) {
                        break;
                    }
                    let mut tap = |_: &str, _: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
                    if let Err(e) = self.decode_round(slots, &mut dec, rng, &mut tap, false) {
                        self.fail_all(&mut dec, &e);
                        break;
                    }
                    stepped += 1;
                    self.end_finished(slots, &mut dec);
                }
                anyone.set(dec.iter().any(|d| d.finish.is_none()));
                active.append(&mut dec);
                self.lives(slots);
                if self.token_log.is_some() {
                    self.log_line(&format!("stop {rid} {:.3} {:.3} {stepped}", ran.as_secs_f64(), t0.elapsed().as_secs_f64()));
                }
                resumed.set(Instant::now());
                Ok(())
            };
            if a.job.cancel.load(Ordering::Relaxed) {
                Err("client gone".to_string())
            } else {
                let n = a.job.ids.len();
                self.read_some(rid, &mut sess, &a.job.ids, a.reading.as_mut().unwrap(), n, Some((&due, &mut between)), &mut none)
            }
        };
        slots[a.slot].sess = sess;
        match r {
            Ok(Some(logits)) => {
                let rd = a.reading.take().unwrap();
                if self.token_log.is_some() {
                    self.log_line(&format!("read-end {} {} {:.3}", a.job.id, a.job.ids.len(), rd.t0.elapsed().as_secs_f64()));
                }
                slots[a.slot].live = a.job.ids.clone();
                let _ = a.job.tx.send(Ev::Read { from: rd.from, source: rd.source, seconds: rd.t0.elapsed().as_secs_f64(), saved: rd.saved });
                a.logits = Some(logits);
                active.push(a);
            }
            Ok(None) => active.push(a),
            Err(e) => {
                let _ = a.job.tx.send(Ev::Fail(e));
                self.inflight.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.lives(slots);
    }

    fn lives(&self, slots: &[Slot]) {
        *self.live_lens.lock().unwrap() = slots.iter().map(|s| s.live.len()).collect();
    }

    /// A prompt's read begun in a session: from the live state when it holds a prefix, a cached checkpoint when that
    /// is longer, else from the start (the cache only gives a prefix shorter than the prompt: a token is always fed)
    fn begin_read(&self, sl: &mut Slot, ids: &[u32]) -> Result<Reading, String> {
        let t0 = Instant::now();
        let mut cache = self.cache.lock().unwrap();
        let live_len = if sl.live.len() < ids.len() && ids.starts_with(&sl.live) { sl.live.len() } else { 0 };
        let cached = if cache.enabled() { cache.best(ids) } else { None };
        let (from, source) = match cached {
            Some((hit, len)) if len > live_len => {
                cache.with(hit, &|r| self.engine.read_checkpoint(r), |ck| self.engine.restore(&mut sl.sess, ck))?.map_err(|e| e.0)?;
                (len, if matches!(hit, crate::cache::Hit::Disk(_)) { "disk" } else { "cache" })
            }
            _ if live_len > 0 => (live_len, "live"),
            _ => {
                self.engine.reset_session(&mut sl.sess).map_err(|e| e.0)?;
                (0, "none")
            }
        };
        sl.live.clear(); // until this prompt is read, the session is in between
        let stops = self.stops(ids).into_iter().filter(|p| *p > from).collect();
        Ok(Reading { at: from, from, source, stops, t0, saved: 0 })
    }

    /// Up to `limit` more of a prompt's tokens (a checkpoint saved at each stop passed): the last token's logits once
    /// it is read to its end
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn read_some(&self, rid: u64, sess: &mut Session, ids: &[u32], rd: &mut Reading, limit: usize,
                 mut beside: Option<(&dyn Fn() -> bool, &mut dyn FnMut() -> nextsycl_core::Result<()>)>, none: nextsycl_llm::Tap)
                 -> Result<Option<Vec<f32>>, String> {
        let mut budget = limit;
        // its row, as it reads: the tokens read and their speed (the reused ones not counted)
        let (from, t0) = (rd.from, rd.t0);
        let progress = |at: usize| self.live(rid, |r| {
            r["state"] = json!("reading");
            r["reused"] = json!(from);
            r["read"] = json!(at);
            r["read_tok_s"] = json!((at - from) as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        });
        progress(rd.at);
        while rd.at < ids.len() && budget > 0 {
            let stop = rd.stops.first().copied().unwrap_or(ids.len());
            let end = stop.min(rd.at.saturating_add(budget)).min(ids.len());
            // read alone (no limit), it stops at a chunk's end once another request waits
            let base = rd.at;
            let arrived = |read: usize| {
                progress(base + read);
                limit == usize::MAX && !self.queue.lock().unwrap().is_empty()
            };
            let (fed, logits) = match beside.as_mut() {
                Some((due, between)) => self.engine.feed_beside(sess, &ids[rd.at..end], &arrived, *due, &mut **between, &mut *none),
                None => self.engine.feed_until(sess, &ids[rd.at..end], &arrived, &mut *none),
            }.map_err(|e| e.0)?;
            budget = budget.saturating_sub(fed);
            rd.at += fed;
            progress(rd.at);
            if rd.at < end {
                return Ok(None); // stopped for a newcomer
            }
            if !rd.stops.is_empty() && end == stop {
                rd.stops.remove(0);
                let mut cache = self.cache.lock().unwrap();
                if cache.enabled() && !cache.touch(&ids[..stop]) {
                    let ck = self.engine.save(sess).map_err(|e| e.0)?;
                    if cache.put(ids[..stop].to_vec(), ck) {
                        rd.saved += 1;
                    }
                }
            }
            if rd.at == ids.len() {
                return Ok(Some(logits));
            }
        }
        Ok(None)
    }

    /// A committed token of `a`'s: to its request (or the end, at a stop token or its limit)
    fn commit(&self, a: &mut Active, y: u32, lp: Option<Value>) {
        a.committed.push(y);
        if let Some(l) = &self.token_log {
            let _ = writeln!(l.lock().unwrap(), "{} {} {y} {:.6}", a.job.id, a.committed.len(), self.started.elapsed().as_secs_f64());
            // each card's free VRAM every 64 tokens of a request (GiB, the cards in the engine's order)
            if a.committed.len().is_multiple_of(64) {
                let f: Vec<String> = self.engine.gpu_info().iter().map(|g| g.free.map_or("-1".into(), |b| format!("{:.3}", b as f64 / (1u64 << 30) as f64))).collect();
                self.log_line(&format!("free {}", f.join(" ")));
            }
        }
        if a.finish.is_some() {
            return;
        }
        // the thinking's budget: counted until `</think>`; spent, the next draw is `</think>`
        if let Some(left) = a.think {
            if Some(y) == self.think_end {
                a.think = None;
            } else if left <= 1 {
                a.think = None;
                a.force = self.think_end;
            } else {
                a.think = Some(left - 1);
            }
        }
        if self.tok.stop.contains(&y) {
            a.finish = Some("stop");
            return;
        }
        a.n += 1;
        if a.job.tx.send(Ev::Tok(y, lp)).is_err() {
            a.finish = Some("client gone");
        } else if a.n >= a.job.max {
            a.finish = Some("length");
        }
    }

    /// One request active: a step of its own, with the draft block (one token, or two with a draft accepted)
    fn step_alone(&self, slots: &mut [Slot], active: &mut [Active], rng: &mut Rng, none: nextsycl_llm::Tap) -> Result<(), String> {
        let Some(a) = active.iter_mut().find(|a| a.finish.is_none()) else { return Ok(()) };
        if a.dec.is_none() {
            let mut dec = match (a.logits.take(), a.pending.take()) {
                (Some(l), _) => self.engine.decoder(l, true),
                (None, Some(y)) => self.engine.decoder_after(y, true),
                (None, None) => return Err("a request without logits or a token to feed".into()),
            };
            // the conversation so far, for prompt-lookup drafts (NS_NGRAM)
            let mut ctx = a.job.ids.clone();
            ctx.extend_from_slice(&a.committed);
            dec.set_context(&ctx);
            a.dec = Some(dec);
        }
        let (temp, top_p, k) = (a.job.temp, a.job.top_p, a.job.logprobs);
        let mut lps: VecDeque<Value> = VecDeque::new();
        let mut draw = ServeSampler { temp, top_p, seed: a.job.seed, rng, tok: &self.tok, k, lps: &mut lps, force: a.force.take() };
        let toks = self.engine.step(&mut slots[a.slot].sess, a.dec.as_mut().unwrap(), &mut draw, &mut *none).map_err(|e| e.0)?;
        for y in toks {
            let lp = lps.pop_front();
            self.commit(a, y, lp);
        }
        Ok(())
    }

    /// A LogProbChain request's step: one token (no draft block), the attention of the pass that made its logits
    /// captured, the token's entry chained through it
    fn step_chain(&self, slots: &mut [Slot], a: &mut Active, rng: &mut Rng, none: nextsycl_llm::Tap) -> Result<(), String> {
        if a.dec.is_none() {
            a.dec = Some(match (a.logits.take(), a.pending.take()) {
                (Some(l), _) => self.engine.decoder(l, false),
                (None, Some(y)) => self.engine.decoder_after(y, false),
                (None, None) => return Err("a request without logits or a token to feed".into()),
            });
        }
        let (temp, top_p, k) = (a.job.temp, a.job.top_p, a.job.logprobs.unwrap_or(5));
        let mut entry: Option<Value> = None;
        let tok = &self.tok;
        let mut force = a.force.take();
        let mut draw = |l: &[f32]| {
            let y = force.take().unwrap_or_else(|| sample(l, temp, top_p, rng));
            entry = Some(logprob_entry(tok, l, y, k));
            y
        };
        self.engine.capture_attention(true);
        let toks = self.engine.step(&mut slots[a.slot].sess, a.dec.as_mut().unwrap(), &mut draw, &mut *none);
        let att = self.engine.take_attention();
        self.engine.capture_attention(false);
        let toks = toks.map_err(|e| e.0)?;
        let mut e = entry.unwrap_or(Value::Null);
        if let Some(att) = &att {
            chain_entry(&mut e, att, &a.turn, a.job.ids.len(), &self.tok);
        }
        for y in toks {
            a.turn.push((y, e["logprob"].as_f64().unwrap_or(0.0)));
            self.commit(a, y, Some(e.clone()));
        }
        Ok(())
    }

    /// Several active, an engine that steps them together with their drafts (`steps_together`): each one's step as it
    /// would take it alone, in one engine call
    fn step_many(&self, slots: &mut [Slot], active: &mut [Active], rng: &mut Rng, none: nextsycl_llm::Tap) -> Result<(), String> {
        let live: Vec<usize> = (0..active.len()).filter(|i| active[*i].finish.is_none()).collect();
        for &i in &live {
            let a = &mut active[i];
            if a.dec.is_none() {
                let mut dec = match (a.logits.take(), a.pending.take()) {
                    (Some(l), _) => self.engine.decoder(l, true),
                    (None, Some(y)) => self.engine.decoder_after(y, true),
                    (None, None) => return Err("a request without logits or a token to feed".into()),
                };
                let mut ctx = a.job.ids.clone();
                ctx.extend_from_slice(&a.committed);
                dec.set_context(&ctx);
                a.dec = Some(dec);
            }
        }
        // each its own random numbers (from the server's) and logprob queue
        let mut rngs: Vec<Rng> = live.iter().map(|_| {
            rng.next_f32();
            Rng(rng.0 | 1)
        }).collect();
        let mut lps: Vec<VecDeque<Value>> = live.iter().map(|_| VecDeque::new()).collect();
        let toks = {
            let mut sel: Vec<&mut Active> = active.iter_mut().filter(|a| a.finish.is_none()).collect();
            let want: Vec<usize> = sel.iter().map(|a| a.slot).collect();
            let mut sess: Vec<&mut Session> = Vec::with_capacity(want.len());
            for (si, s) in slots.iter_mut().enumerate() {
                if want.contains(&si) {
                    sess.push(&mut s.sess);
                }
            }
            // sessions in slot order: the actives too (active is sorted by slot)
            let mut draws: Vec<ServeSampler> = sel.iter_mut().zip(rngs.iter_mut()).zip(lps.iter_mut()).map(|((a, r), l)| ServeSampler {
                temp: a.job.temp, top_p: a.job.top_p, seed: a.job.seed, rng: r, tok: &self.tok, k: a.job.logprobs, lps: l, force: a.force.take() }).collect();
            let mut smps: Vec<&mut dyn nextsycl_llm::Sampler> = draws.iter_mut().map(|d| d as &mut dyn nextsycl_llm::Sampler).collect();
            let mut decs: Vec<&mut nextsycl_llm::Decoder> = sel.iter_mut().map(|a| a.dec.as_mut().unwrap()).collect();
            self.engine.step_many(&mut sess, &mut decs, &mut smps, &mut *none).map_err(|e| e.0)?
        };
        for ((&i, ys), mut lq) in live.iter().zip(toks).zip(lps) {
            for y in ys {
                let lp = lq.pop_front();
                self.commit(&mut active[i], y, lp);
            }
        }
        Ok(())
    }

    /// A line in the token log (NS_SERVE_TOKEN_LOG), flushed
    fn log_line(&self, line: &str) {
        if let Some(l) = &self.token_log {
            let mut w = l.lock().unwrap();
            let _ = writeln!(w, "# {:.6} {line}", self.started.elapsed().as_secs_f64());
            let _ = w.flush();
        }
    }

    fn log_end(&self, rid: u64, finish: &str) {
        if self.token_log.is_some() {
            self.log_line(&format!("end {rid} {finish}"));
        }
    }

    /// Two active and nothing else to serve, on an engine that decodes pairs: a round of `Engine::step_pair` - the two
    /// decoded pipelined over the cards, each token drawn here from its own row (as `step_together` draws: temperature,
    /// top-p, the logprobs, a forced `</think>`) - until one ends (the other then steps alone, with its own path's speed)
    /// or a waiting request could take a free session (it is read first, as beside any decode). A request whose pass
    /// failed gets the error, one cancelled (its client gone) ends; both leave their session dirty. The other goes on.
    fn step_pair(&self, slots: &mut [Slot], active: &mut [Active], rng: &mut Rng) -> Result<(), String> {
        // each one's committed token not fed yet: drawn from its prompt's logits, or what its own steps committed
        for a in active.iter_mut() {
            if a.finish.is_some() {
                continue;
            }
            if let Some(mut d) = a.dec.take() {
                let (dr, ac) = d.drafts();
                a.accepted += ac;
                a.drafted += dr;
                a.pending = d.pending();
            }
            if let Some(l) = a.logits.take() {
                let y = a.force.take().unwrap_or_else(|| sample(&l, a.job.temp, a.job.top_p, rng));
                let lp = a.job.logprobs.map(|k| logprob_entry(&self.tok, &l, y, k));
                self.commit(a, y, lp);
                a.pending = Some(y);
            }
            if a.pending.is_none() {
                return Err("a request without logits or a token to feed".into());
            }
        }
        // the lanes in session order (active is sorted by slot)
        let idx: Vec<usize> = (0..active.len()).filter(|i| active[*i].finish.is_none()).collect();
        if idx.len() != 2 {
            return Ok(()); // one ended at its first token: the other steps alone next round
        }
        let want: Vec<usize> = idx.iter().map(|i| active[*i].slot).collect();
        let nexts: Vec<u32> = idx.iter().map(|i| active[*i].pending.unwrap_or_default()).collect();
        let tags: Vec<u64> = idx.iter().map(|i| active[*i].job.id).collect();
        let cancels: Vec<Arc<AtomicBool>> = idx.iter().map(|i| active[*i].job.cancel.clone()).collect();
        let free_slot = self.parallel > 2;
        let pause = || free_slot && !self.queue.lock().unwrap().is_empty();
        let mut n_tok = 0u64;
        self.log_line(&format!("pair start {} {}", tags[0], tags[1]));
        let ends = {
            let mut sess: Vec<&mut Session> = slots.iter_mut().enumerate().filter(|(si, _)| want.contains(si)).map(|(_, s)| &mut s.sess).collect();
            let mut lanes = Vec::with_capacity(2);
            for ((s, &next), (&tag, c)) in sess.iter_mut().zip(&nexts).zip(tags.iter().zip(&cancels)) {
                lanes.push(nextsycl_llm::PairLane { sess: s, next, tag, cancel: c });
            }
            let mut on = |li: usize, l: &[f32]| -> nextsycl_llm::PairFlow {
                let a = &mut active[idx[li]];
                let y = a.force.take().unwrap_or_else(|| sample(l, a.job.temp, a.job.top_p, rng));
                let lp = a.job.logprobs.map(|k| logprob_entry(&self.tok, l, y, k));
                self.commit(a, y, lp);
                n_tok += 1;
                if a.finish.is_none() && a.job.cancel.load(Ordering::Relaxed) {
                    a.finish = Some("client gone");
                }
                if a.finish.is_some() { nextsycl_llm::PairFlow::Stop } else { nextsycl_llm::PairFlow::Go(y) }
            };
            self.engine.step_pair(lanes, &pause, &mut on)
        };
        self.pair_rounds.fetch_add(1, Ordering::Relaxed);
        self.pair_tokens.fetch_add(n_tok, Ordering::Relaxed);
        let ends = ends.map_err(|e| e.0)?;
        if ends.len() != 2 {
            return Err(format!("a pair round returned {} lanes", ends.len()));
        }
        let mut said = Vec::new();
        for (&i, e) in idx.iter().zip(ends) {
            let a = &mut active[i];
            a.pending = None;
            said.push(format!("{}:{e:?}", a.job.id));
            match e {
                nextsycl_llm::PairEnd::Paused(y) => a.pending = Some(y),
                nextsycl_llm::PairEnd::Done => {
                    a.finish.get_or_insert("stop");
                }
                nextsycl_llm::PairEnd::Cancelled => {
                    a.finish = Some("client gone");
                    a.dirty = true;
                }
                nextsycl_llm::PairEnd::Failed(m) => {
                    eprintln!("[request #{}: its pair pass failed: {m}]", a.job.id);
                    a.finish = Some("error");
                    a.fail = Some(m);
                    a.dirty = true;
                }
            }
        }
        self.log_line(&format!("pair end {n_tok} {}", said.join(" ")));
        Ok(())
    }

    /// Several active: a token each, one batch pass for all of them
    fn step_together(&self, slots: &mut [Slot], active: &mut [Active], rng: &mut Rng, none: nextsycl_llm::Tap) -> Result<(), String> {
        if self.engine.steps_together() {
            return self.step_many(slots, active, rng, none);
        }
        // each one's next token: drawn from its logits, or the one its own steps committed and did not feed
        let mut feed: Vec<(usize, u32)> = Vec::new(); // (index in active, token)
        for (i, a) in active.iter_mut().enumerate() {
            if a.finish.is_some() {
                continue;
            }
            if let Some(mut d) = a.dec.take() {
                let (dr, ac) = d.drafts();
                a.accepted += ac;
                a.drafted += dr;
                a.pending = d.pending();
            }
            let y = match (a.logits.take(), a.pending.take()) {
                (Some(l), _) => {
                    let y = a.force.take().unwrap_or_else(|| sample(&l, a.job.temp, a.job.top_p, rng));
                    let lp = a.job.logprobs.map(|k| logprob_entry(&self.tok, &l, y, k));
                    self.commit(a, y, lp);
                    y
                }
                (None, Some(y)) => y,
                (None, None) => return Err("a request without logits or a token to feed".into()),
            };
            if a.finish.is_none() {
                feed.push((i, y));
            }
        }
        if feed.is_empty() {
            return Ok(());
        }
        // the sessions of `feed`, in its order (active is sorted by slot, and slots differ)
        let want: Vec<usize> = feed.iter().map(|(i, _)| active[*i].slot).collect();
        let mut sess: Vec<&mut Session> = slots.iter_mut().enumerate().filter(|(si, _)| want.contains(si)).map(|(_, s)| &mut s.sess).collect();
        let toks: Vec<u32> = feed.iter().map(|(_, y)| *y).collect();
        let logits = self.engine.forward_batch(&mut sess, &toks, &mut *none).map_err(|e| e.0)?;
        for ((i, _), l) in feed.iter().zip(logits) {
            active[*i].logits = Some(l);
        }
        Ok(())
    }

    // ------------------------------------------------------------------ a request's thread

    fn chat(&self, s: &mut Conn, ask: &Ask, api: Api, cors: &str, via: &str, rid_out: &mut u64) -> Result<(), String> {
        let messages: Vec<Message> = ask.messages.iter()
            .map(|m| Message { role: &m.role, content: &m.content, reasoning: m.reasoning.as_deref(), calls: &m.calls }).collect();
        let tools: Vec<String> = match &ask.tool_text {
            Some(t) if t.len() == ask.tools.len() => t.clone(),
            _ => ask.tools.iter().map(py_json).collect(),
        };
        let mut text = (self.chat)(&messages, ask.effort, &tools);
        // think_budget 0: a prompt that opens the thinking has it closed (`<think>\n\n</think>\n\n`, Qwen's non-thinking form)
        if ask.think == Some(0) && text.trim_end().ends_with("<think>") {
            text = close_thinking(text);
        } else if ask.think == Some(0) {
            text = close_mm_thinking(text);
        }
        // the answer starts in its thinking when the prompt opens it (a template's non-thinking mode closes it there)
        let opens_thinking = text.trim_end().ends_with("<think>");
        // Muse Glimmer's channels: the answer after `<|start|>assistant` is a to=self message, then the to=user one
        let channels = text.ends_with("<|start|>assistant");
        // Inkling 2's messages: the model opens its own turn, its thinking and answer each a message of its own kind
        let ink = text.ends_with("<|end_message|>") && text.contains("<|message_system|><|content_text|>Thinking effort level: ");
        let mut ids = self.tok.encode(&text);
        // each picture's marker token (in the messages' order) replaced by the picture's span
        let images: Vec<&Vec<u8>> = ask.messages.iter().flat_map(|m| m.images.iter()).collect();
        if !images.is_empty() {
            let mk = self.engine.image_marker().ok_or("this model reads no images")?;
            let mid = match self.tok.encode(mk).as_slice() {
                [one] => *one,
                _ => return Err(format!("the image marker {mk} is not one token of this vocabulary")),
            };
            let at: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == mid).map(|(i, _)| i).collect();
            // the template's own markers (none) aside, the last ones are the pictures'
            if at.len() < images.len() {
                return Err(format!("{} pictures, {} places for them in the prompt", images.len(), at.len()));
            }
            let at = &at[at.len() - images.len()..];
            let mut out = Vec::with_capacity(ids.len());
            let mut prev = 0;
            for (k, &i) in at.iter().enumerate() {
                out.extend_from_slice(&ids[prev..i]);
                out.extend(self.engine.image_tokens(images[k]).map_err(|e| e.0)?);
                prev = i + 1;
            }
            out.extend_from_slice(&ids[prev..]);
            ids = out;
        }
        if ids.len() + 16 > self.max_ctx {
            return Err(format!("the prompt is {} tokens; the context is {}", ids.len(), self.max_ctx));
        }
        // a request without max_tokens: the server's cap (NS_MAX_TOKENS), else to the end of the context - a long
        // think is never cut off before its answer unless asked
        let max = ask.max.or(self.default_max).unwrap_or(usize::MAX).min(self.max_ctx - ids.len() - 1);
        let (temp, top_p, stream) = (ask.temp, ask.top_p, ask.stream);
        let id = format!("chatcmpl-{}", now());
        let rid = self.next_id.fetch_add(1, Ordering::Relaxed);
        *rid_out = rid;
        let effort = match ask.effort {
            Effort::Low => "low".to_string(),
            Effort::Medium => "medium".to_string(),
            Effort::High => "high".to_string(),
            Effort::Max => "max".to_string(),
            Effort::Budget(n) => n.to_string(),
        };
        let last_user = ask.messages.iter().rev().find(|m| m.role == "user").map_or("", |m| m.content.as_str());
        self.running.lock().unwrap().insert(rid, json!({"id": rid, "via": via, "state": "waiting", "started": now(), "prompt_tokens": ids.len(),
                                                    "max_tokens": max, "generated": 0, "model": self.name,
                                                    "api": if api == Api::Lines { "/internal_api/chat" } else { "/v1/chat/completions" },
                                                    "settings": {"effort": effort, "temperature": round4(temp), "top_p": round4(top_p), "stream": stream,
                                                                 "max_tokens": max},
                                                    "messages": ask.messages.len(),
                                                    "prompt_chars": ask.messages.iter().map(|m| m.content.len()).sum::<usize>(),
                                                    "last_user": preview(last_user)}));
        // the cards' energy counters at the start: the request's energy is their rise (other requests running at the
        // same time draw on the same counters)
        let j0 = self.tele.joules();
        let energy = || -> Option<f64> { Some(self.tele.joules()? - j0?) };
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.inflight.fetch_add(1, Ordering::SeqCst);
        self.queue.lock().unwrap().push_back(Job { id: rid, ids: ids.clone(), max, temp, top_p, logprobs: ask.logprobs, chain: ask.chain,
                                                     seed: ask.seed.unwrap_or_else(|| fresh_seed(rid)), tx,
                                                   cancel: cancel.clone(),
                                                   think: ask.think.filter(|n| *n > 0 && self.think_end.is_some()).or(self.think_budget).filter(|_| opens_thinking) });
        self.wake.notify_one();
        // its prompt read
        let (from, source, prefill, saved) = match rx.recv() {
            Ok(Ev::Read { from, source, seconds, saved }) => (from, source, seconds, saved),
            Ok(Ev::Fail(e)) => return Err(e),
            _ => return Err("the engine ended the request".into()),
        };
        self.live(rid, |r| {
            r["state"] = json!("generating");
            r["reused"] = json!(from);
            r["source"] = json!(source);
            r["read_seconds"] = json!(prefill);
        });

        if stream {
            let kind = if api == Api::Lines { "application/x-ndjson" } else { "text/event-stream" };
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nCache-Control: no-cache\r\n{cors}Connection: close\r\n\r\n");
        }
        let send = |s: &mut Conn, delta: Value, finish: Option<&str>| -> bool {
            let chunk = json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": self.name,
                               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            write!(s, "data: {chunk}\n\n").and_then(|_| s.flush()).is_ok()
        };
        // one piece of the answer as it comes, with the logprobs of the answer tokens it completes (when asked)
        let lp_on = ask.logprobs.is_some();
        let emit = |s: &mut Conn, thinking: bool, text: String, lps: Vec<Value>| -> bool {
            match api {
                Api::OpenAi => {
                    let delta = if thinking { json!({"reasoning_content": text}) } else { json!({"content": text}) };
                    let mut chunk = json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": self.name,
                                           "choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
                    if lp_on {
                        chunk["choices"][0]["logprobs"] = if lps.is_empty() { Value::Null } else { json!({"content": lps}) };
                    }
                    write!(s, "data: {chunk}\n\n").and_then(|_| s.flush()).is_ok()
                }
                Api::Lines => {
                    let mut line = if thinking { json!({"thinking": text}) } else { json!({"content": text}) };
                    if !lps.is_empty() {
                        line["logprobs"] = json!(lps);
                    }
                    writeln!(s, "{line}").and_then(|_| s.flush()).is_ok()
                }
            }
        };
        if stream && api == Api::OpenAi {
            send(s, json!({"role": "assistant"}), None);
        }
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut thinking = opens_thinking || channels || ink;
        // the channel model's text so far, and how much of each part has gone out
        let (mut raw, mut sent_r, mut sent_c) = (String::new(), 0usize, 0usize);
        let mut pending: Vec<u8> = Vec::new();
        let mut n = 0;
        let t1 = Instant::now();
        let (mut lp_all, mut lp_pending): (Vec<Value>, Vec<Value>) = (Vec::new(), Vec::new());
        let mut gone = false;
        // with tools: the answer is streamed up to a tool call (and no part of "<tool_call>" / "[TOOL_CALLS]" before it is certain);
        // the calls go out at the end, parsed
        let tools_on = !ask.tools.is_empty();
        let mut sent = 0usize;
        let (finish, accepted, drafted) = loop {
            let (next, lp) = match rx.recv() {
                Ok(Ev::Tok(y, lp)) => (y, lp),
                Ok(Ev::End { finish, accepted, drafted }) => break (finish, accepted, drafted),
                // a failure after the answer began streaming (a failed pass of a pair round): the error as the stream's
                // last event - an HTTP error status cannot follow the 200 already sent
                Ok(Ev::Fail(e)) if stream => {
                    let _ = match api {
                        Api::OpenAi => write!(s, "data: {}\n\ndata: [DONE]\n\n", json!({"error": {"message": e, "type": "server_error"}})),
                        Api::Lines => writeln!(s, "{}", json!({"error": e, "done": true})),
                    };
                    let _ = s.flush();
                    return Err(format!("{STREAMED}{e}"));
                }
                Ok(Ev::Fail(e)) => return Err(e),
                Ok(Ev::Read { .. }) => continue,
                Err(_) => return Err("the engine ended the request".into()),
            };
            if gone {
                continue; // drain until the engine ends it
            }
            // the thinking's tokens carry none (as OpenAI's reasoning models)
            if let Some(e) = lp.filter(|_| !thinking) {
                lp_all.push(e.clone());
                lp_pending.push(e);
            }
            n += 1;
            let el = t1.elapsed().as_secs_f64();
            self.live(rid, |r| {
                r["generated"] = json!(n);
                r["tok_s"] = json!(n as f64 / el.max(1e-9));
                r["energy_j"] = json!(energy());
            });
            pending.extend(self.tok.decode_bytes(&[next]));
            let valid = match std::str::from_utf8(&pending) {
                Ok(t) => t.len(),
                Err(e) => e.valid_up_to(),
            };
            let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
            pending.drain(..valid);
            let mut parts: Vec<(bool, String)> = Vec::new();
            if channels || ink {
                raw.push_str(&piece);
                let (r, c, answering) = if ink { nextsycl_tok::inkling_channels(&raw) } else { nextsycl_tok::muse_channels(&raw) };
                if r.len() > sent_r && r.is_char_boundary(sent_r) {
                    parts.push((true, r[sent_r..].to_string()));
                    sent_r = r.len();
                }
                if c.len() > sent_c && c.is_char_boundary(sent_c) {
                    parts.push((false, c[sent_c..].to_string()));
                    sent_c = c.len();
                }
                reasoning = r;
                content = c;
                thinking = !answering;
            } else if !thinking && content.is_empty() && reasoning.is_empty() && piece == MISTRAL_THINK.0 {
                // Mistral's thinking is the answer's own first token, `[THINK]` (its prompt never opens it)
                thinking = true;
            } else if thinking {
                // the thinking ends at </think> (one token or several pieces), Mistral's at [/THINK]
                let joined = format!("{reasoning}{piece}");
                if let Some((i, end)) = think_close(&joined) {
                    let before = joined[reasoning.len().min(i)..i].to_string();
                    let after = joined[i + end..].trim_start().to_string();
                    reasoning = joined[..i].to_string();
                    thinking = false;
                    parts.push((true, before));
                    content.push_str(&after);
                    parts.push((false, after));
                } else {
                    reasoning.push_str(&piece);
                    parts.push((true, piece));
                }
            } else {
                content.push_str(&piece);
                parts.push((false, piece));
            }
            if tools_on {
                // the content parts: only what is certainly not a tool call
                parts.retain(|p| p.0);
                let safe = safe_end(&content, sent);
                if safe > sent {
                    parts.push((false, content[sent..safe].to_string()));
                    sent = safe;
                }
            }
            if stream {
                for (is_r, p) in parts {
                    let l = if is_r { Vec::new() } else { std::mem::take(&mut lp_pending) };
                    if !p.is_empty() && !emit(s, is_r, p, l) {
                        gone = true;
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
            }
        };
        let dt = t1.elapsed().as_secs_f64();
        eprintln!("[request #{rid}: {} prompt tokens ({} reused from {source}, {} fed in {prefill:.1} s, {saved} checkpoint(s) saved), {n} generated in {dt:.1} s ({:.2} tok/s), drafts {}/{} accepted, {finish}]",
                  ids.len(), from, ids.len() - from, n as f64 / dt.max(1e-9), accepted, drafted);
        // the energy both cards drew while it ran (idle power included): joules, and watt-hours in the answer
        let e = energy();
        let wh = e.map(|j| (j / 3600.0 * 1e4).round() / 1e4);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": n, "total_tokens": ids.len() + n, "energy_wh": wh});
        if let Some(mut row) = self.running.lock().unwrap().remove(&rid) {
            row["state"] = json!("done");
            row["finish"] = json!(finish);
            row["generated"] = json!(n);
            row["tok_s"] = json!(n as f64 / dt.max(1e-9));
            row["generate_seconds"] = json!(dt);
            row["drafts"] = json!([accepted, drafted]);
            row["checkpoints_saved"] = json!(saved);
            row["ended"] = json!(now());
            let r1 = |x: f64| (x * 10.0).round() / 10.0;
            row["energy_j"] = json!(e.map(r1));
            row["avg_watts"] = json!(e.map(|e| r1(e / (prefill + dt).max(1e-9))));
            row["answer"] = json!({"chars": content.trim().len(), "preview": preview(content.trim())});
            row["thinking"] = json!({"chars": reasoning.trim().len(), "preview": preview(reasoning.trim())});
            self.remember(row);
        }
        let finish = if finish == "client gone" { "stop" } else { finish };
        // the answer's tool calls (Qwen's / GLM's / Ripple's <tool_call> blocks, Mistral's [TOOL_CALLS]), as OpenAI's tool_calls
        let (text, calls) = if tools_on { nextsycl_tok::tool_calls(content.trim()) } else { (content.trim().to_string(), Vec::new()) };
        let tool_calls: Vec<Value> = calls.iter().enumerate().map(|(i, c)| json!({
            "index": i, "id": format!("call_{rid}_{i}"), "type": "function",
            "function": {"name": c.name, "arguments": typed_args(&ask.tools, c).to_string()}})).collect();
        let finish = if tool_calls.is_empty() { finish } else { "tool_calls" };
        if tools_on && stream && api == Api::OpenAi {
            // what was held back of the text before the calls (or all of it, when there were none)
            let rest_end = if tool_calls.is_empty() { content.len() } else { call_start(&content).unwrap_or(content.len()) };
            let rest = if rest_end > sent { content[sent..rest_end].trim_end().to_string() } else { String::new() };
            if !rest.is_empty() {
                emit(s, false, rest, std::mem::take(&mut lp_pending));
            }
            if !tool_calls.is_empty() {
                send(s, json!({"tool_calls": tool_calls}), None);
            }
        }
        if api == Api::Lines {
            let mut end = json!({"done": true, "finish": finish, "model": self.name, "prompt_tokens": ids.len(), "reused": from, "generated": n,
                                 "read_seconds": prefill, "generate_seconds": dt, "tok_s": n as f64 / dt.max(1e-9), "energy_wh": wh});
            if stream && !lp_pending.is_empty() {
                end["logprobs"] = json!(lp_pending); // the answer's last tokens, when no text followed them
            }
            if stream {
                let _ = writeln!(s, "{end}");
                let _ = s.flush();
            } else {
                end["content"] = json!(content.trim());
                end["thinking"] = json!(reasoning.trim());
                if lp_on {
                    end["logprobs"] = json!(lp_all);
                }
                http::respond_with(s, 200, &end, cors);
            }
        } else if stream {
            if !lp_pending.is_empty() {
                emit(s, false, String::new(), std::mem::take(&mut lp_pending));
            }
            send(s, json!({}), Some(finish));
            let _ = write!(s, "data: {}\n\ndata: [DONE]\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": self.name,
                                                                      "choices": [], "usage": usage}));
        } else {
            http::respond_with(s, 200, &json!({"id": id, "object": "chat.completion", "created": now(), "model": self.name,
                                    "choices": [{"index": 0, "message": message_json(&text, reasoning.trim(), &tool_calls), "finish_reason": finish,
                                                 "logprobs": if lp_on { json!({"content": lp_all}) } else { Value::Null }}],
                                    "usage": usage,
                                    "timings": {"prompt_n": ids.len() - from, "prompt_ms": prefill * 1000.0, "predicted_n": n,
                                                "predicted_per_second": n as f64 / dt.max(1e-9), "energy_wh": wh}}), cors);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_thinking_ends_at_either_mark() {
        use super::think_close;
        assert_eq!(think_close("weigh it</think>\n\nParis"), Some((8, 8)));
        assert_eq!(think_close("weigh it[/THINK]Paris"), Some((8, 8)));
        assert_eq!(think_close("a [/THINK] b </think>"), Some((2, 8)));
        assert_eq!(think_close("still thinking [/THI"), None);
    }

    #[test]
    fn a_long_answer_moves_to_a_session_with_room_for_it() {
        use super::pick_slot;
        let held: Vec<u32> = (0..25_000).collect();
        let ids: Vec<u32> = (0..25_395).collect();
        // the 32K session holds the chat, the 128K one is empty: an answer with no limit goes to the 128K one
        let free = [(0, 131_072, &[][..]), (1, 32_768, &held[..])];
        assert_eq!(pick_slot(&free, &ids, 131_072 - ids.len() - 1), Some(0));
        // a short answer stays where its prefix is
        assert_eq!(pick_slot(&free, &ids, 500), Some(1));
        // a short prompt with room in both: the prefix wins, then the smallest
        let short: Vec<u32> = (0..2_000).collect();
        let free2 = [(0, 131_072, &[][..]), (1, 32_768, &[][..])];
        assert_eq!(pick_slot(&free2, &short, usize::MAX), Some(1));
        // only the 128K one free and the 32K one too small for the prompt: the 128K one; none fits: None
        let big: Vec<u32> = (0..40_000).collect();
        assert_eq!(pick_slot(&free2, &big, 100), Some(0));
        assert_eq!(pick_slot(&[(1, 32_768, &[][..])], &big, 100), None);
        // nothing with room for the whole answer: the prefix still decides
        let free3 = [(0, 32_768, &[][..]), (1, 32_768, &held[..])];
        assert_eq!(pick_slot(&free3, &ids, usize::MAX), Some(1));
    }
    use super::cors_headers;
    use super::{call_start, calls_of, close_mm_thinking, close_thinking, content_of, py_json, safe_end, typed_args};
    use serde_json::json;

    #[test]
    fn a_closed_thinking_is_qwens_non_thinking_form() {
        assert_eq!(close_thinking("<|im_start|>assistant\n<think>\n".into()), "<|im_start|>assistant\n<think>\n\n</think>\n\n");
        assert_eq!(close_thinking("<｜Assistant｜><think>".into()), "<｜Assistant｜><think>\n\n</think>\n\n");
        // MiniMax-M3: the enabled and the adaptive prompt end as the disabled one does; the disabled one and others stay
        assert_eq!(close_mm_thinking("[e~[\n]~b]ai\n<mm:think>".into()), "[e~[\n]~b]ai\n</mm:think>");
        assert_eq!(close_mm_thinking("[e~[\n]~b]ai\n".into()), "[e~[\n]~b]ai\n</mm:think>");
        assert_eq!(close_mm_thinking("[e~[\n]~b]ai\n</mm:think>".into()), "[e~[\n]~b]ai\n</mm:think>");
        assert_eq!(close_mm_thinking("<|im_start|>assistant\n".into()), "<|im_start|>assistant\n");
    }

    #[test]
    fn pictures_take_the_markers_place() {
        let b = crate::http::base64(b"PIC");
        let m = json!({"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b}")}},
                                                   {"type": "image", "source": {"type": "base64", "data": b}}, {"type": "text", "text": " b"}]});
        let (t, im) = content_of(&m, Some("<I>")).unwrap();
        assert_eq!(t, "a <I><I> b");
        assert_eq!(im, vec![b"PIC".to_vec(), b"PIC".to_vec()]);
        // /api/chat's images go first; an engine without a marker gets the text alone, as before
        let m = json!({"role": "user", "content": "x", "images": [b]});
        assert_eq!(content_of(&m, Some("<I>")).unwrap(), ("<I>x".to_string(), vec![b"PIC".to_vec()]));
        assert_eq!(content_of(&m, None).unwrap(), ("x".to_string(), vec![]));
        // a picture by URL is refused (the server fetches nothing)
        let m = json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]});
        assert!(content_of(&m, Some("<I>")).is_err());
    }

    #[test]
    fn tool_call_text_is_held_back() {
        assert_eq!(safe_end("Hello <tool", 0), 5);
        assert_eq!(safe_end("Hello <tool_call>\n<function=f>", 0), 5);
        assert_eq!(safe_end("a < b", 0), 5);
        assert_eq!(safe_end("Hello <", 3), 5);
        assert_eq!(safe_end("x<tool_call>", 5), 5);
        assert_eq!(safe_end("Line one.\n\n", 0), 9);
        assert_eq!(safe_end("Line one.\n\nTwo", 0), 14);
        // Mistral's [TOOL_CALLS]name[ARGS]{json}: held back from its first character, a plain "[" too until it parts
        assert_eq!(safe_end("Let me look.[TOOL_CALLS]weather[ARGS]{\"city\"", 0), 12);
        assert_eq!(safe_end("Let me look. [TOOL", 0), 12);
        assert_eq!(safe_end("a [b]", 0), 5);
        assert_eq!(safe_end("[TOOL_CALLS]f[ARGS]{}", 0), 0);
        assert_eq!(call_start("x<tool_call>y[TOOL_CALLS]"), Some(1));
        assert_eq!(call_start("x [TOOL_CALLS]f"), Some(2));
    }

    #[test]
    fn mistral_tool_calls_come_out_as_openai_calls() {
        // what the server does with a Mistral answer at the end: the text before the calls, then each call
        let content = "Checking both.[TOOL_CALLS]weather[ARGS]{\"city\": \"Paris\", \"days\": 3}[TOOL_CALLS]time[ARGS]{}";
        let (text, calls) = nextsycl_tok::tool_calls(content);
        assert_eq!(text, "Checking both.");
        assert_eq!(calls.len(), 2);
        let tools = [json!({"type": "function", "function": {"name": "weather", "parameters": {"properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}})];
        assert_eq!(typed_args(&tools, &calls[0]), json!({"city": "Paris", "days": 3}));
        assert_eq!(calls[1].name, "time");
        // streamed: what went out before the call is the text, nothing of the mark
        let mut sent = 0;
        let mut out = String::new();
        let mut so_far = String::new();
        for piece in ["Checking", " both.", "[TOOL_CALLS]", "weather", "[ARGS]", "{\"city\": \"Paris\", \"days\": 3}"] {
            so_far.push_str(piece);
            let safe = safe_end(&so_far, sent);
            out.push_str(&so_far[sent..safe]);
            sent = safe;
        }
        assert_eq!(out, "Checking both.");
        assert_eq!(call_start(&so_far), Some("Checking both.".len()));
    }

    #[test]
    fn tool_arguments_follow_the_schema() {
        let tools = [json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"}}}}})];
        let c = nextsycl_tok::ToolCall { name: "f".into(), args: vec![("city".into(), "42".into()), ("days".into(), "3".into()),
                                                                   ("opts".into(), "{\"a\": 1}".into()), ("other".into(), "x".into())] };
        assert_eq!(typed_args(&tools, &c), json!({"city": "42", "days": 3, "opts": {"a": 1}, "other": "x"}));
    }

    #[test]
    fn calls_of_reads_openai_tool_calls() {
        let v = json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}]);
        let c = calls_of(&v);
        assert_eq!(c[0].name, "f");
        assert_eq!(c[0].args, vec![("city".to_string(), "Paris".to_string()), ("days".to_string(), "3".to_string())]);
        assert_eq!(py_json(&json!({"a": [1, "x"], "b": {"c": true}})), "{\"a\": [1, \"x\"], \"b\": {\"c\": true}}");
    }

    #[test]
    fn deepseek_dsml_tool_calls_are_held_back_and_come_out_as_openai_calls() {
        let d = "\u{ff5c}DSML\u{ff5c}";
        // the block's mark opens a call (V4.1's spaced tag, V4's), and its start is held back while it could still be one
        assert_eq!(call_start(&format!("Sure.\n\n<{d} calls>\n<{d} invoke")), Some(7));
        assert_eq!(safe_end(&format!("Sure.\n\n<{d} cal"), 0), 5);
        assert_eq!(call_start(&format!("x<{d}tool_calls>")), Some(1));
        // two calls in one block, the second's number typed by the tool's schema
        let answer = format!("<{d} calls>\n<{d} invoke name=\"weather\">\n<{d} parameter name=\"city\" string=\"true\">Paris</{d} parameter>\n<{d} parameter name=\"days\" string=\"false\">3</{d} parameter>\n</{d} invoke>\n<{d} invoke name=\"now\">\n\n</{d} invoke>\n</{d} calls>");
        let (text, calls) = nextsycl_tok::tool_calls(&answer);
        assert_eq!((text.as_str(), calls.len()), ("", 2));
        let tools = [json!({"type": "function", "function": {"name": "weather", "parameters": {"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}})];
        assert_eq!(typed_args(&tools, &calls[0]), json!({"city": "Paris", "days": 3}));
        assert_eq!(calls[1].name, "now");
    }

    #[test]
    fn a_tool_calls_arguments_keep_the_order_the_client_wrote() {
        let v = json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"zebra\": 1, \"apple\": \"x\", \"mid\": {\"b\": 1, \"a\": 2}}"}}]);
        let c = calls_of(&v);
        assert_eq!(c[0].args, vec![("zebra".to_string(), "1".to_string()), ("apple".to_string(), "x".to_string()), ("mid".to_string(), "{\"b\": 1, \"a\": 2}".to_string())]);
    }

    #[test]
    fn cors_lets_loopback_and_named_origins_in() {
        let none: Vec<String> = Vec::new();
        assert!(cors_headers(Some("http://localhost:8095"), &none).contains("http://localhost:8095"));
        assert!(cors_headers(Some("http://127.0.0.1:5173"), &none).contains("Access-Control-Allow-Origin"));
        assert_eq!(cors_headers(Some("http://localhost.evil.com"), &none), "");
        assert_eq!(cors_headers(Some("https://example.com"), &none), "");
        assert_eq!(cors_headers(None, &none), "");
        let named = vec!["http://studio:8095/".to_string()];
        assert!(cors_headers(Some("http://studio:8095"), &named).contains("http://studio:8095"));
        assert!(cors_headers(Some("https://example.com"), &["*".to_string()]).contains("https://example.com"));
    }

    #[test]
    fn turn_starts_finds_each_marker() {
        // 10 = <|im_start|>, 3263 = user (Nemotron's ids); 7 = a one-token marker
        let marks = vec![vec![10, 3263], vec![7]];
        let ids = [10, 99, 1, 10, 3263, 5, 11, 10, 42, 7, 2, 10, 3263];
        assert_eq!(super::turn_starts(&ids, &marks), vec![3, 9, 11]);
        assert!(super::turn_starts(&ids, &[vec![]]).is_empty());
    }
}
