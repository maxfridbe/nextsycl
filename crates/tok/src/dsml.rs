//! DeepSeek's DSML prompts: the tool-capable chat formats of DeepSeek-V4-Flash (and its 0731 checkpoint) and
//! DeepSeek-V4.1-Flash (1017 and 1214), written from the behaviour of DeepSeek's MIT-licensed reference encoders
//! (`encoding/encoding_dsv4.py`, `encoding/encoding.py`; the test cases under `crates/tok/testdata/deepseek41-1214/`
//! are theirs). One encoder, two dialects:
//!
//! - V4: tags `<｜DSML｜tool_calls>` / `invoke` / `parameter`, no `<｜System｜>` token, the effort a text ahead of the
//!   conversation, `developer` turns;
//! - V4.1: tags `<｜DSML｜ calls>` / ` invoke` / ` parameter` (leading-space names), a leading `<｜System｜>` token, the
//!   numeric effort budget, mid-conversation system messages, images.
//!
//! The reference tokenizes with template markers as control tokens and the same text inside user, tool and system
//! content as plain text (1214's `tokenize_prompt`). A prompt here is a `String`: text of a message that looks like a
//! control marker is wrapped in `LIT_OPEN` .. `LIT_CLOSE` (private-use characters), which `Tokenizer::encode` reads as
//! "these characters are text", and never emits.
//!
//! JSON that a prompt writes (tool schemas, arguments) keeps its key order, as the reference's Python dicts do:
//! `serde_json` here sorts keys, so this module has its own small order-keeping value, `J`.

use crate::{Effort, Message, ToolCall};

/// Opens a span of a prompt's text that is plain text whatever it looks like (`Tokenizer::encode` drops the mark)
pub const LIT_OPEN: char = '\u{E000}';
/// Closes it
pub const LIT_CLOSE: char = '\u{E001}';

const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
const USER: &str = "<\u{ff5c}User\u{ff5c}>";
const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
/// A picture's place in a V4.1 prompt
pub const IMAGE: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

const GROUNDING: [&str; 8] = ["<\u{ff5c}/polygon\u{ff5c}>", "<\u{ff5c}polygon\u{ff5c}>", "<\u{ff5c}/point\u{ff5c}>", "<\u{ff5c}point\u{ff5c}>",
                              "<\u{ff5c}/box\u{ff5c}>", "<\u{ff5c}box\u{ff5c}>", "<\u{ff5c}/ref\u{ff5c}>", "<\u{ff5c}ref\u{ff5c}>"];

// ------------------------------------------------------------------ order-keeping JSON

/// A JSON value with its objects' keys in the order written
#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    /// the number as Python's `json.dumps` writes it after `json.loads`
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(o) => o.iter().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    fn truthy(&self) -> bool {
        match self {
            J::Null | J::Bool(false) => false,
            J::Str(s) => !s.is_empty(),
            J::Arr(a) => !a.is_empty(),
            J::Obj(o) => !o.is_empty(),
            J::Num(n) => !n.trim_start_matches('-').trim_matches('0').trim_matches('.').trim_matches('0').is_empty(),
            _ => true,
        }
    }
}

fn set(o: &mut Vec<(String, J)>, k: &str, v: J) {
    match o.iter_mut().find(|(a, _)| a == k) {
        Some(e) => e.1 = v,
        None => o.push((k.to_string(), v)),
    }
}

/// Python's `repr(float)` as `json.dumps` writes it
fn py_float(f: f64) -> String {
    if f == f.trunc() && f.abs() < 1e16 {
        return format!("{f:.1}");
    }
    if f.abs() >= 1e16 || f.abs() < 1e-4 {
        let s = format!("{f:e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = e.parse().unwrap_or(0);
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    format!("{f}")
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, lit: &str) -> bool {
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self, depth: usize) -> Option<J> {
        if depth > 200 {
            return None;
        }
        self.ws();
        match *self.b.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut o: Vec<(String, J)> = Vec::new();
                self.ws();
                if self.eat("}") {
                    return Some(J::Obj(o));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return None;
                    }
                    let v = self.value(depth + 1)?;
                    set(&mut o, &k, v);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return if self.eat("}") { Some(J::Obj(o)) } else { None };
                }
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Some(J::Arr(a));
                }
                loop {
                    a.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return if self.eat("]") { Some(J::Arr(a)) } else { None };
                }
            }
            b'"' => self.string().map(J::Str),
            b't' => self.eat("true").then_some(J::Bool(true)),
            b'f' => self.eat("false").then_some(J::Bool(false)),
            b'n' => self.eat("null").then_some(J::Null),
            _ => {
                let s = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.b[s..self.i]).ok()?;
                if t.is_empty() {
                    return None;
                }
                if t.bytes().all(|c| c.is_ascii_digit() || c == b'-') {
                    t.parse::<i128>().ok().map(|n| J::Num(n.to_string()))
                } else {
                    t.parse::<f64>().ok().filter(|f| f.is_finite()).map(|f| J::Num(py_float(f)))
                }
            }
        }
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.b.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        if !self.eat("\"") {
            return None;
        }
        let mut out = String::new();
        loop {
            let s = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.b[s..self.i]).ok()?);
            match *self.b.get(self.i)? {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                _ => {
                    self.i += 1;
                    let c = *self.b.get(self.i)?;
                    self.i += 1;
                    match c {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'/' => out.push('/'),
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        b'u' => {
                            let mut c = self.hex4()?;
                            if (0xD800..0xDC00).contains(&c) && self.eat("\\u") {
                                let lo = self.hex4()?;
                                c = 0x10000 + ((c - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                        }
                        _ => return None,
                    }
                }
            }
        }
    }
}

/// A whole JSON text as an order-keeping value (None when it is not JSON)
pub fn parse_json(s: &str) -> Option<J> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    let v = p.value(0)?;
    p.ws();
    (p.i == p.b.len()).then_some(v)
}

/// Python's `json.dumps(v, ensure_ascii=False)`
pub fn dump_json(v: &J) -> String {
    let mut s = String::new();
    dump_into(v, &mut s);
    s
}

fn dump_str(t: &str, s: &mut String) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{8}' => s.push_str("\\b"),
            '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
}

fn dump_into(v: &J, s: &mut String) {
    match v {
        J::Null => s.push_str("null"),
        J::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        J::Num(n) => s.push_str(n),
        J::Str(t) => dump_str(t, s),
        J::Arr(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                dump_into(x, s);
            }
            s.push(']');
        }
        J::Obj(o) => {
            s.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                dump_str(k, s);
                s.push_str(": ");
                dump_into(x, s);
            }
            s.push('}');
        }
    }
}

/// The tools of a request body (`tools`, a JSON array), each as the text the chat template gets, in the order the client
/// wrote their keys (the server's own parse sorts them)
pub fn ordered_tools(body: &[u8]) -> Option<Vec<String>> {
    let j = parse_json(std::str::from_utf8(body).ok()?)?;
    match j.get("tools")? {
        J::Arr(a) => Some(a.iter().map(dump_json).collect()),
        _ => None,
    }
}

/// A tool call's `arguments` (a JSON text) as (name, value) pairs in the order written, each value as a chat template
/// writes it (a string as itself, anything else as JSON); None when it is not an object
pub fn ordered_args(arguments: &str) -> Option<Vec<(String, String)>> {
    match parse_json(arguments)? {
        J::Obj(o) => Some(o.into_iter().map(|(k, v)| (k, match v { J::Str(s) => s, x => dump_json(&x) })).collect()),
        _ => None,
    }
}

// ------------------------------------------------------------------ control markers in text

/// The length of a control-marker-looking string at the start of `s`: the DSML token, the thinking marks, `<dsml:`, the
/// end-of-turn token and the `<｜...｜>` family
fn marker_len(s: &str) -> Option<usize> {
    for m in [DSML, "<think>", "</think>", "<dsml:", "</dsml:", "<|EOT|>"] {
        if s.starts_with(m) {
            return Some(m.len());
        }
    }
    let rest = s.strip_prefix("<\u{ff5c}")?;
    for (n, (i, c)) in rest.char_indices().enumerate() {
        if rest[i..].starts_with("\u{ff5c}>") {
            return (n > 0).then(|| "<\u{ff5c}".len() + i + "\u{ff5c}>".len());
        }
        if matches!(c, '<' | '>' | '\u{ff5c}') || n >= 48 {
            return None;
        }
    }
    None
}

/// `text` for a prompt: what looks like a control marker wrapped in `LIT_OPEN`..`LIT_CLOSE` (plain text to the
/// tokenizer); an assistant's own text keeps the eight grounding markers it can write. The two private-use
/// characters are dropped from the text first.
pub fn literal(text: &str, assistant: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let c = rest.chars().next().unwrap_or(' ');
        if c == LIT_OPEN || c == LIT_CLOSE {
            i += c.len_utf8();
            continue;
        }
        if let Some(n) = marker_len(rest) {
            let m = &rest[..n];
            if assistant && GROUNDING.contains(&m) {
                out.push_str(m);
            } else {
                out.push(LIT_OPEN);
                out.push_str(m);
                out.push(LIT_CLOSE);
            }
            i += n;
            continue;
        }
        out.push(c);
        i += c.len_utf8();
    }
    out
}

// ------------------------------------------------------------------ messages

/// A part of a user message
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    Text(String),
    /// a picture (the prompt's `<｜deepseek_image｜>`)
    Image,
    ToolResult { id: String, content: ToolContent },
    /// a block of a type the template does not render (`[Unsupported TYPE]`)
    Other(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolContent {
    Str(String),
    List(Vec<Block>),
}

/// An assistant's tool call
#[derive(Clone, Debug, PartialEq)]
pub struct RCall {
    pub id: String,
    /// as the prompt writes it: `NAMESPACE::NAME` or `NAME`
    pub name: String,
    pub args: J,
}

/// A message as the encoder reads it
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RMsg {
    pub role: String,
    pub content: Option<String>,
    pub blocks: Option<Vec<Block>>,
    pub reasoning: Option<String>,
    pub tools: Vec<J>,
    pub calls: Vec<RCall>,
    pub task: Option<String>,
    pub response_format: Option<J>,
    pub wo_eos: bool,
    pub tool_call_id: String,
}

fn split_name(name: &str, ns: Option<&str>) -> Result<(Option<String>, String), String> {
    let (mut ns, mut name) = (ns.map(str::to_string), name.to_string());
    if let Some((p, b)) = name.clone().split_once("::") {
        if ns.as_deref().is_some_and(|n| n != p) {
            return Err(format!("Conflicting tool namespaces: {} != {p}", ns.unwrap_or_default()));
        }
        ns = Some(p.to_string());
        name = b.to_string();
    }
    if name.contains("::") {
        return Err(format!("Tool name must not contain '::': {name}"));
    }
    if ns.as_deref().is_some_and(|n| n.contains("::")) {
        return Err(format!("Tool namespace must not contain '::': {}", ns.unwrap_or_default()));
    }
    Ok((ns, name))
}

fn qualified(name: &str, ns: Option<&J>) -> Result<String, String> {
    let ns = match ns {
        Some(J::Obj(_)) => ns.and_then(|n| n.get("name")).and_then(J::as_str),
        Some(J::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let (ns, name) = split_name(name, ns)?;
    Ok(match ns { None => name, Some(n) => format!("{n}::{name}") })
}

/// V4.1's `tools_from_openai_format` (V4's: just each `function`)
fn tool_functions(tools: &[J], v41: bool) -> Result<Vec<J>, String> {
    let mut out = Vec::new();
    for t in tools {
        let f = t.get("function").cloned().unwrap_or_else(|| t.clone());
        if !v41 {
            out.push(f);
            continue;
        }
        let J::Obj(mut f) = f else { return Err("a tool without a function".into()) };
        if let Some(ns) = t.get("namespace").filter(|n| **n != J::Null) {
            set(&mut f, "namespace", ns.clone());
        }
        let name = f.iter().find(|(k, _)| k == "name").and_then(|(_, v)| v.as_str()).ok_or("a tool without a name")?.to_string();
        let ns = f.iter().find(|(k, _)| k == "namespace").map(|(_, v)| v.clone());
        let q = qualified(&name, ns.as_ref())?;
        set(&mut f, "name", J::Str(q));
        let ns = f.iter().position(|(k, _)| k == "namespace").map(|p| f.remove(p).1);
        if let Some(J::Obj(n)) = ns {
            let d = n.iter().find(|(k, _)| k == "description").map(|(_, v)| v.clone()).unwrap_or(J::Null);
            if d.truthy() {
                let own = f.iter().find(|(k, _)| k == "description").and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
                set(&mut f, "description", J::Str(format!("{}\n{own}", d.as_str().unwrap_or(""))));
            }
        }
        out.push(J::Obj(f));
    }
    Ok(out)
}

fn text_of_content(v: Option<&J>) -> Option<String> {
    match v {
        Some(J::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

fn blocks_of(v: &[J], strict: bool) -> Result<Vec<Block>, String> {
    let mut out = Vec::new();
    for b in v {
        let t = b.get("type").and_then(J::as_str).unwrap_or("");
        out.push(match t {
            "text" => {
                let text = b.get("text").and_then(J::as_str).unwrap_or("").to_string();
                if strict && text.contains(IMAGE) {
                    return Err(format!("Text block contains image placeholder '{IMAGE}'. Images should be separate content blocks."));
                }
                Block::Text(text)
            }
            "image" | "image_url" => Block::Image,
            "tool_result" => {
                let content = match b.get("content") {
                    Some(J::Arr(a)) => ToolContent::List(blocks_of(a, strict)?),
                    Some(J::Str(s)) => ToolContent::Str(s.clone()),
                    _ => ToolContent::Str(String::new()),
                };
                Block::ToolResult { id: b.get("tool_use_id").and_then(J::as_str).unwrap_or("").to_string(), content }
            }
            other => Block::Other(other.to_string()),
        });
    }
    Ok(out)
}

impl RMsg {
    /// A message from its OpenAI-format JSON (the reference's input form: `content` a string or a list of blocks,
    /// `reasoning_content`, `tool_calls`, `tools` and the encoder's own `task`, `wo_eos`)
    pub fn from_json(j: &J, v41: bool) -> Result<RMsg, String> {
        let role = j.get("role").and_then(J::as_str).ok_or("a message without a role")?.to_string();
        let mut m = RMsg { role: role.clone(), ..Default::default() };
        let content = j.get("content");
        if v41 {
            if let Some(J::Str(s)) = content {
                if s.contains(IMAGE) {
                    return Err(format!("Message content contains image special token '{IMAGE}'. Images should be provided as image content blocks."));
                }
            }
            if let Some(J::Str(s)) = j.get("reasoning_content") {
                if s.contains(IMAGE) {
                    return Err(format!("reasoning_content contains image special token '{IMAGE}'"));
                }
            }
        }
        m.content = text_of_content(content);
        let mut list = match content {
            Some(J::Arr(a)) => Some(blocks_of(a, v41)?),
            _ => None,
        };
        if let Some(J::Arr(a)) = j.get("content_blocks") {
            if role == "user" || (role == "tool" && list.is_none()) {
                list = Some(blocks_of(a, v41)?);
            }
        }
        match role.as_str() {
            "tool" => {
                m.tool_call_id = j.get("tool_call_id").and_then(J::as_str).unwrap_or("").to_string();
                m.blocks = Some(vec![Block::ToolResult {
                    id: m.tool_call_id.clone(),
                    content: match list { Some(l) => ToolContent::List(l), None => ToolContent::Str(m.content.clone().unwrap_or_default()) },
                }]);
            }
            "user" => m.blocks = Some(list.unwrap_or_else(|| vec![Block::Text(m.content.clone().unwrap_or_default())])),
            _ => m.blocks = list,
        }
        m.reasoning = text_of_content(j.get("reasoning_content"));
        if let Some(J::Arr(t)) = j.get("tools") {
            m.tools = t.clone();
        }
        if let Some(J::Arr(c)) = j.get("tool_calls") {
            for tc in c {
                let f = tc.get("function").ok_or("a tool call without a function")?;
                let name = f.get("name").and_then(J::as_str).ok_or("a tool call without a name")?;
                let ns = tc.get("namespace").filter(|n| truthy_j(n)).or_else(|| f.get("namespace").filter(|n| truthy_j(n)));
                let (ns, bare) = if v41 { split_name(name, ns.and_then(J::as_str))? } else { (None, name.to_string()) };
                let mut args = f.get("arguments").cloned().unwrap_or(J::Null);
                for _ in 0..2 {
                    if let J::Str(s) = &args {
                        match parse_json(s) {
                            Some(p) => args = p,
                            None => break,
                        }
                    }
                }
                let args = match args {
                    J::Obj(_) => args,
                    other => J::Obj(vec![("arguments".into(), f.get("arguments").cloned().unwrap_or(other))]),
                };
                let id = tc.get("id").and_then(J::as_str).or_else(|| f.get("id").and_then(J::as_str)).unwrap_or("").to_string();
                m.calls.push(RCall { id, name: match ns { None => bare, Some(n) => format!("{n}::{bare}") }, args });
            }
        }
        m.task = j.get("task").and_then(J::as_str).map(str::to_string);
        m.response_format = j.get("response_format").filter(|r| truthy_j(r)).cloned();
        m.wo_eos = matches!(j.get("wo_eos"), Some(J::Bool(true)));
        Ok(m)
    }
}

fn truthy_j(j: &J) -> bool {
    j.truthy()
}

// ------------------------------------------------------------------ encoding

/// How a prompt is made
pub struct Opts {
    /// V4.1 (spaced tags, the System token, mid-conversation systems, pictures) or V4
    pub v41: bool,
    /// text of messages that looks like a control marker is plain text (V4.1-1214's reference; the older checkpoints' did not)
    pub protect: bool,
    pub thinking: bool,
    pub drop_thinking: bool,
    pub bos: bool,
    /// the effort's text, written once ahead of the conversation in thinking mode
    pub effort_prompt: String,
}

/// V4.1's effort text for a budget
pub fn effort_text(budget: u8) -> String {
    format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
}

/// A V4.1 `reasoning_effort` as the reference reads it: an integer 1..=100, or low / high / max (50 / 75 / 100)
pub fn effort_budget(e: &J) -> Result<u8, String> {
    match e {
        J::Null => Ok(75),
        J::Str(s) if s == "low" => Ok(50),
        J::Str(s) if s == "high" => Ok(75),
        J::Str(s) if s == "max" => Ok(100),
        J::Num(n) if n.parse::<i64>().is_ok_and(|n| (1..=100).contains(&n)) => Ok(n.parse::<i64>().unwrap_or(75) as u8),
        other => Err(format!("Invalid reasoning effort for deepseek_v41: {}, should be int within [1,100] or low, high, max", dump_json(other))),
    }
}

fn merge_tool_messages(messages: Vec<RMsg>, v41: bool) -> Vec<RMsg> {
    let mut merged: Vec<RMsg> = Vec::new();
    for m in messages {
        match m.role.as_str() {
            "tool" => {
                let block = m.blocks.clone().unwrap_or_default();
                if merged.last().is_some_and(|p| p.role == "user" && p.blocks.is_some()) {
                    if let Some(b) = merged.last_mut().and_then(|p| p.blocks.as_mut()) {
                        b.extend(block);
                    }
                } else {
                    merged.push(RMsg { role: "user".into(), blocks: Some(block), ..Default::default() });
                }
            }
            "user" => {
                let blocks = m.blocks.clone().unwrap_or_else(|| vec![Block::Text(m.content.clone().unwrap_or_default())]);
                if merged.last().is_some_and(|p| p.role == "user" && p.blocks.is_some() && p.task.is_none()) {
                    if let Some(b) = merged.last_mut().and_then(|p| p.blocks.as_mut()) {
                        b.extend(blocks);
                    }
                } else {
                    let mut n = m;
                    n.blocks = Some(blocks);
                    if !v41 {
                        n.tools = Vec::new();
                    }
                    merged.push(n);
                }
            }
            _ => merged.push(m),
        }
    }
    merged
}

fn sort_tool_results(messages: &mut [RMsg]) {
    let mut order: Vec<(String, usize)> = Vec::new();
    for m in messages.iter_mut() {
        if m.role == "assistant" && !m.calls.is_empty() {
            order = m.calls.iter().enumerate().filter(|(_, c)| !c.id.is_empty()).map(|(i, c)| (c.id.clone(), i)).collect();
        } else if m.role == "user" {
            let Some(blocks) = m.blocks.as_mut() else { continue };
            let idx: Vec<usize> = (0..blocks.len()).filter(|&i| matches!(blocks[i], Block::ToolResult { .. })).collect();
            if idx.len() > 1 && !order.is_empty() {
                let mut results: Vec<Block> = idx.iter().map(|&i| blocks[i].clone()).collect();
                let key = |b: &Block| match b {
                    Block::ToolResult { id, .. } => order.iter().find(|(o, _)| o == id).map_or(0, |(_, p)| *p),
                    _ => 0,
                };
                results.sort_by_key(key);
                for (k, &i) in idx.iter().enumerate() {
                    blocks[i] = results[k].clone();
                }
            }
        }
    }
}

fn last_user_index(messages: &[RMsg], v41: bool) -> Option<usize> {
    (0..messages.len()).rev().find(|&i| {
        let m = &messages[i];
        if v41 {
            if m.role == "user" || (m.role == "system" && i > 0) {
                if let Some(b) = m.blocks.as_ref().filter(|b| !b.is_empty()) {
                    return b.iter().any(|b| matches!(b, Block::Text(_) | Block::Image));
                }
                true
            } else {
                false
            }
        } else {
            m.role == "user" || m.role == "developer"
        }
    })
}

fn drop_thinking_messages(messages: &[RMsg], v41: bool) -> Vec<RMsg> {
    let last = last_user_index(messages, v41);
    let mut out = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let keep = ["user", "system", "tool", "latest_reminder", "direct_search_results"].contains(&m.role.as_str()) || last.is_none_or(|l| i >= l);
        if keep {
            out.push(m.clone());
        } else if m.role == "assistant" {
            let mut m = m.clone();
            m.reasoning = None;
            out.push(m);
        }
    }
    out
}

fn tools_text(schemas: &str, v41: bool) -> String {
    let (blk, inv, par) = if v41 { (" calls", " invoke", " parameter") } else { ("tool_calls", "invoke", "parameter") };
    format!("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML}{blk}>\" block like the following:\n\n\
<{DSML}{blk}>\n<{DSML}{inv} name=\"$TOOL_NAME\">\n<{DSML}{par} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML}{par}>\n...\n</{DSML}{inv}>\n\
<{DSML}{inv} name=\"$TOOL_NAME2\">\n...\n</{DSML}{inv}>\n</{DSML}{blk}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n{schemas}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
}

const TASKS: [(&str, &str); 6] = [("action", "<\u{ff5c}action\u{ff5c}>"), ("query", "<\u{ff5c}query\u{ff5c}>"), ("authority", "<\u{ff5c}authority\u{ff5c}>"),
                                  ("domain", "<\u{ff5c}domain\u{ff5c}>"), ("title", "<\u{ff5c}title\u{ff5c}>"), ("read_url", "<\u{ff5c}read_url\u{ff5c}>")];

struct Enc<'a> {
    o: &'a Opts,
}

impl Enc<'_> {
    /// message text: plain text, its control-marker-looking parts protected
    fn text(&self, s: &str, assistant: bool) -> String {
        if self.o.protect { literal(s, assistant) } else { s.to_string() }
    }

    fn render_tools(&self, tools: &[J]) -> Result<String, String> {
        let fns = tool_functions(tools, self.o.v41)?;
        let schemas: Vec<String> = fns.iter().map(dump_json).collect();
        Ok(tools_text(&self.text(&schemas.join("\n"), false), self.o.v41))
    }

    fn call_text(&self, c: &RCall) -> String {
        let (inv, par) = if self.o.v41 { (" invoke", " parameter") } else { ("invoke", "parameter") };
        let mut params = Vec::new();
        if let J::Obj(a) = &c.args {
            for (k, v) in a {
                let (is_str, val) = match v { J::Str(s) => ("true", s.clone()), x => ("false", dump_json(x)) };
                params.push(format!("<{DSML}{par} name=\"{}\" string=\"{is_str}\">{}</{DSML}{par}>", self.text(k, true), self.text(&val, true)));
            }
        }
        format!("<{DSML}{inv} name=\"{}\">\n{}\n</{DSML}{inv}>", self.text(&c.name, false), params.join("\n"))
    }

    fn user_parts(&self, blocks: &[Block]) -> String {
        let mut parts = Vec::new();
        for b in blocks {
            parts.push(match b {
                Block::Text(t) => self.text(t, false),
                Block::Image => IMAGE.to_string(),
                Block::ToolResult { content, .. } => {
                    let c = match content {
                        ToolContent::Str(s) => self.text(s, false),
                        ToolContent::List(l) => l.iter().map(|b| match b {
                            Block::Text(t) => self.text(t, false),
                            Block::Image => IMAGE.to_string(),
                            Block::Other(t) => format!("[Unsupported {t}]"),
                            Block::ToolResult { .. } => "[Unsupported tool_result]".to_string(),
                        }).collect::<Vec<_>>().join("\n\n"),
                    };
                    format!("<tool_result>{c}</tool_result>")
                }
                Block::Other(t) => format!("[Unsupported {t}]"),
            });
        }
        parts.join("\n\n")
    }

    fn render(&self, index: usize, messages: &[RMsg], drop_thinking: bool) -> Result<String, String> {
        let o = self.o;
        let msg = &messages[index];
        let last_user = last_user_index(messages, o.v41);
        let after_last = |i: usize| last_user.is_none_or(|l| i > l);
        let effort = if index == 0 && o.thinking { o.effort_prompt.as_str() } else { "" };
        let mut p = String::new();
        if o.v41 && index == 0 && (!effort.is_empty() || msg.role == "system") {
            p += SYSTEM;
        }
        p += effort;
        match msg.role.as_str() {
            "system" => {
                if o.v41 && index > 0 {
                    p += SYSTEM;
                }
                p += &self.text(msg.content.as_deref().unwrap_or(""), false);
                if !msg.tools.is_empty() {
                    p += "\n\n";
                    p += &self.render_tools(&msg.tools)?;
                }
                if let Some(r) = &msg.response_format {
                    p += &format!("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}", self.text(&dump_json(r), false));
                }
            }
            "developer" if !o.v41 => {
                let c = msg.content.as_deref().filter(|c| !c.is_empty()).ok_or("Invalid message for role `developer`")?;
                p += USER;
                p += &self.text(c, false);
                if !msg.tools.is_empty() {
                    p += "\n\n";
                    p += &self.render_tools(&msg.tools)?;
                }
                if let Some(r) = &msg.response_format {
                    p += &format!("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}", self.text(&dump_json(r), false));
                }
            }
            "user" => {
                p += USER;
                match msg.blocks.as_ref().filter(|b| !b.is_empty()) {
                    Some(b) => p += &self.user_parts(b),
                    None => p += &self.text(msg.content.as_deref().unwrap_or(""), false),
                }
            }
            "latest_reminder" => {
                p += REMINDER;
                p += &self.text(msg.content.as_deref().unwrap_or(""), false);
            }
            "tool" => return Err("deepseek merges tool messages into user; preprocess with merge_tool_messages".into()),
            "assistant" => {
                let blk = if o.v41 { " calls" } else { "tool_calls" };
                let mut tc = String::new();
                if !msg.calls.is_empty() {
                    let list: Vec<String> = msg.calls.iter().map(|c| self.call_text(c)).collect();
                    tc = format!("\n\n<{DSML}{blk}>\n{}\n</{DSML}{blk}>", list.join("\n"));
                }
                let prev_task = index > 0 && messages[index - 1].task.is_some();
                let mut thinking = String::new();
                if o.thinking && !prev_task && (!drop_thinking || after_last(index)) {
                    thinking = format!("{}</think>", self.text(msg.reasoning.as_deref().unwrap_or(""), true));
                }
                p += &thinking;
                p += &self.text(msg.content.as_deref().unwrap_or(""), true);
                p += &tc;
                if !msg.wo_eos {
                    p += EOS;
                }
            }
            other => return Err(format!("Unknown role: {other}")),
        }
        if index + 1 < messages.len() && !["assistant", "latest_reminder"].contains(&messages[index + 1].role.as_str()) {
            return Ok(p);
        }
        if let Some(task) = &msg.task {
            let tok = TASKS.iter().find(|(n, _)| *n == task.as_str()).ok_or(format!("Invalid task: '{task}'"))?.1;
            if task != "action" {
                p += tok;
            } else {
                p += ASSISTANT;
                p += if o.thinking { "<think>" } else { "</think>" };
                p += tok;
            }
        } else if msg.role == "user" || (o.v41 && msg.role == "system" && index > 0) || (!o.v41 && msg.role == "developer") {
            p += ASSISTANT;
            // the thinking opens when it is kept (not dropped), or this is the last user turn or after it
            if o.thinking && (!drop_thinking || last_user.is_none_or(|l| index >= l)) {
                p += "<think>";
            } else {
                p += "</think>";
            }
        }
        Ok(p)
    }
}

/// The reference's `encode_messages`: `context` (earlier turns already part of the conversation) and `messages`, as a prompt
pub fn encode(context: Vec<RMsg>, messages: Vec<RMsg>, o: &Opts) -> Result<String, String> {
    let mut messages = merge_tool_messages(messages, o.v41);
    let context = merge_tool_messages(context, o.v41);
    let ctx_n = context.len();
    let mut all = context;
    all.append(&mut messages);
    sort_tool_results(&mut all);
    let messages = all.split_off(ctx_n);
    let context = all;
    let mut full: Vec<RMsg> = context.iter().chain(messages.iter()).cloned().collect();
    let drop = o.drop_thinking && !full.iter().any(|m| !m.tools.is_empty());
    let (n, ctx_len) = if o.thinking && drop {
        full = drop_thinking_messages(&full, o.v41);
        let n = full.len() - drop_thinking_messages(&context, o.v41).len();
        (n, full.len() - n)
    } else {
        (messages.len(), context.len())
    };
    let enc = Enc { o };
    let mut prompt = String::new();
    if o.bos && context.is_empty() {
        prompt += BOS;
    }
    for i in 0..n {
        prompt += &enc.render(i + ctx_len, &full, drop)?;
    }
    Ok(prompt)
}

// ------------------------------------------------------------------ the server's chat functions

/// The model's kind of prompt
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// V4-Flash: `pre` is the effort's text
    V4,
    /// V4.1-1017: tools and tool results only (the tool-free path is the older function)
    V41,
    /// V4.1-1214: everything, with control markers in text protected
    V41Protected,
}

/// Whether a conversation has anything the tool-capable encoder is for
pub fn needs_tools(messages: &[Message], tools: &[String]) -> bool {
    !tools.is_empty() || messages.iter().any(|m| m.role == "tool" || !m.calls.is_empty())
}

/// A user message's text as blocks: each picture marker a picture, the pieces between them text, all joined by blank lines
/// as the reference joins a message's blocks
fn user_blocks(text: &str, images: bool) -> Vec<Block> {
    if !images || !text.contains(IMAGE) {
        return vec![Block::Text(text.to_string())];
    }
    let mut out = Vec::new();
    let mut parts = text.split(IMAGE).peekable();
    while let Some(t) = parts.next() {
        if !t.is_empty() {
            out.push(Block::Text(t.to_string()));
        }
        if parts.peek().is_some() {
            out.push(Block::Image);
        }
    }
    out
}

/// The type a tool's schema gives parameter `key` of function `name`
fn schema_type<'a>(tools: &'a [J], name: &str, key: &str) -> Option<&'a str> {
    tools.iter().map(|t| t.get("function").unwrap_or(t)).find(|f| f.get("name").and_then(J::as_str) == Some(name))
        .and_then(|f| f.get("parameters")?.get("properties")?.get(key)?.get("type")?.as_str())
}

fn call_of(c: &ToolCall, tools: &[J]) -> RCall {
    let args = c.args.iter().map(|(k, raw)| {
        let v = match schema_type(tools, &c.name, k) {
            Some("string") => J::Str(raw.clone()),
            _ => match parse_json(raw) {
                Some(J::Str(_)) | None => J::Str(raw.clone()),
                Some(j) => j,
            },
        };
        (k.clone(), v)
    }).collect();
    RCall { id: String::new(), name: c.name.clone(), args: J::Obj(args) }
}

/// A server conversation as a prompt in `dialect`: the effort a thinking budget (V4.1: its number; V4: `pre` the text)
pub fn chat(messages: &[Message], effort: Effort, tools: &[String], dialect: Dialect, pre: &str) -> Result<String, String> {
    let v41 = dialect != Dialect::V4;
    let thinking = !matches!(effort, Effort::Low);
    let tool_js: Vec<J> = tools.iter().filter_map(|t| parse_json(t)).collect();
    let mut msgs: Vec<RMsg> = Vec::new();
    for m in messages {
        let (reasoning, content) = match m.content.rsplit_once("</think>") {
            Some((head, tail)) => (m.reasoning.map(str::to_string).or_else(|| Some(head.trim_start_matches("<think>").to_string())), tail),
            None => (m.reasoning.map(str::to_string), m.content),
        };
        msgs.push(match m.role {
            "user" => RMsg { role: "user".into(), blocks: Some(user_blocks(m.content, v41)), ..Default::default() },
            "tool" => RMsg { role: "tool".into(), blocks: Some(vec![Block::ToolResult { id: String::new(), content: ToolContent::Str(m.content.to_string()) }]), ..Default::default() },
            "assistant" => RMsg { role: "assistant".into(), content: Some(content.to_string()), reasoning, calls: m.calls.iter().map(|c| call_of(c, &tool_js)).collect(), ..Default::default() },
            _ => RMsg { role: "system".into(), content: Some(m.content.to_string()), ..Default::default() },
        });
    }
    if !tool_js.is_empty() {
        match msgs.first_mut() {
            Some(f) if f.role == "system" => f.tools = tool_js,
            _ => msgs.insert(0, RMsg { role: "system".into(), content: Some(String::new()), tools: tool_js, ..Default::default() }),
        }
    }
    let effort_prompt = if v41 {
        match effort {
            Effort::Low => String::new(),
            Effort::Medium => effort_text(50),
            Effort::High => effort_text(75),
            Effort::Max => effort_text(100),
            Effort::Budget(n) => effort_text(n.clamp(1, 100)),
        }
    } else {
        pre.to_string()
    };
    encode(Vec::new(), msgs, &Opts { v41, protect: dialect == Dialect::V41Protected, thinking, drop_thinking: true, bos: true, effort_prompt })
}

// ------------------------------------------------------------------ the model's reply

/// The tool calls in an answer written in DSML (either dialect), and the text before the first: each call's name and
/// parameters in the order written, a string parameter as its text, any other as its JSON (`string="false"`). A call
/// without its closing tag (an answer cut short) is not one.
pub fn dsml_tool_calls(answer: &str) -> (String, Vec<ToolCall>) {
    for (blk, inv, par) in [(" calls", " invoke", " parameter"), ("tool_calls", "invoke", "parameter")] {
        let open = format!("<{DSML}{blk}>");
        let Some(start) = answer.find(&open) else { continue };
        let inv_open = format!("<{DSML}{inv} name=\"");
        let inv_close = format!("</{DSML}{inv}>");
        let par_open = format!("<{DSML}{par} name=\"");
        let par_close = format!("</{DSML}{par}>");
        let mut calls = Vec::new();
        let mut rest = &answer[start + open.len()..];
        while let Some(i) = rest.find(&inv_open) {
            let after = &rest[i + inv_open.len()..];
            let Some(ne) = after.find("\">") else { break };
            let name = after[..ne].to_string();
            let body = &after[ne + 2..];
            let Some(end) = body.find(&inv_close) else { break };
            let mut args = Vec::new();
            let mut b = &body[..end];
            while let Some(p) = b.find(&par_open) {
                let a = &b[p + par_open.len()..];
                let Some(ke) = a.find('"') else { break };
                let key = a[..ke].to_string();
                let Some(ve) = a.find("\">") else { break };
                let v = &a[ve + 2..];
                let Some(close) = v.find(&par_close) else { break };
                args.push((key, v[..close].to_string()));
                b = &v[close + par_close.len()..];
            }
            if !name.is_empty() {
                calls.push(ToolCall { name, args });
            }
            rest = &body[end + inv_close.len()..];
        }
        return (answer[..start].trim_end().to_string(), calls);
    }
    (answer.to_string(), Vec::new())
}

/// An answer in DSML: it has one of the two tool-call block marks
pub fn has_dsml_calls(answer: &str) -> bool {
    answer.contains(&format!("<{DSML} calls>")) || answer.contains(&format!("<{DSML}tool_calls>"))
}

/// A call's arguments as the JSON text a tool-call history writes (OpenAI's `arguments`): the pairs in order, a value that
/// is JSON as that JSON, any other as a string
pub fn args_json(args: &[(String, String)]) -> String {
    let c = call_of(&ToolCall { name: String::new(), args: args.to_vec() }, &[]);
    dump_json(&c.args)
}
