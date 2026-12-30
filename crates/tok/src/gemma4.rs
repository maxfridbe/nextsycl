//! Text-only Gemma 4 turns. The local formatter never executes a GGUF template.
//! Format reference: google/gemma-4-31B-it, Unsloth GGUF c1ac76e9.
use super::{Effort, Message, ToolCall, LIT_CLOSE, LIT_OPEN};
use serde_json::Value;
const QUOTE: &str = "<|\"|>";

fn literal(s: &str) -> String {
    format!(
        "{LIT_OPEN}{}{LIT_CLOSE}",
        s.replace([LIT_OPEN, LIT_CLOSE], "")
    )
}
fn value(v: &Value, schema: bool) -> String {
    match v {
        Value::String(s) => format!("{QUOTE}{}{QUOTE}", literal(s)),
        Value::Array(a) => format!(
            "[{}]",
            a.iter()
                .map(|x| value(x, schema))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, x)| {
                    let val = if schema && k == "type" && x.is_string() {
                        value(
                            &Value::String(x.as_str().unwrap_or_default().to_uppercase()),
                            false,
                        )
                    } else {
                        value(x, schema)
                    };
                    format!("{}:{val}", literal(k))
                })
                .collect::<Vec<_>>()
                .join(",")
        ),
        _ => v.to_string(),
    }
}

pub fn gemma4_chat(messages: &[Message], _effort: Effort, tools: &[String]) -> String {
    let mut s = String::from("<bos>");
    let system = messages
        .iter()
        .filter(|m| matches!(m.role, "system" | "developer"))
        .map(|m| m.content.trim())
        .collect::<Vec<_>>();
    let mut functions = Vec::new();
    if !system.is_empty() || !tools.is_empty() {
        s += "<|turn>system\n";
        s += &literal(&system.join("\n\n"));
        for tool in tools {
            if let Ok(mut t) = serde_json::from_str::<Value>(tool) {
                if t["function"].is_object() {
                    t = t["function"].take();
                }
                if let Some(name) = t["name"].as_str().map(str::to_owned) {
                    if let Some(o) = t.as_object_mut() {
                        o.remove("name");
                        o.remove("strict");
                    }
                    s += &format!(
                        "<|tool>declaration:{}{}<tool|>",
                        literal(&name),
                        value(&t, true)
                    );
                    functions.push((name, t));
                }
            }
        }
        s += "<turn|>\n";
    }
    let mut names = std::collections::VecDeque::new();
    let mut response = false;
    for m in messages {
        match m.role {
            "system" | "developer" => continue,
            "tool" => {
                let name = names.pop_front().unwrap_or("unknown");
                let raw = serde_json::from_str::<Value>(m.content)
                    .unwrap_or_else(|_| Value::String(m.content.into()));
                let data = if raw.is_object() {
                    raw
                } else {
                    serde_json::json!({"value":raw})
                };
                s += &format!(
                    "<|tool_response>response:{}{}<tool_response|>",
                    literal(name),
                    value(&data, false)
                );
                response = true;
                continue;
            }
            "assistant" => {
                if !response {
                    s += "<|turn>model\n";
                }
                s += &literal(m.content.trim());
                for call in m.calls {
                    names.push_back(&call.name);
                    let schema = functions
                        .iter()
                        .find(|(k, _)| k == &call.name)
                        .map(|(_, v)| &v["parameters"]["properties"]);
                    let args = Value::Object(
                        call.args
                            .iter()
                            .map(|(k, v)| {
                                let string = schema.is_none_or(|p| p[k]["type"] == "string");
                                let arg = if string {
                                    Value::String(v.clone())
                                } else {
                                    serde_json::from_str(v)
                                        .unwrap_or_else(|_| Value::String(v.clone()))
                                };
                                (k.clone(), arg)
                            })
                            .collect(),
                    );
                    s += &format!(
                        "<|tool_call>call:{}{}<tool_call|>",
                        literal(&call.name),
                        value(&args, false)
                    );
                }
            }
            _ => {
                s += "<|turn>user\n";
                s += &literal(m.content.trim());
            }
        }
        if m.calls.is_empty() {
            s += "<turn|>\n";
        }
        response = false;
    }
    if !response {
        s += "<|turn>model\n<|channel>thought\n<channel|>";
    }
    s
}

// Parse Gemma's unquoted keys and delimiter-quoted strings. Reject malformed
// calls and bound nesting so a partial model output never dispatches a tool.
fn parse(input: &mut &str, depth: usize) -> Option<Value> {
    if depth > 32 {
        return None;
    }
    *input = input.trim_start();
    if let Some(rest) = input.strip_prefix(QUOTE) {
        let (s, tail) = rest.split_once(QUOTE)?;
        *input = tail;
        return Some(Value::String(s.into()));
    }
    if input.starts_with('{') || input.starts_with('[') {
        let obj = input.starts_with('{');
        let end = if obj { '}' } else { ']' };
        *input = input.get(1..)?.trim_start();
        let mut o = serde_json::Map::new();
        let mut a = Vec::new();
        while !input.starts_with(end) {
            if obj {
                let (key, rest) = input.split_once(':')?;
                let key = key.trim().trim_matches('"');
                if key.is_empty() || key.contains(['{', '}', ',', '[', ']']) {
                    return None;
                }
                *input = rest;
                if o.insert(key.into(), parse(input, depth + 1)?).is_some() {
                    return None;
                }
            } else {
                a.push(parse(input, depth + 1)?);
            }
            *input = input.trim_start();
            if input.starts_with(end) {
                break;
            }
            *input = input.strip_prefix(',')?.trim_start();
        }
        *input = input.get(1..)?;
        return Some(if obj {
            Value::Object(o)
        } else {
            Value::Array(a)
        });
    }
    let mut parser = serde_json::Deserializer::from_str(input).into_iter::<Value>();
    let result = parser.next()?.ok()?;
    *input = input.get(parser.byte_offset()..)?;
    Some(result)
}
pub(super) fn calls(answer: &str) -> Option<(String, Vec<ToolCall>)> {
    let (text, mut rest) = answer.split_once("<|tool_call>")?;
    let mut calls = Vec::new();
    loop {
        let start = rest.trim_start().strip_prefix("call:")?;
        let (name, body) = start.split_at(start.find('{')?);
        let name = name.trim();
        if name.is_empty() || name.contains(char::is_whitespace) {
            return None;
        }
        let mut tail = body;
        let args = parse(&mut tail, 0)?
            .as_object()?
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string()),
                )
            })
            .collect();
        calls.push(ToolCall {
            name: name.to_owned(),
            args,
        });
        tail = tail.trim_start().strip_prefix("<tool_call|>")?.trim_start();
        if tail.is_empty() {
            break;
        }
        rest = tail.strip_prefix("<|tool_call>")?;
    }
    Some((text.trim_end().into(), calls))
}

// Gemma has no word-level pre-split. A full rescan for each adjacent merge
// would be quadratic for long prompts. Keep immutable UTF-8 boundaries and
// discard stale pairs when either neighbor has since been merged.
pub(super) fn merge(
    piece: &str,
    ranks: &std::collections::HashMap<(String, String), usize>,
    out: &mut Vec<String>,
) {
    use std::{cmp::Reverse, collections::BinaryHeap};
    let at: Vec<_> = piece
        .char_indices()
        .map(|(i, _)| i)
        .chain([piece.len()])
        .collect();
    let n = at.len() - 1;
    let mut next: Vec<_> = (1..=n).collect();
    let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
    let mut heap = BinaryHeap::new();
    let push = |i: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
        if i >= n || next[i] >= n {
            return;
        }
        let j = next[i];
        let k = next[j];
        let key = (piece[at[i]..at[j]].into(), piece[at[j]..at[k]].into());
        if let Some(&rank) = ranks.get(&key) {
            heap.push(Reverse((rank, i, j, k)));
        }
    };
    for i in 0..n {
        push(i, &next, &mut heap);
    }
    while let Some(Reverse((_, i, j, k))) = heap.pop() {
        if next[i] != j || next[j] != k {
            continue;
        }
        next[i] = k;
        next[j] = usize::MAX;
        prev[k] = i;
        push(prev[i], &next, &mut heap);
        push(i, &next, &mut heap);
    }
    let mut i = 0;
    while i < n {
        out.push(piece[at[i]..at[next[i]]].to_owned());
        i = next[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merge_priority_and_stale_neighbors() {
        let mut parts = Vec::new();
        let ranks = [
            (("a".into(), "b".into()), 1),
            (("b".into(), "c".into()), 0),
            (("a".into(), "bc".into()), 2),
        ]
        .into_iter()
        .collect();
        merge("abcabcéab", &ranks, &mut parts);
        assert_eq!(parts, ["abc", "abc", "é", "ab"]);
    }
    #[test]
    fn tool_results_resume_the_same_turn() {
        let tools = [r#"{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}}"#.into()];
        let call = ToolCall {
            name: "lookup".into(),
            args: vec![("code".into(), "007".into())],
        };
        let m = [
            Message {
                role: "user",
                content: "Find my parcel.",
                ..Default::default()
            },
            Message {
                role: "assistant",
                calls: &[call],
                ..Default::default()
            },
            Message {
                role: "tool",
                content: r#"{"locker":731}"#,
                ..Default::default()
            },
        ];
        let text = gemma4_chat(&m, Effort::Low, &tools).replace([LIT_OPEN, LIT_CLOSE], "");
        assert!(text.contains("<|tool>declaration:lookup{"));
        assert!(text.ends_with(r#"<|tool_call>call:lookup{code:<|"|>007<|"|>}<tool_call|><|tool_response>response:lookup{locker:731}<tool_response|>"#));
        assert!(super::super::ASSISTANT_TURNS.contains(&"<|turn>model"));
    }

    #[test]
    fn turns_and_calls() {
        let m = [Message {
            role: "user",
            content: "Hi",
            ..Default::default()
        }];
        let text = gemma4_chat(&m, Effort::Low, &[]).replace([LIT_OPEN, LIT_CLOSE], "");
        assert_eq!(
            text,
            "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        let call = r#"<|tool_call>call:find{city:<|"|>Paris, TX<|"|>,days:3,options:[true,{x:42}]}<tool_call|>"#;
        let (_, c) = calls(&call.repeat(2)).unwrap();
        assert_eq!(c.len(), 2);
        assert!(c[0].args.contains(&("city".into(), "Paris, TX".into())));
        assert!(c[0]
            .args
            .contains(&("options".into(), r#"[true,{"x":42}]"#.into())));
        assert!(calls("<|tool_call>call:find{days:").is_none());
    }
}
