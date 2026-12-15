//! DeepSeek-R1's template: tool-call and output marks for a history.

use crate::{Effort, Message, ToolCall};

#[test]
fn r1_writes_tool_history_as_its_template_does_and_is_unchanged_without() {
    let calls = [ToolCall { name: "f".into(), args: vec![("a".into(), "1".into()), ("b".into(), "x".into())] }];
    let m = [Message { role: "user", content: "q", ..Default::default() }, Message { role: "assistant", content: "", calls: &calls, ..Default::default() },
             Message { role: "tool", content: "out", ..Default::default() }];
    let p = crate::deepseek_chat(&m, Effort::Low, &[]);
    assert_eq!(p, "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>q<\u{ff5c}Assistant\u{ff5c}><\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}><\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>function<\u{ff5c}tool\u{2581}sep\u{ff5c}>f\n```json\n{\"a\": 1, \"b\": \"x\"}\n```<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}><\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}><\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}tool\u{2581}outputs\u{2581}begin\u{ff5c}><\u{ff5c}tool\u{2581}output\u{2581}begin\u{ff5c}>out<\u{ff5c}tool\u{2581}output\u{2581}end\u{ff5c}><\u{ff5c}tool\u{2581}outputs\u{2581}end\u{ff5c}>");
    assert_eq!(crate::deepseek_chat(&m[..1], Effort::Low, &[]), "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>q<\u{ff5c}Assistant\u{ff5c}>");
}
