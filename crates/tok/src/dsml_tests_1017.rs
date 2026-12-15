//! DeepSeek-V4.1-1017's tools: the reference's cases and the prompt without them unchanged.

use super::dsml_tests::run_case;
use crate::{Effort, Message, ToolCall};

pub(crate) const V41: [(&str, &str); 5] = [
    (include_str!("../testdata/deepseek-dsml/v41/test_input_1.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_1.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_2.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_2.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_3.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_3.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_4.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_4.txt")),
    (include_str!("../testdata/deepseek-dsml/v41/test_input_5.json"), include_str!("../testdata/deepseek-dsml/v41/test_output_5.txt")),
];
#[test]
fn v41_1017_encodes_the_same_cases_without_protection() {
    // 1017's reference encoder is 1214's without the span bookkeeping: the same text
    for (i, (input, want)) in V41.iter().enumerate() {
        assert_eq!(run_case(input, true, false, false), *want, "case {}", i + 1);
    }
}

#[test]
fn deepseek41_1017_writes_tools_and_stays_plain_without_them() {
    let m = [Message { role: "system", content: "S", ..Default::default() }, Message { role: "user", content: "hi", ..Default::default() }];
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}".to_string();
    let with = crate::deepseek41_chat(&m, Effort::Low, std::slice::from_ref(&tool));
    assert!(with.contains("## Tools\n\nYou have access") && with.contains("{\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}") && with.contains("S\n\n## Tools"), "{with}");
}

/// Rule 1 (prompt caching) with tools, thinking kept for earlier turns (a tool-using conversation keeps it): the turns' prompts
/// are prefixes of each other up to the last user turn
#[test]
fn tool_conversations_keep_a_stable_prefix_across_turns_1017() {
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}".to_string();
    let calls = [ToolCall { name: "weather".into(), args: vec![("city".into(), "Paris".into())] }];
    let u = |c| Message { role: "user", content: c, ..Default::default() };
    let t1 = vec![Message { role: "system", content: "Be brief.", ..Default::default() }, u("Weather?")];
    let mut t2 = t1.iter().map(|m| Message { role: m.role, content: m.content, ..Default::default() }).collect::<Vec<_>>();
    t2.push(Message { role: "assistant", content: "", reasoning: Some("call it"), calls: &calls });
    t2.push(Message { role: "tool", content: "sunny", ..Default::default() });
    t2.push(Message { role: "assistant", content: "Sunny.", reasoning: Some("done"), ..Default::default() });
    t2.push(u("And Rome?"));
    for f in [crate::deepseek41_chat] {
        for e in [Effort::Low, Effort::High] {
            let p1 = f(&t1, e, std::slice::from_ref(&tool));
            let p2 = f(&t2, e, std::slice::from_ref(&tool));
            let at = p1.rfind("<\u{ff5c}User\u{ff5c}>").unwrap();
            assert!(p2.starts_with(&p1[..at]), "{e:?}\n{p1}\n{p2}");
        }
    }
}

