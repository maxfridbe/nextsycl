//! DeepSeek-V4-Flash's (and its 0731 checkpoint's) tools: the reference's cases and the prompt without them unchanged.

use super::dsml_tests::run_case;
use crate::{Effort, Message, ToolCall};

const V4: [(&str, &str); 4] = [
    (include_str!("../testdata/deepseek-dsml/v4/test_input_1.json"), include_str!("../testdata/deepseek-dsml/v4/test_output_1.txt")),
    (include_str!("../testdata/deepseek-dsml/v4/test_input_2.json"), include_str!("../testdata/deepseek-dsml/v4/test_output_2.txt")),
    (include_str!("../testdata/deepseek-dsml/v4/test_input_3.json"), include_str!("../testdata/deepseek-dsml/v4/test_output_3.txt")),
    (include_str!("../testdata/deepseek-dsml/v4/test_input_4.json"), include_str!("../testdata/deepseek-dsml/v4/test_output_4.txt")),
];
/// the thinking mode each V4 case is run in (its test driver's)
const V4_THINKING: [bool; 4] = [true, true, true, false];

#[test]
fn v4_and_its_0731_checkpoint_encode_deepseeks_four_cases_byte_for_byte() {
    for (i, (input, want)) in V4.iter().enumerate() {
        assert_eq!(run_case(input, false, false, V4_THINKING[i]), *want, "case {}", i + 1);
    }
}

#[test]
fn deepseek4_writes_tools_in_its_own_tags_and_stays_plain_without_them() {
    let m = [Message { role: "system", content: "S", ..Default::default() }, Message { role: "user", content: "hi", ..Default::default() }];
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}".to_string();
    // V4: its tags have no leading space, no System token
    let v4 = crate::deepseek4_chat(&m, Effort::Low, std::slice::from_ref(&tool));
    assert!(v4.starts_with("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>S\n\n## Tools") && v4.contains("<\u{ff5c}DSML\u{ff5c}tool_calls>"), "{v4}");
    assert_eq!(crate::deepseek4_chat(&m, Effort::Low, &[]), "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>S<\u{ff5c}User\u{ff5c}>hi<\u{ff5c}Assistant\u{ff5c}></think>");
}

/// Rule 1 (prompt caching) with tools, thinking kept for earlier turns (a tool-using conversation keeps it): the turns' prompts
/// are prefixes of each other up to the last user turn
#[test]
fn tool_conversations_keep_a_stable_prefix_across_turns_v4() {
    let tool = "{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}".to_string();
    let calls = [ToolCall { name: "weather".into(), args: vec![("city".into(), "Paris".into())] }];
    let u = |c| Message { role: "user", content: c, ..Default::default() };
    let t1 = vec![Message { role: "system", content: "Be brief.", ..Default::default() }, u("Weather?")];
    let mut t2 = t1.iter().map(|m| Message { role: m.role, content: m.content, ..Default::default() }).collect::<Vec<_>>();
    t2.push(Message { role: "assistant", content: "", reasoning: Some("call it"), calls: &calls });
    t2.push(Message { role: "tool", content: "sunny", ..Default::default() });
    t2.push(Message { role: "assistant", content: "Sunny.", reasoning: Some("done"), ..Default::default() });
    t2.push(u("And Rome?"));
    for f in [crate::deepseek4_chat, crate::deepseek4_0731_chat] {
        for e in [Effort::Low, Effort::High] {
            let p1 = f(&t1, e, std::slice::from_ref(&tool));
            let p2 = f(&t2, e, std::slice::from_ref(&tool));
            let at = p1.rfind("<\u{ff5c}User\u{ff5c}>").unwrap();
            assert!(p2.starts_with(&p1[..at]), "{e:?}\n{p1}\n{p2}");
        }
    }
}

