//! The chat server's routes (rpcgen `#[route]`) and OpenAI's chat types, which the front door's /v1/chat/completions
//! and the image server's vectorizer chat share.

use rpcgen::Rpc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A chat: OpenAI's chat completions body (and /internal_api/chat's: effort, thinking)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatBody {
    /// [{role, content}]: content a string or OpenAI's parts (text, image_url); an assistant's reasoning_content (/internal_api/chat: thinking) and tool_calls
    pub messages: Vec<Map<String, Value>>,
    /// the model's id (any: the one served)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// as server-sent events (default false; /internal_api/chat: true, as lines)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// OpenAI tool definitions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    /// none: no tools
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    /// none, low, medium, high or max (/internal_api/chat: effort)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// llama.cpp's: enable_thinking (false answers without thinking), reasoning_effort
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// 0: no thinking - closed before it starts, as enable_thinking false; another number leaves the thinking as the effort says
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub think_budget: Option<i64>,
    /// what else the caller sent (seed, logprobs, top_logprobs, logprob_chain ...): read as it came
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}
