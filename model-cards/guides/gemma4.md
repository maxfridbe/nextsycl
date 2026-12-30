# Gemma 4 31B text chat

Use `gemma-4-31b-it`, `gemma-4-novelist-eclipse-31b` or `gemma-4-31b-it-ara-heretic` as the model ID. Send plain text messages to `POST /v1/chat/completions`. The server adds the turn markers. Include the conversation history on follow-up requests so the server can reuse its cached prefix.

```json
{
  "model": "gemma-4-31b-it",
  "messages": [{"role": "user", "content": "Return the digits 3973 alone."}],
  "temperature": 0,
  "max_tokens": 32,
  "stream": false
}
```

For function calling, provide the function definitions in `tools`. If the assistant requests a call, validate its arguments, run the authorized function in your application, then send the assistant message and a `tool` message with the matching `tool_call_id` and result.

This NextSYCL engine gives direct answers and accepts text only. Keep the prompt, tool definitions, history and answer within 8,192 tokens in total. The [original Google model card](https://huggingface.co/google/gemma-4-31B-it) describes the wider upstream model. The two fine-tunes use the same request format.
