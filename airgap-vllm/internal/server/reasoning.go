package server

// applyReasoning sets the chat-template switches that turn a reasoning model's
// thinking on or off. Reasoning models (Qwen3, GLM, DeepSeek-V3.1, Granite…)
// think by default because their chat template says so; Claude Code's own
// thinking setting never reaches vLLM, so this is the only per-request lever.
//
// "auto" leaves the body untouched. "on"/"off" set both template variables in
// common use: enable_thinking (Qwen3, GLM) and thinking (DeepSeek-V3.1,
// Granite). A Jinja template ignores variables it does not reference, so
// sending both is harmless. Existing chat_template_kwargs entries are kept.
//
// gpt-oss is not covered: it takes reasoning_effort, not template kwargs.
func applyReasoning(body map[string]any, setting string) {
	var on bool
	switch setting {
	case "on":
		on = true
	case "off":
		on = false
	default:
		return
	}
	kw := map[string]any{}
	if existing, ok := body["chat_template_kwargs"].(map[string]any); ok {
		for k, v := range existing {
			kw[k] = v
		}
	}
	kw["enable_thinking"] = on
	kw["thinking"] = on
	body["chat_template_kwargs"] = kw
}
