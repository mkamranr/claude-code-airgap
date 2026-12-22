package server

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"testing"

	"claude-vllm/internal/config"
	"claude-vllm/internal/fakevllm"
	"claude-vllm/internal/probe"
)

func TestApplyReasoning(t *testing.T) {
	cases := map[string]struct {
		setting string
		in      map[string]any
		want    map[string]any
	}{
		"auto leaves body alone": {
			setting: "auto",
			in:      map[string]any{"model": "m"},
			want:    map[string]any{"model": "m"},
		},
		"off sets both keys": {
			setting: "off",
			in:      map[string]any{"model": "m"},
			want: map[string]any{"model": "m", "chat_template_kwargs": map[string]any{
				"enable_thinking": false, "thinking": false,
			}},
		},
		"on sets both keys": {
			setting: "on",
			in:      map[string]any{},
			want: map[string]any{"chat_template_kwargs": map[string]any{
				"enable_thinking": true, "thinking": true,
			}},
		},
		"existing kwargs are kept": {
			setting: "off",
			in:      map[string]any{"chat_template_kwargs": map[string]any{"custom": "x", "thinking": true}},
			want: map[string]any{"chat_template_kwargs": map[string]any{
				"custom": "x", "enable_thinking": false, "thinking": false,
			}},
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			applyReasoning(tc.in, tc.setting)
			if !reflect.DeepEqual(tc.in, tc.want) {
				t.Errorf("got %v, want %v", tc.in, tc.want)
			}
		})
	}
}

func newReasoningServer(t *testing.T, fake *fakevllm.Server, mode, reasoning string) http.Handler {
	t.Helper()
	cfg := config.Default()
	cfg.VLLMURL = fake.URL()
	cfg.Model = "m"
	cfg.Mode = mode
	cfg.Reasoning = reasoning
	caps, err := probe.Detect(context.Background(), http.DefaultClient, fake.URL(), "")
	if err != nil {
		t.Fatalf("probe: %v", err)
	}
	lg, err := NewLogger("off", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return New(cfg, caps, lg).Handler()
}

// lastKwargs returns chat_template_kwargs from the last upstream request to
// path, or nil when that request carried none.
func lastKwargs(t *testing.T, fake *fakevllm.Server, path string) map[string]any {
	t.Helper()
	var body string
	for _, r := range fake.Requests() {
		if r.Path == path {
			body = r.Body
		}
	}
	if body == "" {
		t.Fatalf("no upstream request to %s", path)
	}
	var decoded map[string]any
	if err := json.Unmarshal([]byte(body), &decoded); err != nil {
		t.Fatalf("upstream body is not JSON: %v\n%s", err, body)
	}
	kw, _ := decoded["chat_template_kwargs"].(map[string]any)
	return kw
}

func TestReasoningReachesUpstreamOnEveryPath(t *testing.T) {
	const chatBody = `{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":1,"completion_tokens":1}}`
	const msgBody = `{"id":"msg_1","type":"message","role":"assistant","model":"m",
		"content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn",
		"usage":{"input_tokens":1,"output_tokens":1}}`
	paths := []struct {
		name, mode, upstream string
		stream               bool
		fake                 fakevllm.Config
	}{
		{"openai blocking", "openai", "/v1/chat/completions", false,
			fakevllm.Config{Models: []string{"m"}, ChatCompletion: chatBody}},
		{"openai streaming", "openai", "/v1/chat/completions", true,
			fakevllm.Config{Models: []string{"m"}, StreamChunks: []string{
				`{"choices":[{"delta":{"content":"hi"}}]}`,
				`{"choices":[{"delta":{},"finish_reason":"stop"}]}`,
			}}},
		{"messages blocking", "messages", "/v1/messages", false,
			fakevllm.Config{MessagesAPI: true, Models: []string{"m"}, MessagesBody: msgBody}},
		{"messages streaming", "messages", "/v1/messages", true,
			fakevllm.Config{MessagesAPI: true, Models: []string{"m"}, MessagesBody: msgBody,
				MessagesStreamChunks: []string{`{"type":"message_stop"}`}}},
	}
	for _, p := range paths {
		for _, setting := range []string{"auto", "off", "on"} {
			t.Run(p.name+"/"+setting, func(t *testing.T) {
				fake := fakevllm.New(p.fake)
				defer fake.Close()
				h := newReasoningServer(t, fake, p.mode, setting)

				body := `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`
				if p.stream {
					body = `{"model":"m","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"hi"}]}`
				}
				if rr := post(t, h, "/v1/messages", body); rr.Code != http.StatusOK {
					t.Fatalf("status %d: %s", rr.Code, rr.Body.String())
				}

				kw := lastKwargs(t, fake, p.upstream)
				if setting == "auto" {
					if kw != nil {
						t.Errorf("auto sent chat_template_kwargs %v; it must send nothing", kw)
					}
					return
				}
				want := setting == "on"
				if kw["enable_thinking"] != want || kw["thinking"] != want {
					t.Errorf("chat_template_kwargs = %v, want enable_thinking and thinking = %v", kw, want)
				}
			})
		}
	}
}
