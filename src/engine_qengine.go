package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// ── QEngine ──────────────────────────────────

const engineQEngine = "qengine"

// qengineEngine runs QEngine (github.com/bpx03/QEngine), normally as a
// container started through the model's raw `args`.
//
// QEngine cannot report prompt progress. While it reads a prompt, or while
// the request waits for a slot, a streamed reply carries only the SSE
// comment ": keep-alive" (every QE_SSE_KEEPALIVE seconds, default 10). That
// does not satisfy a client waiting for its first data event, so the first
// comment is turned into an ordinary opening chunk, for the reasons given
// in promptprogress.go.
type qengineEngine struct{ genericEngine }

func (qengineEngine) Name() string { return engineQEngine }

func (qengineEngine) ValidateModel(m *ModelConfig) error {
	if len(m.Args) == 0 || m.Binary == "" {
		return fmt.Errorf("model %s needs binary and args (required for engine %q)", m.ID, engineQEngine)
	}
	return nil
}

func (qengineEngine) PrepareRequest(s *ServerConfig, m *ModelConfig, path string, body []byte) ([]byte, StreamRewriter) {
	if !promptProgressPaths[path] || !s.streamPromptProgress() {
		return body, nil
	}
	return body, &keepaliveRewriter{model: m.ID}
}

// keepaliveRewriter replaces the first SSE comment of a chat completion
// stream with an opening chunk, unless a data event came before it. One per
// response.
type keepaliveRewriter struct {
	model string
	done  bool
}

func (k *keepaliveRewriter) rewrite(line string) string {
	if k.done {
		return line
	}
	if strings.HasPrefix(line, "data:") {
		k.done = true
		return line
	}
	if !strings.HasPrefix(line, ":") {
		return line
	}
	k.done = true
	now := time.Now()
	chunk, err := json.Marshal(map[string]any{
		"id":      fmt.Sprintf("chatcmpl-wait-%d", now.UnixNano()),
		"object":  "chat.completion.chunk",
		"created": now.Unix(),
		"model":   k.model,
		"choices": []any{map[string]any{
			"index":         0,
			"delta":         map[string]any{"role": "assistant", "content": nil},
			"finish_reason": nil,
		}},
	})
	if err != nil {
		return line
	}
	return "data: " + string(chunk) + "\n"
}
