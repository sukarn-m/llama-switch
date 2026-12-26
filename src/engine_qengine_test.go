package main

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestQEngineValidation(t *testing.T) {
	e := engines[engineQEngine]
	for _, m := range []ModelConfig{{ID: "x"}, {ID: "x", Binary: "podman"}, {ID: "x", Args: []string{"run"}}} {
		if e.ValidateModel(&m) == nil {
			t.Errorf("%+v accepted without binary and args", m)
		}
	}
	if err := e.ValidateModel(&ModelConfig{ID: "x", Binary: "podman", Args: []string{"run"}}); err != nil {
		t.Error(err)
	}
}

func TestQEngineKeepalive(t *testing.T) {
	m := &ModelConfig{ID: "muse", Engine: engineQEngine}
	run := func(in string) string {
		body, rw := m.engine().PrepareRequest(&ServerConfig{}, m, "/v1/chat/completions", []byte(`{"stream":true}`))
		if string(body) != `{"stream":true}` {
			t.Errorf("body changed: %s", body)
		}
		w := httptest.NewRecorder()
		streamSSE(w, strings.NewReader(in), w, rw)
		return w.Body.String()
	}

	const wait = ": keep-alive\n\n"
	const rest = contentLine + "\n" + wait + "data: [DONE]\n\n"
	out := run(wait + wait + rest)
	first, tail, _ := strings.Cut(out, "\n\n")
	if tail != wait+rest {
		t.Errorf("only the first keep-alive may change, got:\n%s", out)
	}
	var c struct {
		Object, Model string
		Choices       []struct {
			Delta        map[string]any
			FinishReason *string `json:"finish_reason"`
		}
	}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(first, "data: ")), &c); err != nil {
		t.Fatalf("opening chunk %q: %v", first, err)
	}
	if c.Object != "chat.completion.chunk" || c.Model != "muse" || len(c.Choices) != 1 ||
		c.Choices[0].Delta["role"] != "assistant" || c.Choices[0].Delta["content"] != nil || c.Choices[0].FinishReason != nil {
		t.Errorf("opening chunk = %s", first)
	}

	if out := run(rest); out != rest {
		t.Errorf("a stream that starts with data was changed:\n%s", out)
	}
}

func TestQEngineKeepaliveOff(t *testing.T) {
	m, off := &ModelConfig{ID: "muse", Engine: engineQEngine}, false
	if _, rw := m.engine().PrepareRequest(&ServerConfig{StreamPromptProgress: &off}, m, "/v1/chat/completions", nil); rw != nil {
		t.Error("rewriter despite stream_prompt_progress: false")
	}
	if _, rw := m.engine().PrepareRequest(&ServerConfig{}, m, "/v1/messages", nil); rw != nil {
		t.Error("rewriter on a path that is not OpenAI chat")
	}
}
