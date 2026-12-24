package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// ── Request-path benchmarks ──────────────────
//
// go test ./src -run '^$' -bench . -benchmem

// chatBody builds a streamed chat request. OpenAI clients put "model"
// before or after "messages"; modelLast covers the slower order.
func chatBody(textBytes, imageBytes int, modelLast bool) []byte {
	content := []any{map[string]any{"type": "text", "text": strings.Repeat("The quick \"brown\" fox\njumps. ", textBytes/29+1)}}
	if imageBytes > 0 {
		img := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{0x89, 0x50, 0x4e}, imageBytes/3))
		content = append(content, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + img}})
	}
	msgs, _ := json.Marshal([]any{map[string]any{"role": "user", "content": content}})
	if modelLast {
		return []byte(`{"messages":` + string(msgs) + `,"stream":true,"model":"bench"}`)
	}
	return []byte(`{"model":"bench","stream":true,"messages":` + string(msgs) + `}`)
}

var benchBodies = []struct {
	name string
	body []byte
}{
	{"2KB", chatBody(2<<10, 0, false)},
	{"400KB", chatBody(400<<10, 0, true)},
	{"8MBimage", chatBody(2<<10, 6<<20, true)},
}

// BenchmarkRequestParse is the JSON work handleProxy and forward do on a
// streamed chat request before anything is sent to the backend.
func BenchmarkRequestParse(b *testing.B) {
	for _, c := range benchBodies {
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(c.body)))
			b.ReportAllocs()
			for b.Loop() {
				if m, err := extractModel(c.body); err != nil || m != "bench" {
					b.Fatal(m, err)
				}
				if _, ok := injectReturnProgress(c.body); !ok {
					b.Fatal("not injected")
				}
			}
		})
	}
}

// benchProxy returns a proxy in front of a backend that streams n events.
func benchProxy(b *testing.B, n int) *httptest.Server {
	ev := []byte(`data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":" tok"}}],"created":1,"id":"chatcmpl-x","model":"bench","object":"chat.completion.chunk"}` + "\n\n")
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		for range n {
			w.Write(ev)
			w.(http.Flusher).Flush()
		}
	}))
	b.Cleanup(be.Close)
	var port int
	fmt.Sscanf(be.URL, "http://127.0.0.1:%d", &port)
	cfg := &Config{Models: []ModelConfig{{ID: "bench", Path: "/x.gguf"}}}
	bm := NewBackendManager(cfg, b.TempDir()+"/config.yaml", &CondLogger{out: io.Discard})
	bm.backends["bench"] = &Backend{ID: "bench", Port: port}
	ps := httptest.NewServer(http.HandlerFunc(NewProxyServer(cfg, bm).handle))
	b.Cleanup(ps.Close)
	return ps
}

// BenchmarkProxyStream is a whole streamed request through the proxy.
func BenchmarkProxyStream(b *testing.B) {
	for _, c := range benchBodies {
		for _, n := range []int{1, 500} {
			b.Run(fmt.Sprintf("%s/%devents", c.name, n), func(b *testing.B) {
				ps := benchProxy(b, n)
				b.ReportAllocs()
				for b.Loop() {
					resp, err := http.Post(ps.URL+"/v1/chat/completions", "application/json", bytes.NewReader(c.body))
					if err != nil || resp.StatusCode != 200 {
						b.Fatal(err, resp)
					}
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
				}
			})
		}
	}
}
