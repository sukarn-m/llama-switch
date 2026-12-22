package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestEngineSelection(t *testing.T) {
	raw := []string{"--port", "{port}"}
	tests := []struct {
		name      string
		model     ModelConfig
		engine    string
		apiKeyEnv string
	}{
		{"plain model", ModelConfig{Path: "/m.gguf"}, "llama-server", "LLAMA_API_KEY"},
		{"raw args", ModelConfig{Args: raw}, "generic", ""},
		{"binary and raw args", ModelConfig{Binary: "vllm", Args: raw}, "generic", ""},
		// Defaulted engine with an own binary: llama-server flags, no key.
		{"binary only", ModelConfig{Binary: "/opt/x", Path: "/m.gguf"}, "llama-server", ""},
		{"binary, explicit", ModelConfig{Engine: "llama-server", Binary: "/opt/x", Path: "/m.gguf"}, "llama-server", "LLAMA_API_KEY"},
		{"raw args, explicit", ModelConfig{Engine: "llama-server", Args: raw}, "llama-server", "LLAMA_API_KEY"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := tt.model.engine()
			if e.Name() != tt.engine {
				t.Errorf("engine = %s, want %s", e.Name(), tt.engine)
			}
			if got := e.APIKeyEnv(&tt.model); got != tt.apiKeyEnv {
				t.Errorf("APIKeyEnv = %q, want %q", got, tt.apiKeyEnv)
			}
		})
	}
}

func TestEngineRegistryNames(t *testing.T) {
	for name, e := range engines {
		if e.Name() != name {
			t.Errorf("engine registered as %q calls itself %q", name, e.Name())
		}
	}
}

func TestEngineValidation(t *testing.T) {
	tests := []struct {
		name    string
		model   ModelConfig
		wantErr string // "" = valid
	}{
		{"unknown engine", ModelConfig{Engine: "nope", Path: "/m"}, "unknown engine"},
		{"generic without args", ModelConfig{Engine: "generic", Binary: "x"}, "no args"},
		{"generic with args", ModelConfig{Engine: "generic", Binary: "x", Args: []string{"a"}}, ""},
		{"llama-server without path", ModelConfig{Engine: "llama-server", Binary: "x"}, "empty path"},
		{"defaulted, own binary, no path", ModelConfig{Binary: "x"}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.model.ID = "m"
			cfg := &Config{
				Server: ServerConfig{BackendPortStart: 8201, BackendPortEnd: 8299, MaxModels: 1},
				Models: []ModelConfig{tt.model},
			}
			err := cfg.Validate()
			if tt.wantErr == "" {
				if err != nil {
					t.Errorf("unexpected error: %v", err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error = %v, want one containing %q", err, tt.wantErr)
			}
		})
	}
}

// The file-size floor on VRAM measurements applies unless the model's
// binary is one llama-switch knows nothing about.
func TestEngineMinVRAM(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(500 << 20); err != nil { // sparse
		t.Fatal(err)
	}
	f.Close()
	raw := []string{"x"}
	tests := []struct {
		name   string
		model  ModelConfig
		reject bool
	}{
		{"llama-server", ModelConfig{Path: path}, true},
		{"raw args, default binary", ModelConfig{Path: path, Args: raw}, true},
		{"own binary", ModelConfig{Path: path, Binary: "x"}, false},
		{"own binary, raw args", ModelConfig{Path: path, Binary: "x", Args: raw}, false},
		{"own binary, explicit engine", ModelConfig{Path: path, Binary: "x", Engine: "llama-server"}, true},
	}
	for _, tt := range tests {
		if err := validateVRAMMeasurement(&tt.model, 300); (err != nil) != tt.reject {
			t.Errorf("%s: error = %v, want rejected=%v", tt.name, err, tt.reject)
		}
	}
}

// ── A third engine, end to end ───────────────

// fakeEngine stands in for a future engine. It differs from llama-server in
// every way the interface allows, and is served by this test binary itself.
type fakeEngine struct{ genericEngine }

func (fakeEngine) Name() string                        { return "fake" }
func (fakeEngine) ValidateModel(*ModelConfig) error    { return nil }
func (fakeEngine) DefaultBinary(*BackendConfig) string { return os.Args[0] }
func (fakeEngine) DefaultHealthPath() string           { return "/ready" }
func (fakeEngine) APIKeyEnv(*ModelConfig) string       { return "FAKE_KEY" }

func (fakeEngine) BuildArgs(m *ModelConfig, _ []string, port int) []string {
	return []string{"-test.run=^TestFakeEngineServer$", "--", strconv.Itoa(port), m.Path}
}

func (fakeEngine) PrepareRequest(_ *ServerConfig, m *ModelConfig, _ string, _ []byte) ([]byte, StreamRewriter) {
	return []byte(`{"served":"` + m.Path + `"}`), upperRewriter{}
}

type upperRewriter struct{}

func (upperRewriter) rewrite(line string) string { return strings.ToUpper(line) }

// TestFakeEngineServer is not a test: it is the backend process fakeEngine
// starts. It does nothing in a normal run.
func TestFakeEngineServer(t *testing.T) {
	if os.Getenv("FAKE_ENGINE_SERVER") != "1" {
		t.Skip("helper process for TestThirdEngineEndToEnd")
	}
	args := os.Args[len(os.Args)-2:]
	key := os.Getenv("FAKE_KEY")
	_ = http.ListenAndServe("127.0.0.1:"+args[0], http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if key == "" || r.Header.Get("Authorization") != "Bearer "+key {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/ready":
		case "/v1/chat/completions":
			body, _ := io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: "+string(body)+" "+args[1]+"\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
}

// A newly registered engine must work through load, health check, backend
// authentication and forwarding without changes anywhere else.
func TestThirdEngineEndToEnd(t *testing.T) {
	engines["fake"] = fakeEngine{}
	defer delete(engines, "fake")

	cfg := &Config{
		Server: ServerConfig{
			Port: 18080, BackendPortStart: 18301, BackendPortEnd: 18399,
			MaxModels: 1, HealthTimeoutSeconds: 20, QueueMaxDepth: 1, QueueTimeoutSeconds: 5,
		},
		Backend: BackendConfig{
			Binary:     "/nonexistent/llama-server",
			CommonArgs: []string{"--flash-attn", "on"},
			NvidiaSMI:  "/nonexistent/nvidia-smi",
		},
		Models: []ModelConfig{{
			ID: "m", Engine: "fake", Path: "weights",
			Env: map[string]string{"FAKE_ENGINE_SERVER": "1"},
		}},
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	bm := NewBackendManager(cfg, filepath.Join(t.TempDir(), "config.yaml"), NewLogger())
	bm.skipAutoProfile.Store(true)
	defer bm.Stop()
	ps := NewProxyServer(cfg, bm)

	body, _ := json.Marshal(map[string]any{"model": "m", "stream": true})
	w := httptest.NewRecorder()
	ps.handle(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(string(body))))

	if want := `DATA: {"SERVED":"WEIGHTS"} WEIGHTS` + "\n\n"; w.Code != http.StatusOK || w.Body.String() != want {
		t.Errorf("got %d %q, want 200 %q", w.Code, w.Body.String(), want)
	}
}
