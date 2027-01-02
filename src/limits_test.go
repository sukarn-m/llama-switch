package main

import (
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// speechTestConfig has two chat models and a speech model on one GPU.
func speechTestConfig(smi string) *Config {
	cfg := settleTestConfig(smi, 3)
	cfg.Models[2] = ModelConfig{ID: "tts", Name: "TTS", Path: "/dev/null",
		Devices: []string{"CUDA0"}, OutputModality: []string{"audio"}}
	return cfg
}

func idleBackend(id string, idle time.Duration) *Backend {
	b := &Backend{ID: id, startedAt: time.Now().Add(-time.Hour)}
	b.setLastRequest(time.Now().Add(-idle))
	return b
}

func TestModelType(t *testing.T) {
	for want, m := range map[string]ModelConfig{
		"chat":      {Mmproj: "x"},
		"tts":       {InputModality: []string{"text"}, OutputModality: []string{"audio"}},
		"stt":       {InputModality: []string{"audio"}},
		"embedding": {Type: "embedding"},
	} {
		if got := m.ModelType(); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
	// A chat model that also hears is a chat model.
	m := ModelConfig{InputModality: []string{"text", "audio"}}
	if got := m.ModelType(); got != "chat" {
		t.Errorf("text+audio input: got %q", got)
	}
}

// A second chat model replaces the first, not the speech model, even though
// the speech model is the one used longest ago.
func TestTypeLimitEvictsSameType(t *testing.T) {
	smi, _ := settleTestSMI(t, 1000)
	cfg := speechTestConfig(smi)
	cfg.Server.MaxModelsPerType = map[string]int{"chat": 1}
	bm := NewBackendManager(cfg, "", NewLogger())
	bm.mu.Lock()
	defer bm.mu.Unlock()
	bm.backends["a"] = idleBackend("a", time.Minute)
	bm.backends["tts"] = idleBackend("tts", time.Hour)
	if err := bm.ensureCapacityLocked(cfg.FindModel("b")); err != nil {
		t.Fatal(err)
	}
	if bm.backends["a"] != nil || bm.backends["tts"] == nil {
		t.Fatalf("want only the chat model evicted, left: %v", bm.backends)
	}
}

// While the chat model is busy a second one waits, but a speech model loads.
func TestTypeLimitWaitsForBusyModel(t *testing.T) {
	smi, _ := settleTestSMI(t, 1000)
	cfg := speechTestConfig(smi)
	cfg.Server.MaxModelsPerType = map[string]int{"chat": 1}
	bm := NewBackendManager(cfg, "", NewLogger())
	bm.mu.Lock()
	defer bm.mu.Unlock()
	a := idleBackend("a", 0)
	a.InFlightAdd()
	bm.backends["a"] = a
	if err := bm.ensureCapacityLocked(cfg.FindModel("b")); err == nil {
		t.Fatal("a second chat model was admitted beside a busy one")
	}
	if bm.reserved["b"] {
		t.Fatal("the waiting model kept its reservation")
	}
	if err := bm.ensureCapacityLocked(cfg.FindModel("tts")); err != nil {
		t.Fatalf("speech model refused: %v", err)
	}
}

const limitsYAML = `# my machine
server:
  host: "127.0.0.1"   # loopback
  max_models: 2       # one LLM + speech

  # seconds
  idle_timeout_minutes: 60

models:
  # 3.523 vs 3.531 PPL
  - id: m
    path: "/m.gguf"
`

func TestEditLimitsKeepsTheRestOfTheFile(t *testing.T) {
	edit := func(in string, l Limits) string {
		t.Helper()
		out, err := editLimits([]byte(in), l)
		if err != nil {
			t.Fatal(err)
		}
		return string(out)
	}
	three := Limits{3, map[string]int{"tts": 1, "chat": 1}}
	got := edit(limitsYAML, three)
	want := strings.Replace(limitsYAML, "max_models: 2 ", "max_models: 3 ", 1)
	want = strings.Replace(want, "speech\n", "speech\n  max_models_per_type: {chat: 1, tts: 1}\n", 1)
	if got != want {
		t.Fatalf("got:\n%s\nwant:\n%s", got, want)
	}
	if again := edit(got, three); again != got {
		t.Fatal("setting the same limits changed the file")
	}
	// Removing the type limits restores the original.
	if back := edit(got, Limits{2, nil}); back != limitsYAML {
		t.Fatalf("got:\n%s", back)
	}

	block := "server:\n  max_models_per_type: # why\n    chat: 1\n    # inner\n    tts: 2\n  # about the port\n  port: 9000\n"
	want = "server:\n  max_models: 4\n  max_models_per_type: # why\n    stt: 1\n    # inner\n  # about the port\n  port: 9000\n"
	if got := edit(block, Limits{4, map[string]int{"stt": 1}}); got != want {
		t.Fatalf("got:\n%s\nwant:\n%s", got, want)
	}

	block = "server:\r\n  max_models: 2\r\n  max_models_per_type:\r\n    chat: 1 # one\r\n    tts: 2\r\nmodels: []\r\n"
	want = strings.Replace(strings.Replace(block, "chat: 1", "chat: 3", 1), "    tts: 2\r\n", "    stt: 1\r\n", 1)
	if got := edit(block, Limits{2, map[string]int{"chat": 3, "stt": 1}}); got != want {
		t.Fatalf("got:\n%q\nwant:\n%q", got, want)
	}
	if got := edit("server:\n  max_models:\n  max_models_per_type:\n    # chat: 1\n  port: 1\n", three); !strings.Contains(got, "max_models: 3\n  max_models_per_type: {chat: 1, tts: 1}\n    # chat: 1\n  port: 1") {
		t.Fatalf("keys without a value:\n%s", got)
	}

	if got := edit("# top\nmodels: []\n", Limits{2, nil}); !strings.Contains(got, "server:\n  max_models: 2\n") {
		t.Fatalf("no server section added:\n%s", got)
	}
	for _, in := range []string{"server: {max_models: 1}\n", "server:\n  max_models: 1\n---\nother: 1\n"} {
		if _, err := editLimits([]byte(in), Limits{2, nil}); err == nil {
			t.Errorf("must be refused, not rewritten: %q", in)
		}
	}
}

// twoGPUs is a fake nvidia-smi with two 24000 MB GPUs.
func twoGPUs(t *testing.T, used0, used1 int) string {
	t.Helper()
	smi := filepath.Join(t.TempDir(), "smi")
	script := fmt.Sprintf("#!/bin/sh\necho \"24000, %d, %d\"\necho \"24000, %d, %d\"\n", used0, 24000-used0, used1, 24000-used1)
	if err := os.WriteFile(smi, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return smi
}

// Which loaded models go for model c on a machine with two GPUs. The fake
// nvidia-smi never shows memory coming back, so a VRAM shortage takes every
// model that could be in the way.
func TestEvictionOnTwoGPUs(t *testing.T) {
	entry := func(mb ...int) CacheEntry { return CacheEntry{Vram: mb[0] + mb[1], GPUVRAM: mb} }
	for name, tc := range map[string]struct {
		used    [2]int
		a, b, c CacheEntry
		limit   int
		left    string
	}{
		"fits beside them":                     {[2]int{500, 22000}, entry(0, 9000), entry(0, 9000), entry(3000, 0), 0, "ab"},
		"old entry with another GPU's usage":   {[2]int{500, 22000}, entry(0, 9000), entry(0, 9000), CacheEntry{Vram: 3000, GPUVRAM: []int{3000, 3000}}, 0, "ab"},
		"a desktop's noise on the other GPU":   {[2]int{500, 23990}, entry(0, 9000), entry(0, 9000), CacheEntry{Vram: 3018, GPUVRAM: []int{3000, 18}}, 0, "ab"},
		"only the GPU that is short":           {[2]int{20000, 3000}, entry(0, 3000), entry(20000, 0), entry(10000, 0), 0, "a"},
		"divided anew at each start":           {[2]int{14000, 0}, entry(7000, 0), entry(7000, 0), entry(12000, 12000), 0, "ab"},
		"type limit takes the one in the way":  {[2]int{9000, 20000}, entry(9000, 0), entry(0, 20000), entry(0, 10000), 2, "a"},
		"type limit takes the least used else": {[2]int{9000, 3000}, entry(9000, 0), entry(0, 3000), entry(0, 10000), 2, "b"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := settleTestConfig(twoGPUs(t, tc.used[0], tc.used[1]), 3)
			if tc.limit > 0 {
				cfg.Server.MaxModelsPerType = map[string]int{"chat": tc.limit}
			}
			bm := NewBackendManager(cfg, "", NewLogger())
			for i, e := range []CacheEntry{tc.a, tc.b, tc.c} {
				mc := &cfg.Models[i]
				mc.Devices = nil
				e.Config = mc.Snapshot(nil)
				bm.vramCache[mc.ID] = e
			}
			bm.mu.Lock()
			defer bm.mu.Unlock()
			bm.backends["a"] = idleBackend("a", time.Hour)
			bm.backends["b"] = idleBackend("b", time.Minute)
			if err := bm.ensureCapacityLocked(cfg.FindModel("c")); err != nil {
				t.Fatal(err)
			}
			if left := strings.Join(slices.Sorted(maps.Keys(bm.backends)), ""); left != tc.left {
				t.Errorf("left loaded: %q, want %q", left, tc.left)
			}
		})
	}
}

// A model that evicted one and then has to wait for another gives up its
// place, and whoever was refused because of it is told.
func TestDroppedReservationWakesOthers(t *testing.T) {
	smi, _ := settleTestSMI(t, 1000)
	cfg := speechTestConfig(smi)
	cfg.Models = append(cfg.Models, ModelConfig{ID: "d", Name: "d", Path: "/dev/null"})
	cfg.Server.MaxModelsPerType = map[string]int{"chat": 1}
	bm := NewBackendManager(cfg, "", NewLogger())
	bm.mu.Lock()
	defer bm.mu.Unlock()
	busy := idleBackend("b", 0)
	busy.InFlightAdd()
	bm.backends["a"], bm.backends["b"] = idleBackend("a", time.Minute), busy
	// The eviction of a signals too; this one is taken after it.
	var after chan struct{}
	go func() {
		for bm.mu.Lock(); bm.backends["a"] != nil; bm.mu.Lock() {
			bm.mu.Unlock()
			time.Sleep(time.Millisecond)
		}
		for bm.stopping > 0 {
			bm.mu.Unlock()
			time.Sleep(time.Millisecond)
			bm.mu.Lock()
		}
		after = bm.capCh
		bm.mu.Unlock()
	}()
	if err := bm.ensureCapacityLocked(cfg.FindModel("d")); err == nil {
		t.Fatal("d was admitted beside the busy b")
	}
	if after == nil {
		t.Skip("the lock was never seen free")
	}
	select {
	case <-after:
	default:
		t.Fatal("nobody was told that the place is free again")
	}
}

func TestAdminLimits(t *testing.T) {
	smi, _ := settleTestSMI(t, 1000)
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(limitsYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	bm := NewBackendManager(speechTestConfig(smi), path, NewLogger())
	ps := NewProxyServer(bm.cfg, bm)
	put := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		ps.handle(w, httptest.NewRequest("PUT", "/admin/limits", strings.NewReader(body)))
		return w
	}

	hash := bm.State().ConfigHash
	w := put(`{"max_models":2,"max_models_per_type":{"chat":1}}`)
	var st GatewayState
	if err := json.Unmarshal(w.Body.Bytes(), &st); err != nil || w.Code != http.StatusOK {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	if st.Limits.MaxModels != 2 || !maps.Equal(st.Limits.PerType, map[string]int{"chat": 1}) {
		t.Fatalf("limits not applied: %+v", st.Limits)
	}
	if st.ConfigHash == hash {
		t.Fatal("config_hash did not change with the limits")
	}
	saved, err := LoadConfig(path)
	if err != nil || !maps.Equal(saved.Server.MaxModelsPerType, map[string]int{"chat": 1}) {
		t.Fatalf("limits not saved: %v %+v", err, saved)
	}
	if info, _ := os.Stat(path); info.Mode().Perm() != 0o600 {
		t.Fatalf("file mode changed to %v", info.Mode().Perm())
	}

	for _, bad := range []string{`{}`, `{"max_models":0}`, `{"max_models_per_type":{"chat":0}}`, `{"max_models_per_type":{"a b":1}}`, `{"max_models_per_type":{"null":1}}`, `{"max_models":1001}`, `x`} {
		if w := put(bad); w.Code != http.StatusBadRequest {
			t.Errorf("%s: got %d", bad, w.Code)
		}
	}

	// A limit edited in the file by hand since the start is kept and applies;
	// null removes a type's limit.
	text, _ := os.ReadFile(path)
	os.WriteFile(path, []byte(strings.Replace(string(text), "{chat: 1}", "{chat: 1, tts: 2}", 1)), 0o600)
	put(`{"max_models_per_type":{"chat":null,"stt":3}}`)
	if l := bm.Limits(); l.MaxModels != 2 || !maps.Equal(l.PerType, map[string]int{"tts": 2, "stt": 3}) {
		t.Fatalf("the change was not laid over the file: %+v", l)
	}

	// A file that cannot be updated leaves the running limits alone.
	os.Remove(path)
	if w := put(`{"max_models":9}`); w.Code != http.StatusInternalServerError {
		t.Fatalf("got %d %s", w.Code, w.Body)
	} else if strings.Contains(w.Body.String(), path) {
		t.Fatalf("the answer names the file: %s", w.Body)
	}
	if n := bm.Limits().MaxModels; n != 2 {
		t.Fatalf("max_models is %d after a failed save", n)
	}
}

func TestAdminState(t *testing.T) {
	smi, _ := settleTestSMI(t, 17500)
	cfg := speechTestConfig(smi)
	cfg.Backend.VRAMHeadroom = []int{1000}
	cfg.Models[0].Parallel, cfg.Models[0].ContextSize = 4, 8192
	cfg.Backend.Env = map[string]string{"TOKEN": "hunter2"}
	bm := NewBackendManager(cfg, "", NewLogger())
	settleTestCache(bm, cfg, "a") // 15000 MB
	a := idleBackend("a", time.Minute)
	a.InFlightAdd()
	bm.backends["a"] = a
	ps := NewProxyServer(cfg, bm)
	w := httptest.NewRecorder()
	ps.handle(w, httptest.NewRequest("GET", "/admin/state", nil))
	if s := w.Body.String(); strings.Contains(s, "hunter2") || strings.Contains(s, "/dev/null") {
		t.Fatalf("state leaks configuration: %s", s)
	}
	var st GatewayState
	if err := json.Unmarshal(w.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	m := st.Models[0]
	if m.Status != "loaded" || m.InFlight != 1 || m.Parallel != 4 || m.ContextLength != 2048 || *m.IdleSeconds < 59 {
		t.Fatalf("model a: %+v", m)
	}
	if st.Models[1].Status != "unloaded" || st.Models[1].VRAM != nil || st.Models[2].Type != "tts" {
		t.Fatalf("models: %+v", st.Models)
	}
	// 24000 total, 1000 headroom, 2500 used by something other than a.
	if g := st.GPUs[0]; g.Budget != 20500 {
		t.Fatalf("gpu: %+v", g)
	}

	// Loading b must not pass for another program taking VRAM.
	bm.reserved["b"] = true
	if g := bm.State().GPUs[0]; g.Budget != 20500 {
		t.Fatalf("budget moved during a load: %+v", g)
	}
	// Nor does one that exits after nvidia-smi was read.
	delete(bm.backends, "a")
	delete(bm.reserved, "b")
	stats, _ := queryVRAM(smi)
	if got := bm.externalVRAMLocked(stats, false); got[0] != 2500 {
		t.Fatalf("held by other programs: %v", got)
	}
	bm.reserved["b"] = true
	if st := bm.State(); st.Models[1].Status != "loading" || st.ConfigHash == "" {
		t.Fatalf("b: %+v", st.Models[1])
	}
}
