package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Tests for the time a model switch takes: what happens between a request
// for a model that is not loaded and its backend being ready.

// exitingBackend returns a loaded backend whose process takes delay seconds
// to exit after SIGINT, as a large model does.
func exitingBackend(t *testing.T, id string, delay string) *Backend {
	t.Helper()
	ready := filepath.Join(t.TempDir(), "ready")
	// A test run started as a shell background job inherits an ignored
	// SIGINT, which sh cannot trap; hence env.
	cmd := exec.Command("env", "--default-signal=INT", "/bin/sh", "-c", `trap 'sleep `+delay+`; exit 0' INT; : > `+ready+`; while :; do sleep 0.02; done`)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	b := &Backend{ID: id, cmd: cmd, doneCh: make(chan struct{})}
	b.setLastRequest(time.Now())
	go func() { cmd.Wait(); close(b.doneCh) }()
	t.Cleanup(func() { cmd.Process.Kill() })
	for range 200 {
		if _, err := os.Stat(ready); err == nil {
			return b
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("helper process did not start")
	return nil
}

// A config edit that does not change the model file must not make admission
// forget how big the model is (observed 2026-12-24: with every cache entry
// stale, inkling-2-mini was started next to qwen4-35b, read 17.6 GB, failed to
// allocate, and only then was qwen4-35b evicted and the load repeated).
func TestStaleEstimateStillEvicts(t *testing.T) {
	smi, _ := settleTestSMI(t, 20000)
	cfg := settleTestConfig(smi, 3)
	bm := NewBackendManager(cfg, "", NewLogger())
	settleTestCache(bm, cfg, "b") // 15000 MB
	cfg.Backend.CommonArgs = []string{"--no-kv-unified"}

	a := &Backend{ID: "a"}
	a.setLastRequest(time.Now())
	bm.mu.Lock()
	defer bm.mu.Unlock()
	bm.backends["a"] = a
	if err := bm.ensureCapacityLocked(cfg.FindModel("b")); err != nil {
		t.Fatal(err)
	}
	if len(bm.backends) != 0 {
		t.Error("b was admitted next to a model it cannot fit beside")
	}
}

func TestEstimateVRAMFallbacks(t *testing.T) {
	file := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(file, 700<<20); err != nil {
		t.Fatal(err)
	}
	base := ModelConfig{ID: "m", Path: file, Devices: []string{"CUDA0", "CUDA1"}, TensorSplit: "1,0"}
	cache := VRAMCache{"m": {Vram: 9000, GPUVRAM: []int{6000, 3000}, Config: base.Snapshot(nil)}}

	tests := []struct {
		name   string
		cache  VRAMCache
		change func(*ModelConfig)
		total  int
		perGPU string
	}{
		{"current", cache, func(*ModelConfig) {}, 9000, "[6000 3000]"},
		{"other flags", cache, func(m *ModelConfig) { m.ExtraArgs = []string{"--jinja"} }, 9000, "[6000 3000]"},
		{"other split", cache, func(m *ModelConfig) { m.TensorSplit = "0.5,0.5" }, 9000, "[]"},
		{"other file", VRAMCache{"m": {Vram: 9000, Config: ModelConfigSnapshot{Path: "/old.gguf"}}}, func(*ModelConfig) {}, 700, "[]"},
		{"never measured", VRAMCache{}, func(*ModelConfig) {}, 700, "[]"},
		{"never measured, own binary", VRAMCache{}, func(m *ModelConfig) { m.Binary = "x" }, 0, "[]"},
	}
	for _, tt := range tests {
		m := base
		tt.change(&m)
		total, perGPU := estimateVRAM(tt.cache, &m, nil)
		if total != tt.total || fmt.Sprint(perGPU) != tt.perGPU {
			t.Errorf("%s: got %d %v, want %d %s", tt.name, total, perGPU, tt.total, tt.perGPU)
		}
	}
}

// Unloading a model takes seconds. Requests for other models, and the model
// lists, must not wait for it; a load must, because the VRAM is still in use.
func TestUnloadDoesNotBlockOtherRequests(t *testing.T) {
	cfg := settleTestConfig("/nonexistent/nvidia-smi", 3)
	bm := NewBackendManager(cfg, "", NewLogger())
	bm.backends["a"] = exitingBackend(t, "a", "0.7")
	bm.backends["b"] = &Backend{ID: "b"}

	stopped := make(chan error, 1)
	go func() { stopped <- bm.StopModel("a", false, "test") }()
	for unloading := false; !unloading; time.Sleep(time.Millisecond) {
		bm.mu.RLock()
		unloading = bm.stopping == 1
		bm.mu.RUnlock()
	}

	start := time.Now()
	if _, err := bm.EnsureLoaded("b"); err != nil {
		t.Fatal(err)
	}
	if bm.IsLoaded("a") {
		t.Error("a is still listed while it unloads")
	}
	if d := time.Since(start); d > 300*time.Millisecond {
		t.Errorf("a request for a loaded model waited %v for another model to unload", d)
	}

	bm.mu.Lock()
	err := bm.ensureCapacityLocked(cfg.FindModel("c"))
	bm.mu.Unlock()
	if err == nil || !strings.Contains(err.Error(), "finish unloading") {
		t.Errorf("c admitted while a still holds its VRAM (err = %v)", err)
	}

	if err := <-stopped; err != nil {
		t.Fatal(err)
	}
	bm.mu.Lock()
	defer bm.mu.Unlock()
	if err := bm.ensureCapacityLocked(cfg.FindModel("c")); err != nil {
		t.Errorf("c not admitted after a is gone: %v", err)
	}
}

func TestStopEndsBackendsTogether(t *testing.T) {
	bm := NewBackendManager(settleTestConfig("", 3), "", NewLogger())
	for _, id := range []string{"a", "b", "c"} {
		bm.backends[id] = exitingBackend(t, id, "0.6")
	}
	start := time.Now()
	bm.Stop()
	if d := time.Since(start); d > 1200*time.Millisecond {
		t.Errorf("stopping three backends of 0.6 s each took %v", d)
	}
	if len(bm.backends) != 0 {
		t.Error("backends left after Stop")
	}
}

func TestWaitHealthNoticesExitAtOnce(t *testing.T) {
	bm := NewBackendManager(settleTestConfig("", 1), "", NewLogger())
	done := make(chan struct{})
	time.AfterFunc(20*time.Millisecond, func() { close(done) })
	start := time.Now()
	err := bm.waitHealth(done, bm.shutdownCh, 1, "/health", 10*time.Second, "")
	if err == nil || !strings.Contains(err.Error(), "exited") {
		t.Fatalf("err = %v", err)
	}
	if d := time.Since(start); d > healthPollInterval/2 {
		t.Errorf("took %v to notice the process had exited", d)
	}
}

// The first load of a model must be measured against the VRAM in use before
// it started, and must not hold up the request that triggered it.
func TestAutoProfileMeasuresInBackground(t *testing.T) {
	if testing.Short() {
		t.Skip("takes 3 s")
	}
	engines["fake"] = fakeEngine{}
	defer delete(engines, "fake")
	smi, usedFile := settleTestSMI(t, 1000)
	cfg := settleTestConfig(smi, 1)
	cfg.Server.HealthTimeoutSeconds = 20
	cfg.Models = []ModelConfig{{ID: "m", Engine: "fake", Path: "weights", Env: map[string]string{"FAKE_ENGINE_SERVER": "1"}}}
	bm := NewBackendManager(cfg, filepath.Join(t.TempDir(), "config.yaml"), NewLogger())
	defer bm.Stop()

	start := time.Now()
	b, err := bm.EnsureLoaded("m")
	if err != nil {
		t.Fatal(err)
	}
	b.InFlightDone()
	if d := time.Since(start); d > 2500*time.Millisecond {
		t.Errorf("load took %v: it waited for the VRAM measurement", d)
	}
	if err := os.WriteFile(usedFile, []byte("6000"), 0o644); err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(10 * time.Second); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		if e, ok := LoadVRAMCache(bm.vramCacheP)["m"]; ok {
			if e.Vram != 5000 || fmt.Sprint(e.GPUVRAM) != "[5000]" {
				t.Errorf("measured %d %v, want 5000 [5000]", e.Vram, e.GPUVRAM)
			}
			return
		}
	}
	t.Error("no measurement was saved")
}

// Shutdown must also wait for an unload that some other caller began, or
// llama-switch exits and leaves the process behind.
func TestStopWaitsForUnloadUnderWay(t *testing.T) {
	bm := NewBackendManager(settleTestConfig("", 3), "", NewLogger())
	a := exitingBackend(t, "a", "0.5")
	bm.backends["a"] = a
	go bm.StopModel("a", false, "test")
	for unloading := false; !unloading; time.Sleep(time.Millisecond) {
		bm.mu.RLock()
		unloading = bm.stopping == 1
		bm.mu.RUnlock()
	}
	bm.Stop()
	select {
	case <-a.doneCh:
	default:
		t.Error("Stop returned while a backend process was still running")
	}
}

// Once Stop has begun, no backend it is stopping may be handed out.
func TestStopHandsOutNoBackend(t *testing.T) {
	bm := NewBackendManager(settleTestConfig("", 3), "", NewLogger())
	for _, id := range []string{"a", "b"} {
		bm.backends[id] = exitingBackend(t, id, "0.4")
	}
	bm.StartDraining()
	stopped := make(chan struct{})
	go func() { bm.Stop(); close(stopped) }()
	<-bm.shutdownCh
	for {
		bm.mu.RLock()
		n, stopping := len(bm.backends), bm.stopping
		bm.mu.RUnlock()
		if stopping > 0 {
			if n != 0 {
				t.Errorf("%d interrupted backend(s) still available to requests", n)
			}
			break
		}
		time.Sleep(time.Millisecond)
	}
	<-stopped
}
