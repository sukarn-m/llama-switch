package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"
)

// ── Live state for a front end ───────────────
//
// GET /admin/state describes the running service in one answer: the limits,
// the GPUs, and every configured model with what it needs and whether it is
// loaded. sai-portal routes, queues and draws from it. It carries no paths,
// command lines or environment values, which may hold secrets.

// GatewayState is the answer of GET /admin/state.
type GatewayState struct {
	Object             string       `json:"object"`
	Version            string       `json:"version"`
	ConfigHash         string       `json:"config_hash"` // changes when the limits or the published model settings do
	Draining           bool         `json:"draining"`
	Limits             Limits       `json:"limits"`
	IdleTimeoutMinutes int          `json:"idle_timeout_minutes"`
	Queued             int          `json:"queued"` // models waiting for room
	GPUs               []GPUState   `json:"gpus"`   // empty if nvidia-smi cannot be read
	Models             []ModelState `json:"models"`
}

// GPUState describes one GPU, in MB.
type GPUState struct {
	Index    int `json:"index"`
	Total    int `json:"total_mb"`
	Used     int `json:"used_mb"`
	Headroom int `json:"headroom_mb"`
	// Budget is what all loaded models together may use: the total less the
	// headroom and what other programs hold.
	Budget int `json:"budget_mb"`
}

// ModelState describes one configured model. Status is "loaded", "loading",
// "queued" (waiting for room) or "unloaded".
type ModelState struct {
	ID               string   `json:"id"`
	Name             string   `json:"name"`
	Type             string   `json:"type"`
	Engine           string   `json:"engine"`
	Status           string   `json:"status"`
	InFlight         int64    `json:"in_flight"`
	IdleSeconds      *int     `json:"idle_seconds,omitempty"` // loaded models only
	Parallel         int      `json:"parallel,omitempty"`     // absent when not configured
	ContextLength    int      `json:"context_length,omitempty"`
	InputModalities  []string `json:"input_modalities"`
	OutputModalities []string `json:"output_modalities"`
	// VRAM is the estimate per GPU index in MB; absent when it is not known
	// how much the model needs on which GPU.
	VRAM []int `json:"vram_mb,omitempty"`
}

// ContextPerSlot is the context one request can use, 0 when not configured.
func (m *ModelConfig) ContextPerSlot() int {
	return max(m.ContextSize, 0) / max(m.Parallel, 1)
}

// State collects the live state. nvidia-smi is run without holding bm.mu.
func (bm *BackendManager) State() GatewayState {
	bm.mu.RLock()
	starts, stops := bm.starts, bm.stops
	bm.mu.RUnlock()
	stats, _ := queryVRAM(bm.cfg.Backend.NvidiaSMI) // nil on error

	bm.mu.Lock()
	defer bm.mu.Unlock()
	st := GatewayState{
		Object:             "llama_switch.state",
		Version:            Version,
		Draining:           bm.IsDraining(),
		Limits:             bm.limitsLocked(),
		IdleTimeoutMinutes: bm.cfg.Server.IdleTimeoutMinutes,
		GPUs:               []GPUState{},
		Models:             make([]ModelState, 0, len(bm.cfg.Models)),
	}
	if st.Limits.PerType == nil {
		st.Limits.PerType = map[string]int{}
	}
	gpuCount := 0
	if stats != nil {
		gpuCount = len(stats.GPUs)
	}

	for i := range bm.cfg.Models {
		mc := &bm.cfg.Models[i]
		m := ModelState{
			ID: mc.ID, Name: mc.displayName(), Type: mc.ModelType(), Engine: mc.engine().Name(),
			Status: "unloaded", Parallel: mc.Parallel, ContextLength: mc.ContextPerSlot(),
			InputModalities: mc.InputModalities(), OutputModalities: mc.OutputModalities(),
			VRAM: bm.publishedVRAM(mc, gpuCount),
		}
		if b, ok := bm.backends[mc.ID]; ok {
			idle := int(time.Since(b.lastRequest()).Seconds())
			m.Status, m.InFlight, m.IdleSeconds = "loaded", b.InFlight(), &idle
		} else if bm.reserved[mc.ID] {
			m.Status = "loading"
		} else if _, ok := bm.loading[mc.ID]; ok {
			m.Status = "queued"
			st.Queued++
		}
		st.Models = append(st.Models, m)
	}

	if stats != nil {
		external := bm.externalVRAMLocked(stats, starts == bm.starts && stops == bm.stops)
		for i, g := range stats.GPUs {
			headroom := 0
			if i < len(bm.cfg.Backend.VRAMHeadroom) {
				headroom = bm.cfg.Backend.VRAMHeadroom[i]
			}
			st.GPUs = append(st.GPUs, GPUState{
				Index: i, Total: g.Total, Used: g.Used, Headroom: headroom,
				Budget: max(0, g.Total-headroom-external[i]),
			})
		}
	}
	st.ConfigHash = configHash(st)
	return st
}

// publishedVRAM returns the model's estimate per GPU, or nil if it is not
// known. A total without a breakdown is placed when there is only one GPU it
// can be on.
func (bm *BackendManager) publishedVRAM(mc *ModelConfig, gpuCount int) []int {
	total, perGPU := estimateVRAM(bm.vramCache, mc, bm.cfg.Backend.CommonArgs)
	if len(perGPU) > 0 {
		return perGPU
	}
	if total <= 0 {
		return nil
	}
	gpu := -1
	if len(mc.Devices) == 1 {
		gpu = deviceNameToIndex(mc.Devices[0])
	} else if len(mc.Devices) == 0 && gpuCount == 1 {
		gpu = 0
	}
	if gpu < 0 {
		return nil
	}
	out := make([]int, gpu+1)
	out[gpu] = total
	return out
}

// externalVRAMLocked returns the VRAM per GPU held by anything but our
// backends. It can only be told apart while no model is coming or going and
// the need of every loaded one is known, so the last such reading is reported
// otherwise. unmoved is whether no backend started or exited since stats were
// read. Caller must hold bm.mu.
func (bm *BackendManager) externalVRAMLocked(stats *VRAMStats, unmoved bool) []int {
	external := make([]int, len(stats.GPUs))
	for i, g := range stats.GPUs {
		external[i] = g.Used
	}
	settled := unmoved && len(bm.reserved) == 0 && bm.stopping == 0 && bm.nextSettleLocked().IsZero()
	subtract := func(id string) {
		mc := bm.cfg.FindModel(id)
		if mc == nil {
			return
		}
		vram := bm.publishedVRAM(mc, len(stats.GPUs))
		if vram == nil {
			settled = false
		}
		for i, mb := range vram {
			if i < len(external) {
				external[i] -= mb
			}
		}
	}
	for id := range bm.backends {
		subtract(id)
	}
	for id := range bm.reserved {
		if _, up := bm.backends[id]; !up {
			subtract(id)
		}
	}
	for i := range external {
		external[i] = max(0, external[i])
	}
	if settled {
		bm.externalVRAM = external
	}
	if len(bm.externalVRAM) == len(external) {
		return bm.externalVRAM
	}
	return external // no better reading yet
}

// configHash fingerprints the settings in a state, leaving out what changes
// by itself.
func configHash(st GatewayState) string {
	models := make([]ModelState, len(st.Models))
	for i, m := range st.Models {
		m.Status, m.InFlight, m.IdleSeconds, m.VRAM = "", 0, nil, nil
		models[i] = m
	}
	data, _ := json.Marshal([]any{st.Limits, st.IdleTimeoutMinutes, models})
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:8])
}

func (ps *ProxyServer) handleAdminState(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(ps.bm.State())
}

// handleAdminLimits changes the limits and answers with the new state.
func (ps *ProxyServer) handleAdminLimits(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<16))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}
	var c LimitsChange
	if err := json.Unmarshal(body, &c); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid limits: "+err.Error())
		return
	}
	if c.MaxModels == nil && len(c.PerType) == 0 {
		writeJSONError(w, http.StatusBadRequest, "nothing to change: give max_models or max_models_per_type")
		return
	}
	if err := ps.bm.SetLimits(c); err != nil {
		var save *limitsSaveError
		if !errors.As(err, &save) {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		ps.bm.logger.Printf("limits not changed: %v", err)
		// Other errors can quote the file or its path.
		msg, reason := "config file not updated; see the llama-switch log", uneditable("")
		if errors.As(err, &reason) {
			msg = save.Error()
		}
		writeJSONError(w, http.StatusInternalServerError, msg)
		return
	}
	ps.handleAdminState(w, r)
}
