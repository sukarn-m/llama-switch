package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// GPUInfo holds per-GPU VRAM figures (in MB).
type GPUInfo struct {
	Total int
	Used  int
	Free  int
}

// VRAMStats holds aggregate VRAM across all GPUs.
type VRAMStats struct {
	Total int
	Used  int
	Free  int
	GPUs  []GPUInfo
}

// queryVRAM runs nvidia-smi and returns aggregate VRAM stats.
func queryVRAM(smiPath string) (*VRAMStats, error) {
	out, err := exec.Command(smiPath,
		"--query-gpu=memory.total,memory.used,memory.free",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi: %w", err)
	}

	stats := &VRAMStats{}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) != 3 {
			return nil, fmt.Errorf("nvidia-smi: unexpected line format: %q", line)
		}
		total, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: failed to parse total: %w", err)
		}
		used, err := strconv.Atoi(strings.TrimSpace(parts[1]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: failed to parse used: %w", err)
		}
		free, err := strconv.Atoi(strings.TrimSpace(parts[2]))
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: failed to parse free: %w", err)
		}
		stats.Total += total
		stats.Used += used
		stats.Free += free
		stats.GPUs = append(stats.GPUs, GPUInfo{Total: total, Used: used, Free: free})
	}

	if len(stats.GPUs) == 0 {
		return nil, fmt.Errorf("no GPUs found in nvidia-smi output")
	}
	return stats, nil
}

// withPending returns the stats with pending[i] MB more in use on GPU i, for
// VRAM that is spoken for but not visible to nvidia-smi yet.
func (s *VRAMStats) withPending(pending []int) *VRAMStats {
	if len(pending) == 0 {
		return s
	}
	adj := &VRAMStats{Total: s.Total, GPUs: make([]GPUInfo, len(s.GPUs))}
	for i, g := range s.GPUs {
		used := g.Used
		if i < len(pending) {
			used = min(used+pending[i], g.Total)
		}
		adj.GPUs[i] = GPUInfo{Total: g.Total, Used: used, Free: g.Total - used}
		adj.Used += used
		adj.Free += g.Total - used
	}
	return adj
}

// ── VRAM cache (JSON sidecar) ────────────────

// ModelConfigSnapshot captures the subset of ModelConfig fields that
// affect VRAM usage. It is stored alongside each cached VRAM measurement
// so the code can detect when a config change has made a cached value
// stale. Backend-level common_args are also included since they affect
// batch size, flash attention, and cache settings.
type ModelConfigSnapshot struct {
	Path           string   `json:"path"`
	Mmproj         string   `json:"mmproj"`
	ContextSize    int      `json:"context_size"`
	Parallel       int      `json:"parallel"`
	Devices        []string `json:"devices"`
	TensorSplit    string   `json:"tensor_split"`
	CtxCheckpoints int      `json:"ctx_checkpoints"`
	CacheRAM       *int     `json:"cache_ram,omitempty"`
	ExtraArgs      []string `json:"extra_args"`
	CommonArgs     []string `json:"common_args"`
	// Per-model runtime override fields (affect VRAM when set)
	Engine string   `json:"engine,omitempty"`
	Binary string   `json:"binary,omitempty"`
	Args   []string `json:"args,omitempty"`
	Env    []string `json:"env,omitempty"`
}

// CacheEntry stores a measured VRAM value together with the config
// snapshot that was in effect when the measurement was taken.
// GPUVRAM holds per-GPU VRAM (MB), indexed by nvidia-smi GPU index.
// It is empty for legacy cache entries (pre-dating per-GPU profiling).
type CacheEntry struct {
	Vram    int                 `json:"vram"`
	GPUVRAM []int               `json:"gpu_vram,omitempty"`
	Config  ModelConfigSnapshot `json:"config"`
}

// VRAMCache maps model IDs to their profiled cache entries.
type VRAMCache map[string]CacheEntry

func vramCachePath(cfg *Config, configPath string) string {
	dir := filepath.Dir(expand(configPath))
	return filepath.Join(dir, "vram-cache.json")
}

// LoadVRAMCache reads the VRAM cache from disk. It gracefully handles
// the legacy flat format (map[string]int) by returning an empty cache
// so that all models are re-profiled.
func LoadVRAMCache(path string) VRAMCache {
	data, err := os.ReadFile(path)
	if err != nil {
		return VRAMCache{}
	}
	var cache VRAMCache
	if err := json.Unmarshal(data, &cache); err != nil {
		// Legacy format was map[string]int, or corrupt. Force re-profiling.
		return VRAMCache{}
	}
	return cache
}

func SaveVRAMCache(path string, cache VRAMCache) error {
	data, err := json.MarshalIndent(cache, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0644)
}

// estimateVRAM returns the best available figure for a model's VRAM use: the
// total (MB) and the share per GPU, indexed by nvidia-smi GPU index. perGPU is
// nil when only a total is known, and total is 0 when nothing is.
//
// A measurement taken with another config is still used if it is of the same
// model file. It may be somewhat off, but the alternative is to know nothing,
// and an unknown model is admitted without a check: it then reads its whole
// file from disk, fails to allocate next to the model already loaded, and has
// to start again (observed 2026-12-24 after a common_args edit made every
// entry stale: 47 s lost on inkling-2-mini, 110 s on qwen4-35b). The figure is
// replaced the next time the model loads with nothing else running.
//
// A model never measured is assumed to need at least Engine.MinVRAMMB.
func estimateVRAM(cache VRAMCache, mc *ModelConfig, commonArgs []string) (total int, perGPU []int) {
	if entry, ok := cache[mc.ID]; ok && entry.Vram > 0 {
		if entry.Config.Equal(mc.Snapshot(commonArgs)) {
			return entry.Vram, modelShares(mc, entry)
		}
		if mc.Path != "" && entry.Config.Path == mc.Path {
			if sliceEqual(entry.Config.Devices, mc.Devices) && entry.Config.TensorSplit == mc.TensorSplit {
				return entry.Vram, modelShares(mc, entry)
			}
			return entry.Vram, nil // laid out differently: only the total carries over
		}
	}
	return mc.engine().MinVRAMMB(mc), nil
}

// shareNoiseMB is how much a GPU's usage may move by itself during a
// measurement, e.g. by a desktop.
const shareNoiseMB = 64

// modelShares returns the measured VRAM per GPU without what is not the
// model's: another program's noise, and GPUs the model does not name. It is
// nil when the breakdown cannot be right: older measurements recorded the
// whole usage of a GPU the model did not touch.
func modelShares(mc *ModelConfig, entry CacheEntry) []int {
	shares := slices.Clone(entry.GPUVRAM)
	named := make([]bool, len(shares))
	for _, dev := range mc.Devices {
		i := deviceNameToIndex(dev)
		if i < 0 {
			return shares // it is not known which GPU that is
		}
		if i < len(named) {
			named[i] = true
		}
	}
	sum := 0
	for i := range shares {
		if shares[i] < shareNoiseMB || (len(mc.Devices) > 0 && !named[i]) {
			shares[i] = 0
		}
		sum += shares[i]
	}
	if sum == 0 || (len(mc.Devices) == 0 && sum > entry.Vram+shareNoiseMB) {
		return nil
	}
	return shares
}

// placedByServer reports whether the model's server divides it over several
// GPUs by their free memory when it starts, so that the measured division
// says nothing about the next load.
func placedByServer(mc *ModelConfig, perGPU []int) bool {
	if len(mc.Devices) > 0 || mc.TensorSplit != "" {
		return false
	}
	used := 0
	for _, mb := range perGPU {
		if mb > 0 {
			used++
		}
	}
	return used > 1
}

// vramEstimate returns the total part of estimateVRAM.
func vramEstimate(cache VRAMCache, mc *ModelConfig, commonArgs []string) int {
	total, _ := estimateVRAM(cache, mc, commonArgs)
	return total
}

// vramEstimatePerGPU returns the per-GPU part of estimateVRAM, or nil if
// there is none. Entries for GPUs the model doesn't use are 0.
func vramEstimatePerGPU(cache VRAMCache, mc *ModelConfig, commonArgs []string) []int {
	_, perGPU := estimateVRAM(cache, mc, commonArgs)
	if len(perGPU) == 0 {
		return nil
	}
	return perGPU
}

// vramFitsPerGPU checks whether each GPU the model targets has enough
// free VRAM for its profiled share. headroom is
// backend.vram_headroom: MB to leave free per GPU index for the desktop
// and other programs. The profiled measurement already includes KV cache
// and compute buffers (it is taken after the model is healthy).
// If per-GPU profile data is unavailable, falls back to the aggregate check.
func vramFitsPerGPU(stats *VRAMStats, mc *ModelConfig, cache VRAMCache, commonArgs []string, headroom []int) bool {
	short := vramShortGPUs(stats, mc, cache, commonArgs, headroom)
	if short == nil {
		// Not known per GPU: fall back to aggregate check
		needed := vramEstimate(cache, mc, commonArgs)
		if needed == 0 {
			return true // unknown VRAM, proceed optimistically
		}
		for _, h := range headroom {
			needed += h
		}
		return stats.Free >= needed
	}
	return len(short) == 0
}

// vramShortGPUs lists the GPUs (nvidia-smi indices) that lack the free VRAM
// vramFitsPerGPU asks for. nil means the per-GPU need is not known.
func vramShortGPUs(stats *VRAMStats, mc *ModelConfig, cache VRAMCache, commonArgs []string, headroom []int) []int {
	perGPU := vramEstimatePerGPU(cache, mc, commonArgs)
	if perGPU == nil || placedByServer(mc, perGPU) {
		return nil
	}
	short := []int{}
	// Map device names (CUDA0, CUDA1, ...) to nvidia-smi GPU indices.
	// nvidia-smi lists GPUs in index order; CUDA0 = index 0, etc.
	gpus := make([]int, 0, len(perGPU))
	for _, devName := range mc.Devices {
		gpus = append(gpus, deviceNameToIndex(devName))
	}
	if len(mc.Devices) == 0 { // it may use any GPU: check where it was measured
		for i := range perGPU {
			gpus = append(gpus, i)
		}
	}
	for _, gpuIdx := range gpus {
		if gpuIdx < 0 || gpuIdx >= len(stats.GPUs) {
			continue // can't map, skip this GPU
		}
		needed := 0
		if gpuIdx < len(perGPU) {
			needed = perGPU[gpuIdx]
		}
		if needed == 0 {
			continue
		}
		required := needed
		if gpuIdx < len(headroom) {
			required += headroom[gpuIdx]
		}
		if stats.GPUs[gpuIdx].Free < required {
			short = append(short, gpuIdx)
		}
	}
	return short
}

// deviceNameToIndex converts a CUDA device name like "CUDA0" to the
// nvidia-smi GPU index 0. Returns -1 if the name can't be parsed.
func deviceNameToIndex(name string) int {
	if len(name) < 5 || !strings.EqualFold(name[:4], "CUDA") {
		return -1
	}
	n, err := strconv.Atoi(name[4:])
	if err != nil || n < 0 {
		return -1
	}
	return n
}

// computePerGPUDelta returns the per-GPU VRAM delta (in MB) between
// two VRAMStats snapshots. The result is indexed by nvidia-smi GPU
// index, 0 where usage did not rise. If before is nil, after.Used per GPU is
// returned directly.
func computePerGPUDelta(before, after *VRAMStats) []int {
	if after == nil || len(after.GPUs) == 0 {
		return nil
	}
	result := make([]int, len(after.GPUs))
	for i, gpu := range after.GPUs {
		if before != nil && i < len(before.GPUs) {
			result[i] = max(0, gpu.Used-before.GPUs[i].Used)
		} else {
			result[i] = gpu.Used
		}
	}
	return result
}

// ── Snapshot helpers ─────────────────────────

// modelFileSizeMB returns the size of the model's .gguf file in MB,
// or 0 if the file can't be stat'd.
func modelFileSizeMB(mc *ModelConfig) int {
	path := expand(mc.Path)
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return int(info.Size() / (1024 * 1024))
}

// validateVRAMMeasurement checks whether a profiled VRAM figure is
// plausible: at least a small floor, to catch near-zero measurements from
// corrupted deltas, and at least the engine's lower bound for the model
// (Engine.MinVRAMMB), if it has one. Returns nil if the measurement is
// plausible, or an error explaining why it's rejected.
func validateVRAMMeasurement(mc *ModelConfig, measuredMB int) error {
	const minPlausible = 256 // 256 MB floor for any real model

	if measuredMB < minPlausible {
		return fmt.Errorf("measured %d MB is below %d MB floor — likely a corrupted measurement", measuredMB, minPlausible)
	}

	if minMB := mc.engine().MinVRAMMB(mc); measuredMB < minMB {
		return fmt.Errorf("measured %d MB is less than model file size %d MB — model may not have fully loaded", measuredMB, minMB)
	}

	return nil
}

// Snapshot extracts the VRAM-affecting fields from a ModelConfig into
// a ModelConfigSnapshot suitable for cache invalidation. Includes
// backend-level common_args since they affect VRAM too.
func (m *ModelConfig) Snapshot(commonArgs []string) ModelConfigSnapshot {
	// Sort env keys for deterministic comparison
	envKeys := make([]string, 0, len(m.Env))
	for k := range m.Env {
		envKeys = append(envKeys, k+"="+expand(m.Env[k]))
	}
	sort.Strings(envKeys)

	return ModelConfigSnapshot{
		Path:           m.Path,
		Mmproj:         m.Mmproj,
		ContextSize:    m.ContextSize,
		Parallel:       m.Parallel,
		Devices:        m.Devices,
		TensorSplit:    m.TensorSplit,
		CtxCheckpoints: m.CtxCheckpoints,
		CacheRAM:       m.CacheRAM,
		ExtraArgs:      m.ExtraArgs,
		CommonArgs:     commonArgs,
		Engine:         m.Engine,
		Binary:         m.Binary,
		Args:           m.Args,
		Env:            envKeys,
	}
}

// Equal reports whether two snapshots describe the same set of
// VRAM-affecting configuration. Slices are compared element-wise
// (nil and empty slices are treated as equal).
func (s ModelConfigSnapshot) Equal(other ModelConfigSnapshot) bool {
	if s.Path != other.Path ||
		s.Mmproj != other.Mmproj ||
		s.ContextSize != other.ContextSize ||
		s.Parallel != other.Parallel ||
		s.TensorSplit != other.TensorSplit ||
		s.CtxCheckpoints != other.CtxCheckpoints ||
		s.Engine != other.Engine ||
		s.Binary != other.Binary {
		return false
	}
	// CacheRAM is *int: nil = unset, 0 = explicitly disabled.
	// Both unset → equal. One set, one not → not equal. Both set → compare values.
	if (s.CacheRAM == nil) != (other.CacheRAM == nil) {
		return false
	}
	if s.CacheRAM != nil && *s.CacheRAM != *other.CacheRAM {
		return false
	}
	if !sliceEqual(s.Devices, other.Devices) {
		return false
	}
	if !sliceEqual(s.ExtraArgs, other.ExtraArgs) {
		return false
	}
	if !sliceEqual(s.CommonArgs, other.CommonArgs) {
		return false
	}
	if !sliceEqual(s.Args, other.Args) {
		return false
	}
	if !sliceEqual(s.Env, other.Env) {
		return false
	}
	return true
}

// sliceEqual compares two string slices, treating nil and empty as equal.
func sliceEqual(a, b []string) bool {
	if len(a) == 0 && len(b) == 0 {
		return true
	}
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
