package main

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Backend represents a single running backend server process for one model.
type Backend struct {
	ID        string // canonical model config ID
	Port      int
	cmd       *exec.Cmd
	logPrefix string
	doneCh    chan struct{}
	mu        sync.Mutex
	lastReq   time.Time
	startedAt time.Time // when the backend passed its health check; see vramSettleWindow
	inFlight  int64     // atomic; number of active proxied requests
	apiKey    string    // backend API key, if the backend requires one
	intOnce   sync.Once // guards the SIGINT sent by interrupt
}

// InFlightAdd increments the in-flight request counter.
func (b *Backend) InFlightAdd() { atomic.AddInt64(&b.inFlight, 1) }

// InFlightDone decrements the in-flight request counter.
func (b *Backend) InFlightDone() { atomic.AddInt64(&b.inFlight, -1) }

// InFlight returns the current in-flight request count.
func (b *Backend) InFlight() int64 { return atomic.LoadInt64(&b.inFlight) }

// BackendManager manages all backend processes: lifecycle, health, and routing.
type BackendManager struct {
	cfg             *Config
	configPath      string
	vramCache       VRAMCache
	vramCacheP      string
	backends        map[string]*Backend   // keyed by canonical model ID
	loading         map[string]*sync.Cond // model ID -> condition variable for in-progress loads (includes requests still queued for capacity)
	reserved        map[string]bool       // model IDs that have been admitted (or are mid-eviction on their own behalf) and WILL spawn; only these count toward MaxModels/pending VRAM
	stopping        int                   // backends whose process has been told to exit but has not yet; their VRAM is still in use
	starts          int                   // number of backend processes spawned so far; lets autoProfile detect a concurrent load
	mu              sync.RWMutex
	portAlloc       portAllocator
	logger          *CondLogger
	sweeperStop     chan struct{}
	sweeperOnce     sync.Once
	shutdownCh      chan struct{} // closed when Stop() is called, aborts waitHealth
	capCh           chan struct{} // closed+recreated to signal capacity queue waiters
	queueDepth      int64         // atomic; number of goroutines waiting in the capacity queue
	draining        atomic.Bool   // when true, reject new load requests
	profiling       atomic.Bool   // when true, profiling is in progress (prevents concurrent profiling)
	skipAutoProfile atomic.Bool   // when true, startBackendLocked skips auto-profiling
	limits          *Limits       // limits set at run time, nil for those of cfg; see limits.go
	limitsFileMu    sync.Mutex    // held while the limits are written to the config file
	stops           int           // backends that have exited so far
	externalVRAM    []int         // MB per GPU held by other programs; see externalVRAMLocked
	backendKey      string        // API key the backends require; auto-generated when not configured
}

type portAllocator struct {
	used  map[int]bool
	start int
	end   int
}

func newPortAllocator(start, end int) portAllocator {
	return portAllocator{
		used:  make(map[int]bool),
		start: start,
		end:   end,
	}
}

// alloc returns a free port from the range. It probes each candidate by
// attempting a TCP bind; ports already in use by other processes (e.g. a
// running llama-switch service) are skipped. Caller must hold bm.mu.
func (pa *portAllocator) alloc() (int, error) {
	for p := pa.start; p <= pa.end; p++ {
		if pa.used[p] {
			continue
		}
		ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", p))
		if err != nil {
			continue // port in use by another process
		}
		ln.Close()
		pa.used[p] = true
		return p, nil
	}
	return 0, fmt.Errorf("no free ports in range %d-%d", pa.start, pa.end)
}

// release marks a port as free. Caller must hold bm.mu.
func (pa *portAllocator) release(p int) {
	delete(pa.used, p)
}

// ── Manager init ─────────────────────────────

func NewBackendManager(cfg *Config, configPath string, logger *CondLogger) *BackendManager {
	// The backends listen on loopback, but any local process could still
	// reach them and bypass the proxy's routing and VRAM admission
	// control. Giving the backends an API key that only the proxy knows
	// closes that. When no key is configured, one is generated for this
	// process, so the protection is on by default.
	backendKey := cfg.Backend.APIKey
	if backendKey == "" {
		backendKey = generateKey()
	}
	bm := &BackendManager{
		cfg:         cfg,
		configPath:  configPath,
		backends:    make(map[string]*Backend),
		loading:     make(map[string]*sync.Cond),
		reserved:    make(map[string]bool),
		portAlloc:   newPortAllocator(cfg.Server.BackendPortStart, cfg.Server.BackendPortEnd),
		logger:      logger,
		sweeperStop: make(chan struct{}),
		shutdownCh:  make(chan struct{}),
		backendKey:  backendKey,
	}
	bm.vramCacheP = vramCachePath(cfg, configPath)
	bm.vramCache = LoadVRAMCache(bm.vramCacheP)
	bm.capCh = make(chan struct{})
	return bm
}

func (bm *BackendManager) Start() {
	go bm.idleSweeper()
}

// Stop shuts down all backends. It signals shutdown first so waitHealth
// aborts, wakes any goroutines blocked in EnsureLoaded's loading cond or
// capacity queue (they must not leak), then stops all backends.
func (bm *BackendManager) Stop() {
	bm.sweeperOnce.Do(func() {
		close(bm.shutdownCh)
		close(bm.sweeperStop)
	})
	bm.mu.Lock()
	defer bm.mu.Unlock()
	// Wake loading-cond waiters: they re-check backends/loading, find
	// nothing loading, and proceed to the drain check below.
	for id, cond := range bm.loading {
		delete(bm.loading, id)
		delete(bm.reserved, id)
		cond.Broadcast()
	}
	// Wake capacity-queue waiters blocked on capCh.
	bm.signalCapacityLocked()
	bm.stopAllLocked("llama-switch shutting down")
}

// stopAllLocked stops every backend, all of them at once, and returns when
// their processes and any that were already being unloaded are gone. Caller
// must hold bm.mu, which is released while waiting.
func (bm *BackendManager) stopAllLocked(reason string) {
	// Empty the map before the lock is first released, so that no request
	// is given a backend that has been told to exit.
	all := make([]*Backend, 0, len(bm.backends))
	for id, b := range bm.backends {
		all = append(all, b)
		delete(bm.backends, id)
	}
	for _, b := range all {
		b.interrupt()
	}
	for _, b := range all {
		bm.stopLocked(b.ID, b, reason)
	}
	for bm.stopping > 0 { // stopLocked signals capCh after decrementing
		ch := bm.capCh
		bm.mu.Unlock()
		<-ch
		bm.mu.Lock()
	}
}

// ── Capacity queue ──────────────────────────

// signalCapacityLocked closes and recreates the capacity signal channel.
// This wakes all goroutines waiting in the capacity queue so they can
// re-check whether capacity is now available.
// Caller must hold bm.mu.
func (bm *BackendManager) signalCapacityLocked() {
	close(bm.capCh)
	bm.capCh = make(chan struct{})
}

// SignalCapacity wakes goroutines waiting in the capacity queue.
// Called after a request completes (InFlightDone) or after a backend
// is stopped. Safe to call without holding bm.mu.
func (bm *BackendManager) SignalCapacity() {
	bm.mu.Lock()
	bm.signalCapacityLocked()
	bm.mu.Unlock()
}

// ── Drain mode ───────────────────────────────

// StartDraining enters drain mode. New backend loads are rejected.
// Existing in-flight requests are allowed to complete.
func (bm *BackendManager) StartDraining() { bm.draining.Store(true) }

// StopDraining exits drain mode. Normal operation resumes.
func (bm *BackendManager) StopDraining() { bm.draining.Store(false) }

// IsDraining returns whether the manager is in drain mode.
func (bm *BackendManager) IsDraining() bool { return bm.draining.Load() }

// ── Idle waiting ────────────────────────────

// WaitIdle blocks until all backends have zero in-flight requests,
// or the timeout expires. Returns nil if idle, error on timeout.
func (bm *BackendManager) WaitIdle(timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()

	for {
		bm.mu.RLock()
		busy := false
		count := len(bm.backends)
		for _, b := range bm.backends {
			if b.InFlight() > 0 {
				busy = true
				break
			}
		}
		bm.mu.RUnlock()

		if !busy {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("timed out waiting for %d backends to become idle", count)
		}
		<-ticker.C
	}
}

// ── Bulk eviction ────────────────────────────

// evictAllLocked stops all backends unconditionally. Caller must hold bm.mu.
// Use only after WaitIdle confirms no active requests.
func (bm *BackendManager) evictAllLocked() {
	bm.stopAllLocked("evicting all backends")
}

// ── Profiling ────────────────────────────────

// ProfileProgress is a callback for profiling progress updates.
type ProfileProgress func(format string, args ...any)

// ProfileResult holds the outcome of profiling a single model.
type ProfileResult struct {
	ModelID string
	Vram    int
	GPUVRAM []int
	Err     error
	Cached  bool
}

// ProfileModels profiles each model one at a time. It drains active
// requests, evicts all backends, then loads/measures/unloads each model.
// The progress callback is called for each step. If a model has a valid
// cache entry, it is skipped (Cached=true) unless force is true.
func (bm *BackendManager) ProfileModels(force bool, progress ProfileProgress) ([]ProfileResult, error) {
	results := make([]ProfileResult, 0, len(bm.cfg.Models))

	// Prevent concurrent profiling
	if !bm.profiling.CompareAndSwap(false, true) {
		return nil, fmt.Errorf("profiling already in progress")
	}
	defer bm.profiling.Store(false)

	// Enter drain mode: reject new requests
	bm.StartDraining()
	defer bm.StopDraining()

	// Wait for active requests to finish
	progress("Draining active requests...")
	drainTimeout := time.Duration(bm.cfg.Server.ProfileDrainSeconds) * time.Second
	if err := bm.WaitIdle(drainTimeout); err != nil {
		progress("Drain timeout — force-evicting (%v)", err)
	}

	// Evict all backends
	bm.mu.Lock()
	bm.evictAllLocked()
	bm.mu.Unlock()
	progress("All backends evicted. Starting profiling...")

	// Copy cache under lock to avoid data race with startBackendLocked
	bm.mu.RLock()
	cache := make(VRAMCache, len(bm.vramCache))
	for k, v := range bm.vramCache {
		cache[k] = v
	}
	bm.mu.RUnlock()

	// Profile each model
	for i := range bm.cfg.Models {
		mc := &bm.cfg.Models[i]

		snap := mc.Snapshot(bm.cfg.Backend.CommonArgs)
		if !force {
			if entry, ok := cache[mc.ID]; ok && entry.Vram > 0 && entry.Config.Equal(snap) {
				progress("[%s] CACHE HIT — %d MB (delete entry to re-profile)", mc.ID, entry.Vram)
				results = append(results, ProfileResult{
					ModelID: mc.ID, Vram: entry.Vram, GPUVRAM: entry.GPUVRAM, Cached: true,
				})
				continue
			}
		}

		progress("[%s] profiling...", mc.ID)

		used, gpuVRAM, err := bm.profileSingleModel(mc)
		if err != nil {
			progress("[%s] FAILED: %v", mc.ID, err)
			results = append(results, ProfileResult{ModelID: mc.ID, Err: err})
			continue
		}

		// Write cache back under lock: after the first model, cache is
		// bm.vramCache itself.
		bm.mu.Lock()
		cache[mc.ID] = CacheEntry{Vram: used, GPUVRAM: gpuVRAM, Config: snap}
		bm.vramCache = cache
		bm.mu.Unlock()
		_ = SaveVRAMCache(bm.vramCacheP, cache)

		gpuStr := ""
		if len(gpuVRAM) > 0 {
			parts := make([]string, len(gpuVRAM))
			for gi, v := range gpuVRAM {
				parts[gi] = fmt.Sprintf("GPU%d:%dMB", gi, v)
			}
			gpuStr = " (" + strings.Join(parts, ", ") + ")"
		}
		progress("[%s] %d MB%s — saved", mc.ID, used, gpuStr)
		results = append(results, ProfileResult{
			ModelID: mc.ID, Vram: used, GPUVRAM: gpuVRAM,
		})
	}

	progress("Done. VRAM estimates saved to %s", bm.vramCacheP)
	return results, nil
}

// profileSingleModel loads one model, measures VRAM, then unloads.
func (bm *BackendManager) profileSingleModel(mc *ModelConfig) (int, []int, error) {
	before, err := queryVRAM(bm.cfg.Backend.NvidiaSMI)
	if err != nil {
		return 0, nil, fmt.Errorf("baseline VRAM query: %w", err)
	}
	baselineUsed := before.Used

	// Suppress auto-profiling during explicit measurement
	bm.skipAutoProfile.Store(true)
	defer bm.skipAutoProfile.Store(false)
	bm.mu.Lock()
	_, err = bm.startBackendLocked(mc)
	bm.mu.Unlock()
	if err != nil {
		return 0, nil, fmt.Errorf("load failed: %w", err)
	}

	time.Sleep(3 * time.Second)

	after, err := queryVRAM(bm.cfg.Backend.NvidiaSMI)
	if err != nil {
		_ = bm.StopModel(mc.ID, true, "VRAM profiling failed (nvidia-smi query)")
		return 0, nil, fmt.Errorf("post-load VRAM query: %w", err)
	}

	used := after.Used - baselineUsed
	if used < 0 {
		used = after.Used
	}
	gpuVRAM := computePerGPUDelta(before, after)

	_ = bm.StopModel(mc.ID, true, "VRAM profiling finished")

	if verr := validateVRAMMeasurement(mc, used); verr != nil {
		return 0, nil, verr
	}

	return used, gpuVRAM, nil
}

// ── Backend lifecycle ────────────────────────

// EnsureLoaded makes sure the model is loaded and healthy, loading or
// evicting as needed. Returns the backend or an error. The write lock is
// released during health-check polling and auto-profiling so that requests
// for other already-loaded models are not blocked.
func (bm *BackendManager) EnsureLoaded(modelID string) (*Backend, error) {
	for {
		mc := bm.cfg.FindModel(modelID)
		if mc == nil {
			return nil, fmt.Errorf("unknown model: %s", modelID)
		}
		canonicalID := mc.ID

		// Fast path: already loaded
		bm.mu.RLock()
		if b, ok := bm.backends[canonicalID]; ok {
			b.InFlightAdd()
			bm.mu.RUnlock()
			return b, nil
		}

		// Check if another goroutine is already loading this model
		bm.mu.RUnlock()

		// Slow path: acquire write lock and load
		bm.mu.Lock()

		// Double-check after acquiring write lock
		if b, ok := bm.backends[canonicalID]; ok {
			b.InFlightAdd()
			bm.mu.Unlock()
			return b, nil
		}

		// Check loading map under write lock (concurrent map read/write safe)
		if cond, ok := bm.loading[canonicalID]; ok {
			for bm.loading[canonicalID] == cond {
				cond.Wait()
			}
			bm.mu.Unlock()
			continue // re-check fast path
		}

		// Reject new loads during drain mode (profiling, maintenance)
		if bm.IsDraining() {
			bm.mu.Unlock()
			return nil, fmt.Errorf("service is draining (profiling or maintenance in progress)")
		}

		// Register as loading BEFORE ensureCapacityLocked so duplicate
		// requests for this model wait on loadCond. This does NOT reserve
		// VRAM or a MaxModels slot: ensureCapacityLocked sets bm.reserved
		// only once this model starts evicting for itself or is admitted,
		// so requests that are merely queued never block each other.
		loadCond := sync.NewCond(&bm.mu)
		bm.loading[canonicalID] = loadCond
		deleteLoading := func() {
			delete(bm.loading, canonicalID)
			delete(bm.reserved, canonicalID)
			loadCond.Broadcast()
			bm.signalCapacityLocked()
		}

		// Wait for capacity: if we can't evict right now (all backends
		// in-flight), block on capCh until a request completes and frees
		// capacity. Already-loaded-model requests hit the fast path
		// above and never reach here.
		queueTimeout := time.Duration(bm.cfg.Server.QueueTimeoutSeconds) * time.Second
		deadline := time.Now().Add(queueTimeout)

		for {
			// Check queue depth limit
			currentDepth := atomic.LoadInt64(&bm.queueDepth)
			if int(currentDepth) >= bm.cfg.Server.QueueMaxDepth {
				deleteLoading()
				bm.mu.Unlock()
				return nil, fmt.Errorf("queue full (%d pending requests)", currentDepth)
			}

			err := bm.ensureCapacityLocked(mc)
			if err == nil {
				break // capacity available
			}

			if time.Now().After(deadline) {
				deleteLoading()
				bm.mu.Unlock()
				return nil, fmt.Errorf("queue timeout after %v waiting for capacity: %w", queueTimeout, err)
			}

			// Increment queue depth, snapshot channel, release lock, wait
			atomic.AddInt64(&bm.queueDepth, 1)
			capCh := bm.capCh
			// A backend leaving its settle window can make room (it becomes
			// evictable and its VRAM stops counting as pending), but nothing
			// signals capCh when that happens. Wake up then and re-check,
			// or a request arriving just after another model's load would
			// wait out the whole queue timeout.
			wake := deadline
			if s := bm.nextSettleLocked(); !s.IsZero() && s.Before(wake) {
				wake = s
			}
			bm.mu.Unlock()

			// Use a stoppable timer so woken waiters don't leak a timer
			// goroutine for the full queue timeout (default 600 s).
			t := time.NewTimer(time.Until(wake))
			select {
			case <-capCh:
				t.Stop()
			case <-t.C:
			}

			atomic.AddInt64(&bm.queueDepth, -1)
			bm.mu.Lock()

			// Re-check fast path: another goroutine may have loaded
			// this model while we were waiting for capacity.
			if b, ok := bm.backends[canonicalID]; ok {
				deleteLoading()
				b.InFlightAdd()
				bm.mu.Unlock()
				return b, nil
			}

			// Re-check drain mode after waking
			if bm.IsDraining() {
				deleteLoading()
				bm.mu.Unlock()
				return nil, fmt.Errorf("service is draining (profiling or maintenance in progress)")
			}
		}

		loadStart := time.Now()

		// Retry loop: if the backend fails to start (e.g. CUDA OOM because
		// VRAM estimates were stale or absent), evict an LRU backend
		// and retry, up to len(backends) times.
		var b *Backend
		var startErr error
		for attempt := 0; ; attempt++ {
			b, startErr = bm.startBackendLocked(mc)
			if startErr == nil {
				break
			}
			// If other backends are loaded, evict the LRU one and retry.
			// The error is likely VRAM-related; freeing space may fix it.
			if len(bm.backends) == 0 || attempt >= len(bm.backends) {
				deleteLoading()
				bm.mu.Unlock()
				return nil, startErr
			}
			bm.logger.Printf("load %s failed (attempt %d): %v — evicting LRU to retry",
				mc.ID, attempt+1, startErr)
			before := -1
			if stats, err := queryVRAM(bm.cfg.Backend.NvidiaSMI); err == nil {
				before = stats.Used
			}
			if err := bm.evictLRULocked(fmt.Sprintf("making room to retry failed load of %s", mc.ID)); err != nil {
				deleteLoading()
				bm.mu.Unlock()
				return nil, fmt.Errorf("%w (and no backends left to evict: %v)", startErr, err)
			}
			bm.waitVRAMReleaseLocked(before, nil)
		}
		bm.logger.Printf("%s ready in %.1fs", b.logPrefix, time.Since(loadStart).Seconds())

		deleteLoading()
		b.InFlightAdd() // protect against eviction until handleProxy's defer takes over
		bm.mu.Unlock()
		return b, nil
	}
}

// vramSettleWindow is how long after a backend passes its health check we
// keep counting its profiled VRAM as pending instead of trusting nvidia-smi
// to reflect it. llama-server commits its buffers in fits and starts (its
// memory-fitting pass allocates, frees, and reallocates during startup), so
// for a few seconds after the health endpoint responds, nvidia-smi can
// report several GB less than the backend will actually hold. Admitting
// another model inside that window overcommits the GPU, and the losing
// backend silently splits itself between GPU and CPU — an order of
// magnitude slower, with no error anywhere (observed 2026-11-13: lfm3
// admitted next to a just-healthy nemotron, dropped to 9.5 tok/s).
const vramSettleWindow = 10 * time.Second

// nextSettleLocked returns the earliest time a loaded backend leaves its
// vramSettleWindow, or the zero time if every backend has already settled.
// Caller must hold bm.mu.
func (bm *BackendManager) nextSettleLocked() time.Time {
	var next time.Time
	for _, b := range bm.backends {
		s := b.startedAt.Add(vramSettleWindow)
		if !s.After(time.Now()) {
			continue
		}
		if next.IsZero() || s.Before(next) {
			next = s
		}
	}
	return next
}

// ensureCapacityLocked checks model count limits and VRAM, evicting
// LRU models as needed. Caller must hold bm.mu.
//
// Reservations: bm.loading contains every request that is working on (or
// queued for) a load of a given model, but only models in bm.reserved count
// toward the MaxModels budget and the pending-VRAM total. A model becomes
// reserved the moment it evicts something on its own behalf (so a concurrent
// admission check cannot grab the VRAM during the unlocked eviction sleep) or
// is admitted; the reservation is dropped again if this function returns an
// error (the caller goes back to waiting) and by EnsureLoaded's deleteLoading
// once the load finishes. Merely queued requests hold no reservation.
//
// Counting queued requests as pending (the earlier behaviour) made two
// different models waiting behind a busy backend each treat the other as
// "about to consume VRAM". When the busy backend finished and was evicted,
// both reported "waiting for 1 loading model(s)", neither spawned, and
// nothing signalled capacity again: the GPU sat empty until queue timeout.
func (bm *BackendManager) ensureCapacityLocked(mc *ModelConfig) (err error) {
	evicted := false // the lock was released with the reservation held
	defer func() {
		if err != nil {
			delete(bm.reserved, mc.ID)
			if evicted {
				bm.signalCapacityLocked() // others may have been refused because of it
			}
		}
	}()

	// othersReserved counts reservations held by models other than mc that
	// are not yet in the backends map.
	othersReserved := func() int {
		n := 0
		for id := range bm.reserved {
			if id == mc.ID {
				continue
			}
			if _, up := bm.backends[id]; up {
				continue
			}
			n++
		}
		return n
	}

	// A backend that is still exiting holds its VRAM, and is in neither
	// the backends map nor any estimate. Wait for it: stopLocked signals
	// capacity once the process is gone.
	if bm.stopping > 0 {
		return fmt.Errorf("waiting for %d model(s) to finish unloading", bm.stopping)
	}

	// The limit for the model's own type comes first: if it is reached, a
	// model of that type has to go whatever else is loaded, and that often
	// frees the VRAM too. The other way round, loading a second chat model
	// could push out the speech models.
recheck:
	limits := bm.limitsLocked()
	typ := mc.ModelType()
	if limit := limits.PerType[typ]; limit > 0 {
		sameType := func(id string) bool {
			other := bm.cfg.FindModel(id)
			return other != nil && other.ModelType() == typ
		}
		count := 1
		for id := range bm.backends {
			if sameType(id) {
				count++
			}
		}
		for id := range bm.reserved {
			if _, up := bm.backends[id]; !up && id != mc.ID && sameType(id) {
				count++
			}
		}
		if count > limit {
			bm.reserved[mc.ID] = true
			reason := fmt.Sprintf("max_models_per_type (%s: %d) reached, making room for %s", typ, limit, mc.ID)
			before := -1
			victims := sameType
			if stats, err := queryVRAM(bm.cfg.Backend.NvidiaSMI); err == nil {
				before = stats.Used
				// With several models of the type, one on a GPU that is
				// short of memory makes room in both respects.
				short := vramShortGPUs(stats.withPending(bm.pendingVRAMPerGPU(mc.ID)), mc,
					bm.vramCache, bm.cfg.Backend.CommonArgs, bm.cfg.Backend.VRAMHeadroom)
				if len(short) > 0 {
					onShortGPU := bm.sharesGPU(short)
					victims = func(id string) bool { return sameType(id) && onShortGPU(id) }
				}
			}
			if bm.evictLRUOfLocked(victims, reason) != nil {
				if err := bm.evictLRUOfLocked(sameType, reason); err != nil {
					return fmt.Errorf("cannot make room for %s: %w", mc.ID, err)
				}
			}
			evicted = true
			// Without this the check below could still see the old model's
			// VRAM and evict another one for it.
			bm.waitVRAMReleaseLocked(before, func(now *VRAMStats) bool {
				return vramFitsPerGPU(now.withPending(bm.pendingVRAMPerGPU(mc.ID)), mc,
					bm.vramCache, bm.cfg.Backend.CommonArgs, bm.cfg.Backend.VRAMHeadroom)
			})
			goto recheck // the lock was released
		}
	}

	// VRAM comes before the total count: making room for a model often
	// frees a slot as well, and the other way round the slot could be taken
	// from a model on another GPU for nothing.
	// 1. VRAM limit: evict LRU until estimated VRAM fits on each target GPU.
	// Only backends on a GPU that is short of memory are evicted.
	// Account for VRAM that will be consumed by models that have been
	// admitted but haven't hit nvidia-smi yet.
	needed := vramEstimate(bm.vramCache, mc, bm.cfg.Backend.CommonArgs)
	if needed > 0 {
		for {
			// Recompute pending each iteration: reservations change while
			// the lock is released during the eviction sleep below, and
			// backends cross the settle window as time passes.
			pendingPerGPU := bm.pendingVRAMPerGPU(mc.ID)

			raw, qerr := queryVRAM(bm.cfg.Backend.NvidiaSMI)
			if qerr != nil {
				break // can't query VRAM, proceed optimistically
			}
			// Adjust free VRAM by subtracting pending loads
			stats := raw.withPending(pendingPerGPU)
			headroom := bm.cfg.Backend.VRAMHeadroom
			if vramFitsPerGPU(stats, mc, bm.vramCache, bm.cfg.Backend.CommonArgs, headroom) {
				break
			}
			onShortGPU := bm.sharesGPU(vramShortGPUs(stats, mc, bm.vramCache, bm.cfg.Backend.CommonArgs, headroom))
			if !bm.anyBackend(onShortGPU) {
				// Nothing left to evict. If another model holds a
				// reservation, its VRAM isn't reflected in nvidia-smi yet:
				// wait for it (it will signal capacity when its load
				// completes). Otherwise there's nothing to wait for; break
				// and try loading anyway.
				if n := othersReserved(); n > 0 {
					return fmt.Errorf("waiting for %d loading model(s) to free VRAM", n)
				}
				if bm.stopping > 0 {
					return fmt.Errorf("waiting for %d model(s) to finish unloading", bm.stopping)
				}
				break
			}
			// Reserve before evicting: the lock is released while the
			// evicted backend exits, and a concurrent admission check
			// must see that the VRAM we are freeing is spoken for.
			bm.reserved[mc.ID] = true
			reason := fmt.Sprintf("not enough VRAM for %s (needs ~%d MB; free %s)",
				mc.ID, needed, formatFreePerGPU(stats))
			if err := bm.evictLRUOfLocked(onShortGPU, reason); err != nil {
				return err
			}
			evicted = true
			bm.waitVRAMReleaseLocked(raw.Used, func(now *VRAMStats) bool {
				return vramFitsPerGPU(now.withPending(bm.pendingVRAMPerGPU(mc.ID)), mc,
					bm.vramCache, bm.cfg.Backend.CommonArgs, headroom)
			})
		}
	}

	// 2. Count limit: evict if loaded + reserved + this model would exceed MaxModels.
	if len(bm.backends)+othersReserved()+1 > limits.MaxModels {
		bm.reserved[mc.ID] = true
		reason := fmt.Sprintf("max_models (%d) reached, making room for %s",
			limits.MaxModels, mc.ID)
		if err := bm.evictLRULocked(reason); err != nil {
			return fmt.Errorf("cannot make room for %s: %w", mc.ID, err)
		}
		evicted = true
		goto recheck // the lock was released: the VRAM picture may have changed
	}

	bm.reserved[mc.ID] = true
	return nil
}

// sharesGPU returns a filter for the backends that use any of the given GPUs
// (nvidia-smi indices): those it names, else those it was measured on. It
// accepts every backend if gpus is nil, and any backend whose GPUs are not
// known. Caller must hold bm.mu.
func (bm *BackendManager) sharesGPU(gpus []int) func(id string) bool {
	return func(id string) bool {
		mc := bm.cfg.FindModel(id)
		if gpus == nil || mc == nil {
			return true
		}
		if len(mc.Devices) == 0 {
			perGPU := vramEstimatePerGPU(bm.vramCache, mc, bm.cfg.Backend.CommonArgs)
			return perGPU == nil || placedByServer(mc, perGPU) ||
				slices.ContainsFunc(gpus, func(i int) bool { return i < len(perGPU) && perGPU[i] > 0 })
		}
		for _, dev := range mc.Devices {
			if i := deviceNameToIndex(dev); i < 0 || slices.Contains(gpus, i) {
				return true
			}
		}
		return false
	}
}

// anyBackend reports whether a loaded backend passes the filter. Caller must
// hold bm.mu.
func (bm *BackendManager) anyBackend(filter func(id string) bool) bool {
	for id := range bm.backends {
		if filter(id) {
			return true
		}
	}
	return false
}

// waitVRAMReleaseLocked gives the driver up to a second to return the VRAM
// of a backend that has just exited. It normally has by the time the process
// is reaped, so this returns as soon as enough reports true, or once usage
// has dropped below before (the MB in use ahead of the eviction, -1 if
// unknown) and stopped changing. enough may be nil.
// Caller must hold bm.mu, which is released between checks; enough is called
// with it held.
func (bm *BackendManager) waitVRAMReleaseLocked(before int, enough func(*VRAMStats) bool) {
	const (
		interval    = 50 * time.Millisecond
		stableAfter = 4 // consecutive identical readings
	)
	deadline := time.Now().Add(time.Second)
	last, same := -1, 0
	for time.Now().Before(deadline) {
		bm.mu.Unlock()
		stats, err := queryVRAM(bm.cfg.Backend.NvidiaSMI)
		if err != nil {
			time.Sleep(time.Until(deadline)) // blind: wait the full second
			bm.mu.Lock()
			return
		}
		bm.mu.Lock()
		if enough != nil && enough(stats) {
			return
		}
		if stats.Used >= before {
			// Nothing released yet: a steady reading means nothing.
		} else if stats.Used == last {
			if same++; same >= stableAfter {
				return
			}
		} else {
			last, same = stats.Used, 1
		}
		bm.mu.Unlock()
		time.Sleep(interval)
		bm.mu.Lock()
	}
}

// pendingVRAMPerGPU estimates the per-GPU VRAM (MB) that is spoken for but
// not yet reliably visible to nvidia-smi: models that hold a reservation and
// have not spawned yet, plus backends that became healthy within
// vramSettleWindow (llama-server may still be committing buffers). Returns
// nil when nothing is pending. Caller must hold bm.mu.
func (bm *BackendManager) pendingVRAMPerGPU(excludeID string) []int {
	var pending []int

	// add folds one model's profiled VRAM into pending, falling back to the
	// aggregate estimate on GPU 0 when no per-GPU breakdown is cached.
	add := func(id string) {
		lmc := bm.cfg.FindModel(id)
		if lmc == nil {
			return
		}
		pg := vramEstimatePerGPU(bm.vramCache, lmc, bm.cfg.Backend.CommonArgs)
		if pg == nil {
			// No per-GPU data; use aggregate as fallback
			if agg := vramEstimate(bm.vramCache, lmc, bm.cfg.Backend.CommonArgs); agg > 0 {
				for len(pending) < 1 {
					pending = append(pending, 0)
				}
				pending[0] += agg
			}
			return
		}
		for len(pending) < len(pg) {
			pending = append(pending, 0)
		}
		for i, v := range pg {
			pending[i] += v
		}
	}

	// Reserved models that are not running yet: nvidia-smi cannot see them.
	for id := range bm.reserved {
		if id == excludeID {
			continue // skip ourselves; we're checking if WE fit
		}
		if _, up := bm.backends[id]; up {
			continue // already in the map (young ones handled below)
		}
		add(id)
	}

	// Recently started backends: in the map, but their buffers may not be
	// visible to nvidia-smi yet (see vramSettleWindow).
	for id, b := range bm.backends {
		if id == excludeID {
			continue
		}
		if time.Since(b.startedAt) < vramSettleWindow {
			add(id)
		}
	}
	return pending
}

// evictLRULocked unloads the least-recently-used backend that has no
// active requests, logging reason. If all backends are busy, returns an
// error. Caller must hold bm.mu.
func (bm *BackendManager) evictLRULocked(reason string) error {
	return bm.evictLRUOfLocked(func(string) bool { return true }, reason)
}

// evictLRUOfLocked is evictLRULocked limited to the backends that pass
// filter. Caller must hold bm.mu.
func (bm *BackendManager) evictLRUOfLocked(filter func(id string) bool, reason string) error {
	var oldestID string
	var oldestTime time.Time

	for id, b := range bm.backends {
		if b.InFlight() == 0 && filter(id) {
			// A freshly started backend is about to serve the request that
			// triggered its load; evicting it would yank the model out from
			// under that caller. Once its VRAM has settled it is fair game.
			if time.Since(b.startedAt) < vramSettleWindow {
				continue
			}
			lastReq := b.lastRequest()
			if oldestID == "" || lastReq.Before(oldestTime) {
				oldestID = id
				oldestTime = lastReq
			}
		}
	}

	if oldestID == "" {
		return fmt.Errorf("no evictable backends (all have active requests)")
	}

	bm.stopLocked(oldestID, bm.backends[oldestID],
		fmt.Sprintf("evicted as least recently used (last request %s ago): %s",
			time.Since(oldestTime).Round(time.Second), reason))
	return nil
}

// startBackendLocked spawns a new backend process for the model.
// Health-check polling and auto-profiling are done without holding the
// lock so that requests for other models are not blocked. The backend is
// added to the map only after health check passes.
// Caller must hold bm.mu, which is released and re-acquired internally.
func (bm *BackendManager) startBackendLocked(mc *ModelConfig) (*Backend, error) {
	port, err := bm.portAlloc.alloc()
	if err != nil {
		return nil, err
	}

	binPath, err := mc.ResolveBinary(&bm.cfg.Backend)
	if err != nil {
		bm.portAlloc.release(port)
		return nil, fmt.Errorf("backend binary: %w", err)
	}

	args := mc.BuildArgs(bm.cfg.Backend.CommonArgs, port)

	// Give the backend an API key so that only the proxy can drive it.
	// Without this, any local process could talk to the backend's
	// loopback port directly, bypassing the proxy's model routing and
	// VRAM admission control.
	//
	// The engine names the environment variable its server reads the key
	// from; servers without one are started unauthenticated.
	keyEnv := mc.engine().APIKeyEnv(mc)
	backendKey := ""
	if keyEnv != "" {
		backendKey = bm.backendKey
	}

	cmd := exec.Command(binPath, args...)
	cmd.Env = mc.BuildModelEnv(&bm.cfg.Backend)
	if keyEnv != "" {
		// Always set the variable explicitly, even when empty: an
		// inherited value would otherwise give the backend a key the
		// proxy does not know, and every request would be rejected.
		cmd.Env = setEnv(cmd.Env, keyEnv, backendKey)
	}

	if wd := expand(bm.cfg.Backend.Workdir); wd != "" {
		if abs, err := filepath.Abs(wd); err == nil {
			cmd.Dir = abs
		}
	}

	// Capture stdout+stderr for prefix logging
	pr, pw := io.Pipe()
	cmd.Stdout = pw
	cmd.Stderr = pw

	b := &Backend{
		ID:        mc.ID,
		Port:      port,
		cmd:       cmd,
		logPrefix: fmt.Sprintf("[%s]", mc.ID),
		doneCh:    make(chan struct{}),
		apiKey:    backendKey,
	}
	b.setLastRequest(time.Now())

	// If this model's VRAM use has never been measured with this config,
	// measure it around this load. That needs a baseline from before the
	// process exists, and no other model coming or going meanwhile. One
	// that is still loading is not in bm.backends but holds a reservation.
	othersLoading := false
	for id := range bm.reserved {
		othersLoading = othersLoading || id != mc.ID
	}
	bm.starts++
	profileSeq := bm.starts
	var baseline *VRAMStats
	snap := mc.Snapshot(bm.cfg.Backend.CommonArgs)
	entry, wasCached := bm.vramCache[mc.ID]
	if !bm.skipAutoProfile.Load() && len(bm.backends) == 0 && !othersLoading && bm.stopping == 0 &&
		!(wasCached && entry.Config.Equal(snap)) {
		baseline, _ = queryVRAM(bm.cfg.Backend.NvidiaSMI)
	}

	// Start the process
	if err := cmd.Start(); err != nil {
		bm.portAlloc.release(port)
		pr.Close()
		pw.Close()
		return nil, fmt.Errorf("failed to start %s: %w", mc.ID, err)
	}

	// Pipe stdout/stderr to our logger with prefix
	go bm.logPipe(pr, b.logPrefix)

	// Wait for process exit in background, then reap zombie if crashed
	go func() {
		if err := cmd.Wait(); err != nil {
			bm.logger.Printf("%s process exited: %v", b.logPrefix, err)
		}
		pw.Close()
		close(b.doneCh)

		// Reaper: if the backend is still in the map (not being actively
		// stopped), it crashed unexpectedly. Remove it so future requests
		// trigger a fresh load instead of proxying to a dead process.
		bm.mu.Lock()
		if _, ok := bm.backends[mc.ID]; ok && bm.backends[mc.ID] == b {
			delete(bm.backends, mc.ID)
			bm.portAlloc.release(b.Port)
			bm.signalCapacityLocked()
			bm.logger.Printf("%s removed dead backend (unexpected exit)", b.logPrefix)
		}
		bm.mu.Unlock()
	}()

	// --- Health check: release lock during polling (CONC-1 fix) ---
	timeout := time.Duration(bm.cfg.Server.HealthTimeoutSeconds) * time.Second
	bm.mu.Unlock()

	err = bm.waitHealth(b.doneCh, bm.shutdownCh, port, mc.HealthEndpoint(), timeout, backendKey)

	bm.mu.Lock()

	if err == nil {
		// Both may have happened since the last check: the reaper has then
		// already run, and Stop has already emptied the map.
		select {
		case <-b.doneCh:
			err = fmt.Errorf("process exited during startup")
		case <-bm.shutdownCh:
			err = fmt.Errorf("shutdown requested")
		default:
		}
	}
	if err != nil {
		bm.stopLocked(mc.ID, b, fmt.Sprintf("health check failed: %v", err))
		return nil, fmt.Errorf("health check failed for %s: %w", mc.ID, err)
	}

	// Add to map only after health check passes
	b.startedAt = time.Now()
	bm.backends[mc.ID] = b

	if baseline != nil {
		go bm.autoProfile(mc, b, snap, baseline, profileSeq, wasCached)
	}

	return b, nil
}

// autoProfile measures the VRAM of a backend that has just become healthy and
// caches it. It runs beside the backend's first requests rather than before
// them: llama-server allocates everything at load, so they do not disturb the
// figure. baseline was read just before the process was spawned, when no other
// backend was running; seq is bm.starts at that moment. The measurement is
// dropped if any other backend was started or this one stopped meanwhile.
func (bm *BackendManager) autoProfile(mc *ModelConfig, b *Backend, snap ModelConfigSnapshot, baseline *VRAMStats, seq int, wasStale bool) {
	select {
	case <-time.After(3 * time.Second): // let the buffers settle
	case <-bm.shutdownCh:
		return
	case <-b.doneCh:
		return
	}
	after, err := queryVRAM(bm.cfg.Backend.NvidiaSMI)
	if err != nil {
		return
	}
	used := after.Used - baseline.Used
	if verr := validateVRAMMeasurement(mc, used); verr != nil {
		bm.logger.Printf("%s VRAM measurement rejected: %v (not caching)", b.logPrefix, verr)
		return
	}

	bm.mu.Lock()
	defer bm.mu.Unlock()
	if bm.starts != seq || bm.backends[mc.ID] != b {
		return
	}
	bm.vramCache[mc.ID] = CacheEntry{Vram: used, GPUVRAM: computePerGPUDelta(baseline, after), Config: snap}
	verb := "profiled"
	if wasStale {
		verb = "re-profiled (config changed)"
	}
	if err := SaveVRAMCache(bm.vramCacheP, bm.vramCache); err != nil {
		bm.logger.Printf("%s VRAM %s: %d MB (auto) — cache save failed: %v", b.logPrefix, verb, used, err)
		return
	}
	bm.logger.Printf("%s VRAM %s: %d MB (auto)", b.logPrefix, verb, used)
}

// interrupt asks the backend process to exit. Only the first call has an
// effect: llama-server treats a second SIGINT as "terminate immediately".
func (b *Backend) interrupt() {
	b.intOnce.Do(func() {
		if b.cmd != nil && b.cmd.Process != nil {
			_ = b.cmd.Process.Signal(os.Interrupt)
		}
	})
}

// stopGrace is how long a backend may take to exit before it is killed. A
// model that runs in a container must get to exit by itself: killing the
// podman client leaves the container behind, still holding its VRAM. QEngine
// took 5.4 s when interrupted during its load.
const stopGrace = 20 * time.Second

// stopLocked kills a backend process and removes it from the map,
// logging reason so the journal shows why each model was unloaded.
//
// Caller must hold bm.mu. It is released while the process exits, which takes
// several seconds for a large model, so that requests for other models go on
// being served. The backend leaves the map first, so nothing can pick it up
// meanwhile, and bm.stopping tells admission that its VRAM is still in use.
func (bm *BackendManager) stopLocked(id string, b *Backend, reason string) {
	if b == nil {
		return
	}
	bm.logger.Printf("[%s] unloading: %s", id, reason)
	if bm.backends[id] == b {
		delete(bm.backends, id)
	}
	if b.cmd != nil && b.cmd.Process != nil {
		bm.stopping++
		bm.mu.Unlock()
		b.interrupt()
		select {
		case <-b.doneCh:
		case <-time.After(stopGrace):
			_ = b.cmd.Process.Kill()
			// The VRAM is only free once the process is gone. Bounded,
			// because a surviving grandchild can hold the output pipe open.
			select {
			case <-b.doneCh:
			case <-time.After(2 * time.Second):
			}
		}
		bm.mu.Lock()
		bm.stopping--
		bm.stops++
	}
	bm.portAlloc.release(b.Port)
	bm.signalCapacityLocked()
}

// StopModel unloads a specific model by ID. Resolves the canonical ID
// from any accepted name (id or display name). When force is false,
// returns an error if the backend has active in-flight requests.
// When force is true, kills the backend regardless of active requests.
// reason is logged with the unload.
func (bm *BackendManager) StopModel(id string, force bool, reason string) error {
	mc := bm.cfg.FindModel(id)
	if mc == nil {
		return fmt.Errorf("unknown model: %s", id)
	}
	canonicalID := mc.ID

	bm.mu.Lock()
	defer bm.mu.Unlock()
	b, ok := bm.backends[canonicalID]
	if !ok {
		return fmt.Errorf("model %s is not loaded", id)
	}
	if !force && b.InFlight() > 0 {
		return fmt.Errorf("model %s has %d active request(s), cannot unload", id, b.InFlight())
	}
	bm.stopLocked(canonicalID, b, reason)
	return nil
}

// IsLoaded checks whether a model is currently loaded, resolving the
// canonical ID from any accepted name.
func (bm *BackendManager) IsLoaded(id string) bool {
	mc := bm.cfg.FindModel(id)
	if mc == nil {
		return false
	}
	bm.mu.RLock()
	defer bm.mu.RUnlock()
	_, ok := bm.backends[mc.ID]
	return ok
}

// ── Health check ─────────────────────────────

// healthPollInterval is how often a starting backend is checked. The first
// request waits for this on top of the load itself, so it is kept short.
const healthPollInterval = 200 * time.Millisecond

// waitHealth polls the backend's health endpoint until it responds 200,
// the timeout expires, or shutdownCh is closed. Does not require bm.mu.
//
// When the backend requires an API key, the key is sent: llama-server
// exempts /health from key validation, but a custom health_path may not
// be exempt, and the check must work either way.
func (bm *BackendManager) waitHealth(doneCh, shutdownCh chan struct{}, port int, healthPath string, timeout time.Duration, apiKey string) error {
	url := fmt.Sprintf("http://127.0.0.1:%d%s", port, healthPath)
	client := &http.Client{Timeout: 5 * time.Second}
	deadline := time.Now().Add(timeout)

	for time.Now().Before(deadline) {
		select {
		case <-doneCh:
			return fmt.Errorf("process exited during startup")
		case <-shutdownCh:
			return fmt.Errorf("shutdown requested")
		default:
		}

		req, err := http.NewRequest("GET", url, nil)
		if err != nil {
			return fmt.Errorf("invalid health URL %q: %w", url, err)
		}
		if apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+apiKey)
		}
		resp, err := client.Do(req)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				return nil
			}
		}
		select {
		case <-doneCh:
			return fmt.Errorf("process exited during startup")
		case <-shutdownCh:
			return fmt.Errorf("shutdown requested")
		case <-time.After(healthPollInterval):
		}
	}
	return fmt.Errorf("timeout after %v", timeout)
}

// ── Idle sweeper ─────────────────────────────

func (bm *BackendManager) idleSweeper() {
	interval := time.Duration(bm.cfg.Server.SweepIntervalSeconds) * time.Second
	idleLimit := time.Duration(bm.cfg.Server.IdleTimeoutMinutes) * time.Minute
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			bm.sweepIdle(idleLimit)
		case <-bm.sweeperStop:
			return
		}
	}
}

func (bm *BackendManager) sweepIdle(idleLimit time.Duration) {
	if bm.IsDraining() {
		return
	}
	bm.mu.Lock()
	defer bm.mu.Unlock()

	now := time.Now()
	for id, b := range bm.backends {
		if b.InFlight() == 0 {
			if idle := now.Sub(b.lastRequest()); idle > idleLimit {
				bm.stopLocked(id, b, fmt.Sprintf("idle for %s (idle_timeout_minutes = %d)",
					idle.Round(time.Second), bm.cfg.Server.IdleTimeoutMinutes))
			}
		}
	}
}

// ── Backend accessors ────────────────────────

// LoadedBackends returns the running backends in no particular order.
func (bm *BackendManager) LoadedBackends() []*Backend {
	bm.mu.RLock()
	defer bm.mu.RUnlock()
	list := make([]*Backend, 0, len(bm.backends))
	for _, b := range bm.backends {
		list = append(list, b)
	}
	return list
}

// LoadedModelsSet returns a set of loaded model IDs for fast lookup.
func (bm *BackendManager) LoadedModelsSet() map[string]bool {
	bm.mu.RLock()
	defer bm.mu.RUnlock()
	set := make(map[string]bool, len(bm.backends))
	for id := range bm.backends {
		set[id] = true
	}
	return set
}

// BaseURL returns the backend's base URL for proxying.
func (b *Backend) BaseURL() string {
	return fmt.Sprintf("http://127.0.0.1:%d", b.Port)
}

// ── Backend: last-request tracking ───────────

func (b *Backend) lastRequest() time.Time {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.lastReq
}

func (b *Backend) setLastRequest(t time.Time) {
	b.mu.Lock()
	b.lastReq = t
	b.mu.Unlock()
}

func (b *Backend) Touch() {
	b.setLastRequest(time.Now())
}

// ── Logging helpers ──────────────────────────

func (bm *BackendManager) logPipe(r io.ReadCloser, prefix string) {
	defer r.Close()
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 1024*1024), 1024*1024)
	for scanner.Scan() {
		bm.logger.Printf("%s %s", prefix, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		bm.logger.Printf("%s log reader error: %v", prefix, err)
	}
}

// formatFreePerGPU renders per-GPU free VRAM for log messages, e.g.
// "GPU0 812 MB, GPU1 5120 MB". Free values include pending-load adjustments.
func formatFreePerGPU(stats *VRAMStats) string {
	if stats == nil || len(stats.GPUs) == 0 {
		return "unknown"
	}
	parts := make([]string, len(stats.GPUs))
	for i, g := range stats.GPUs {
		parts[i] = fmt.Sprintf("GPU%d %d MB", i, g.Free)
	}
	return strings.Join(parts, ", ")
}
