# AGENTS.md

> **⚠ Project-specific configuration.** The runtime `config/config.yaml` (gitignored) contains machine-specific paths, GPU topology, and bind addresses. Do not assume any example values — always review `config/config.yaml` for your own deployment.

Guidance for AI coding agents working in the `llama-switch` codebase.

## What this project is

`llama-switch` is a **GPU model multiplexer for `llama-server`** (from llama.cpp). It is an HTTP reverse proxy that presents a single OpenAI-compatible endpoint and transparently loads/unloads different GGUF models on one or more GPUs behind the scenes. It was written to replace a shell script (`llama-server.sh`) that ran a single fixed model — now many models can coexist and be switched on demand within VRAM and concurrency limits.

Key idea: a client sends `POST /v1/chat/completions` with `{"model": "my-model", ...}`. The proxy parses the `model` field, ensures that model's `llama-server` backend is running (spawning it if needed, evicting least-recently-used models to make room), and forwards the request — including SSE streaming — to that backend on a dynamically-allocated loopback port.

It is a **single-binary Go program** with no subpackages and one third-party dependency (`gopkg.in/yaml.v3`). Target environment is NVIDIA CUDA multi-GPU Linux (it shells out to `nvidia-smi` for VRAM accounting).

## Repository layout

The repo is split into `src/`, `config/` and `bin/`, plus a `tools/ctxtest/` test harness and module/docs files at the root. All Go code is one `package main` in `src/` (no subpackages or internal packages).

| Path | Responsibility |
|------|----------------|
| `src/main.go` | CLI entry point (`serve`, `profile`, `models`, `status`, `help`), usage text, graceful shutdown, VRAM profiling loop. `profileSingle` returns `(int, []int, error)` — total VRAM and per-GPU slice. |
| `src/config.go` | YAML config types (`Config`, `ServerConfig`, `BackendConfig`, `ModelConfig`), loading, defaults, `~`/`$VAR` path expansion, env building; raw `args`, binary and health-path resolution. |
| `src/engine.go` | `Engine` interface, engine registry and selection, `genericEngine` (see [Engines](#engines)). |
| `src/engine_llama.go` | `llamaServerEngine`: everything specific to llama-server (flag building, path/API-key/VRAM rules, prompt progress). |
| `src/engine_qengine.go` | `qengineEngine`: QEngine started through raw `args`; turns its first keep-alive comment into an opening chunk. |
| `src/engine_audiocpp.go` | `audioCppEngine`: speech-to-text and text-to-speech on audio.cpp; audio format conversion with ffmpeg (see [Speech models](#speech-models)). |
| `src/speechtext.go` | `speakable`: rewrites text before it is spoken (Markdown, citations, Indian money, numbers and dates, emoji). `emoji_en.tsv` holds the emoji names (from Unicode CLDR). |
| `src/backend.go` | `Backend` (one backend server process) and `BackendManager` (lifecycle, port allocation, health checks, LRU eviction, idle sweeper). Core of the system. |
| `src/promptprogress.go` | Prompt-progress keepalive: adds `return_progress` to streamed chat requests and rewrites llama-server's progress chunks (see [Prompt-progress keepalive](#prompt-progress-keepalive)). |
| `src/proxy.go` | `ProxyServer` — the client-facing HTTP server. Routing, model extraction from request body, streaming/non-streaming forwarding, hop-by-hop header stripping. Also contains the model handler hook (`forwardWithHandler`) and `forceNonStream` helper for models that need response post-processing. |
| `src/chandra_handler.go` | **Model handler module** for Chandra 2 OCR. Implements the `ModelHandler` interface: intercepts backend responses, extracts HTML from `content`/`reasoning_content`, converts to markdown, fixes Devanagari conjunct errors, strips chain-of-thought. Self-contained — can be removed cleanly (see [Model handlers](#model-handlers)). |
| `src/limits.go` | How many models may be loaded at once, in total and per model type: `Limits`, `LimitsChange`, `SetLimits` and the line-wise edit of `config.yaml` (`editLimits`, `setServerKey`) that keeps its comments and layout. |
| `src/state.go` | `GET /admin/state` and `PUT /admin/limits`: the live state a front end (sai-portal) routes and draws from (`GatewayState`, `configHash`). |
| `src/vram.go` | `nvidia-smi` VRAM querying, `VRAMCache` JSON sidecar load/save, per-GPU VRAM estimation and admission control (`vramFitsPerGPU`, `vramEstimatePerGPU`, `computePerGPUDelta`, `deviceNameToIndex`, `modelFileSizeMB`, `validateVRAMMeasurement`). |
| `src/jsonscan.go` | `scanRequest`: one fast pass over a request body for `model`, `stream` and `return_progress`; falls back to `encoding/json` on any doubt. Fuzzed against it by `FuzzScanRequest`. |
| `src/logger.go` | `CondLogger` — thin `Printf` wrapper over stdout. |
| `src/*_test.go` | Unit and integration tests (kept alongside source in `package main`; 4 of 5 reference unexported symbols, so they cannot move to a separate dir without exporting those symbols). Run with `go test ./...`. |
| `config/config.yaml` | **Runtime config (gitignored).** The actual models, paths, GPU topology, and server settings for this deployment. Edit carefully; it is the single source of truth. |
| `config/config.example.yaml` | Configuration template (tracked). |
| `config/vram-cache.json` | Generated by `llama-switch profile` (gitignored). Model ID → measured VRAM in MB, including per-GPU breakdown (`gpu_vram` field). Written next to the config file. Regeneratable; safe to delete. |
| `config/llama-switch.service` | systemd user unit for running `serve` as a service. |
| `config/qengine-update.service`, `.timer` | systemd user units for the daily QEngine update (copied to `~/.config/systemd/user/`). |
| `tools/qengine-update.py` | Updates the QEngine container images when no QEngine model is in use (see [QEngine models](#qengine-models)). |
| `go.mod` / `go.sum` | Module `llama-switch`, Go 1.26, single dependency. Stay at repo root so the module root is the repo root. |
| `bin/llama-switch` | Compiled binary (gitignored). Rebuild with `go build -o bin/llama-switch ./src`. |
| `tools/ctxtest/` | Model test harness (Python/bash, not part of the Go build): launch a model from `config.yaml` with overrides, measure speed, long-context VRAM headroom and recall, OCR accuracy, run the legal quiz and perplexity. See its `README.md`. Scratch output goes to `tools/ctxtest/work/` (gitignored); test results go to `tools/ctxtest/results/` (also gitignored because the repo is public, but permanent: never clear it). |

## Architecture & request flow

```
Client ──HTTP──▶ ProxyServer (:8080)
                   │
                   ├─ GET  /                → health
                   ├─ GET  /v1/models       → OpenAI model list (status, context_length, input_modalities)
                   ├─ GET  /models          → llama.cpp router model list (with status)
                   ├─ POST /models/load     → explicitly load a model {"model":"id"}
                   ├─ POST /models/unload   → explicitly unload {"model":"id"} (Open WebUI "Eject")
                   ├─ GET  /admin/state     → limits, GPUs, every model with type, VRAM need and status
                   ├─ PUT  /admin/limits    → change the load limits, also in config.yaml
                   ├─ GET  /v1/loaded       → loaded models only, with engine, in_flight, idle_seconds
                   ├─ POST /admin/profile   → profile VRAM via running service (SSE stream)
                   └─ everything else       → handleProxy
                                            │
                    parse "model" from JSON body
                                            ▼
                   BackendManager.EnsureLoaded(modelID)
                     ├─ already loaded? → reuse
                     ├─ else: ensureCapacityLocked
                     │    ├─ enforce MaxModels (evict LRU)
                     │    └─ enforce per-GPU VRAM + backend.vram_headroom (evict LRU on that GPU)
                     ├─ startBackendLocked: alloc port, spawn backend,
                     │    wait for health 200 (HealthTimeoutSeconds)
                     └─ return *Backend
                                            ▼
                   NewModelHandler(modelID) registered?
                     ├─ yes → forwardWithHandler: force non-streaming,
                     │        fetch response, ProcessResponse(), return JSON
                     └─ no  → forward(): proxy to 127.0.0.1:<port>,
                              stream response back if "stream":true
```

- Each loaded model = one `llama-server` (or custom binary) child process on its own port from `backend_port_start`–`backend_port_end`.
- Backends are addressed only on loopback (`127.0.0.1`); the public listener binds to the configured `host` (set in `config.yaml`).
- The idle sweeper goroutine (`idleSweeper`) unloads any backend untouched for `idle_timeout_minutes`, polled every `sweep_interval_seconds`.

## Engines

An engine is the kind of server a model runs on. Everything specific to one server program sits behind the `Engine` interface in `src/engine.go`; `backend.go`, `proxy.go` and `vram.go` must not test for a particular engine.

| Engine | Selected when | Behaviour |
|--------|---------------|-----------|
| `llama-server` | default | Builds llama-server flags from the model fields and `backend.common_args`, passes the backend key in `LLAMA_API_KEY`, checks measured VRAM against the `.gguf` size, adds the prompt-progress keepalive |
| `generic` | the model has raw `args` | Runs `args` as given; no backend API key, no request changes |
| `qengine` | `engine: qengine` | [QEngine](https://github.com/bpx03/QEngine); needs `binary` and raw `args` (a `podman run` line, see [QEngine models](#qengine-models)). Like `generic`, plus the keepalive rewrite |
| `audiocpp` | `engine: audiocpp` | Unsloth's build of [audio.cpp](https://github.com/0xShug0/audio.cpp); needs `binary` and raw `args`. Adapts OpenAI audio requests to what the server accepts (see [Speech models](#speech-models)) |

A model's optional `engine` field overrides the choice. Two cases where that matters:

- **Own `binary`, no `engine`, no `args`:** it gets llama-server flags and prompt progress, but not the API key, the path requirement or the file-size check, because the binary might not really be llama-server. `engine: llama-server` turns those on.
- **Raw `args` that do run llama-server:** `engine: llama-server` turns on the API key and prompt progress; `args` are still used verbatim.

`engine` is part of the VRAM cache snapshot, so setting it on a profiled model makes its cached measurement stale.

**To add an engine:** create `src/engine_<name>.go` with a type that embeds `genericEngine`, override what differs (`Name`, `ValidateModel`, `DefaultBinary`, `BuildArgs`, `DefaultHealthPath`, `APIKeyEnv`, `MinVRAMMB`, `PrepareRequest`), and register it in `engines`. An engine that must change more than a JSON body (multipart uploads, the whole response) also implements the optional `RequestAdapter`. `TestThirdEngineEndToEnd` in `src/engine_test.go` is a small working example. Points to know:

- `backend.common_args` are llama-server flags in practice; `BuildArgs` receives them and may ignore them. `backend.env` still applies to every model.
- A server that checks the request's `model` value (vLLM does) needs `PrepareRequest` to rewrite it, since clients may send the model's id or its name in any case.
- Forwarded paths are one global allow-list (`defaultForwardPaths` in `src/security.go`), not per engine.
- GPU accounting is NVIDIA only (`nvidia-smi`, `CUDA<n>` device names).

## Per-model runtime override

Models can use a different binary than `backend.binary`, with their own arguments, environment, and health endpoint. This allows running non-llama-server backends (e.g. vLLM, Python servers) alongside regular GGUF models. Set these optional fields in a model's config:

| Field | Purpose | Default |
|-------|---------|---------|
| `engine` | Kind of server (see [Engines](#engines)) | `generic` if `args` is set, else `llama-server` |
| `binary` | Per-model binary path (overrides `backend.binary`) | `backend.binary` |
| `args` | Raw args list with `{port}` placeholder, bypasses llama-server flag construction | `BuildArgs()` output |
| `health_path` | Custom health check endpoint | `/health` |
| `env` | Per-model env vars, merged on top of `backend.env` | `backend.env` only |

When `args` is set, `BuildArgs()` uses the raw list directly (with `{port}` replaced by the dynamically assigned port) — no `-m`/`--mmproj`/`-c` flags are generated. When `binary` is set, it's resolved via PATH lookup. The rest of llama-switch (VRAM management, LRU eviction, idle sweeping, proxy forwarding) works unchanged because it's all process-and-HTTP-based.

## Model handlers

A model handler is a Go type implementing the `ModelHandler` interface (`MatchesModel`, `ProcessResponse`). When a request targets a model with a registered handler, `handleProxy` routes through `forwardWithHandler` instead of `forward`: the response is read in full, post-processed by the handler, and returned as a single JSON response. Streaming requests are forced to non-streaming (the handler needs the complete output).

Handlers are registered in `NewModelHandler()` in `src/chandra_handler.go`. To add a new handler: implement the interface in a new file under `src/`, add a registration line. To remove a handler: delete its file and the registration line. The generic infrastructure (`ModelHandler` interface, `forwardWithHandler`, `forceNonStream`) stays in `src/proxy.go` and can be reused by future handlers.

### Chandra 2 OCR handler

The Chandra handler (`src/chandra_handler.go`) post-processes responses from the Chandra 2 OCR model (a Qwen3.5-based VLM):

1. **Extracts HTML from the correct field** — checks `content` first, falls back to `reasoning_content` (Qwen3.5 thinking mode sometimes routes output there)
2. **Strips chain-of-thought** — removes any thinking text before the first `<div>` tag
3. **Converts structured HTML to markdown** — Chandra outputs `<div data-bbox="..." data-label="...">` blocks; the handler converts tables, lists, bold, underline, headers, and image descriptions to clean markdown
4. **Fixes Devanagari conjunct errors** — Chandra drops the `र` in certain conjuncts (कय→क्रय, केता→क्रेता, विकय→विक्रय, केती→क्रेती)
5. **Strips page headers/footers** — blocks with `data-label="Page-Header"` or `"Page-Footer"` are omitted

## Prompt-progress keepalive

llama-server sends nothing on a streamed request while it processes the prompt, apart from a bare `:` SSE comment every 30 s (the first one 30 s in). On a slow model a long prompt takes minutes: `qwen-27b` and `davidau-27b` process about 185-215 tokens/s, so a 29k-token prompt is silent for about 150 s. A client that waits a fixed time for the first `data:` event gives up first. On 2026-11-18 sai-portal's 60 s first-event gate cut `davidau-27b` and then `qwen-27b` on the same 29k-token prompt, logged both as "stream wedge", and failed over to the next model each time; every failover made llama-switch evict the model it was just running.

`src/promptprogress.go` fixes this in the proxy. For a streamed request on `/v1/chat/completions` or `/chat/completions` whose body does not set `return_progress`, `forward()` adds `"return_progress": true`. llama-server then sends a progress-only chunk (`delta` `{"role":"assistant","content":null}` plus a `prompt_progress` member) immediately and after each prompt batch. `streamSSE` rewrites them: the first becomes an ordinary opening chunk without `prompt_progress` (so clients see a standard data event within about a second), later ones become `: prompt progress processed=P total=T cache=C` comments (llama-server's raw values), and everything from the first token on passes through unchanged.

- A client that sets `return_progress` itself gets llama-server's chunks untouched.
- Only the `llama-server` engine does this, so models with raw `args` are skipped unless they set `engine: llama-server`. `server.stream_prompt_progress: false` turns the feature off.
- Trade-off: once the opening chunk is out, a client can no longer treat the backend as silent, so a backend that hangs mid-prompt is caught only by the client's overall timeout, not by a first-event gate.
- Non-streamed requests are unchanged: headers still arrive only when the response is complete.

## Model switch timing

A switch takes about a minute, nearly all of it llama-server reading the model file from the SATA SSD (about 530 MB/s at best). llama-switch itself uses a few seconds of CPU per hour, so what it can affect is time spent waiting around the load:

- **Never start a load that cannot fit.** An out-of-memory load reads the whole file before it fails, then has to be repeated. `estimateVRAM` (`src/vram.go`) therefore still uses a VRAM measurement that is stale only because the config changed, and assumes at least `Engine.MinVRAMMB` for a model never measured. It returns 0 (admit without a check) only when nothing at all is known.
- **`stopLocked` releases `bm.mu` while the process exits** (2-4 s for a large model), so other models keep serving. The backend leaves the map first, and `bm.stopping` counts processes still exiting; `ensureCapacityLocked` admits nothing while it is above 0. Any caller of `stopLocked`, `evictLRULocked` or `ensureCapacityLocked` must assume the state guarded by `bm.mu` changed during the call.
- **No fixed sleeps.** After an eviction, `waitVRAMReleaseLocked` polls until the model fits or VRAM use has dropped and settled (1 s at most). `waitHealth` polls every 200 ms and notices a process exit at once.
- **Auto-profiling runs after the first request is let through** (`autoProfile`), against a baseline read before the process was spawned, and only if no other model was loaded, loading or unloading.
- **`--load-mode none` is in `backend.common_args` on purpose.** llama-server's default (mmap) populates the page cache with the whole file before uploading any of it, so a file larger than free RAM is read nearly twice. Cold loads on 2026-12-24 (b13171), default vs `none`: `qwen4-35b` 112-132 s vs 52 s (44 vs 24 GB read), other large models 8-16 s faster, `chandra-ocr` 12 vs 14 s. The lazily read n-gram table still works with it and is not read during the load. `dio` was slower than `none` on every large model.
- **Do not prefetch the next model's file.** Reading it into the page cache was tried on 2026-12-24, both throughout the load and only while the old model exits. It raised llama-switch's share of a switch from about 3 s to 6.7 s: it slows the old process's exit, and the new one's start if it runs on.

Each load logs `[model-id] ready in N.Ns` (process start to healthy). `go test ./src -run '^$' -bench .` measures the request path.

## Engine: the llama-server binary

The backends run **Unsloth Studio's prebuilt llama.cpp**, not a locally built
one: `~/.unsloth/llama.cpp/llama-server` (a symlink into
`~/.unsloth/llama.cpp/build/bin/`). It is the `unslothai/llama.cpp` fork tag
`b13683-mix-c46bd51` (seen 2026-12-28; Unsloth Studio updates it on its own, so check `BUILD_INFO.txt` in that directory), built against the CUDA 13.3
toolkit.

- **Runtime deps:** only `libcudart.so.13`, `libcublas.so.13` and
  `libcublasLt.so.13`, all served by the system CUDA 13 in `/lib64`. So
  `backend.env.LD_LIBRARY_PATH` is `/lib64:/usr/lib64` and nothing else: no
  LM Studio vendor directory, no pip `nvidia-*` wheels, no NCCL.
- **NCCL is off** in this build. It only ever mattered for row-split
  all-reduce, and the GPU layout here is layer split, so nothing is lost.
- **SM coverage is 75-89 only** (RTX 3090 sm_86 and RTX 2060 sm_75 both fit).
  A Hopper or Blackwell card would need a different build.
- **The daily updater does not touch the production engine.**
  `llama-cpp-update.timer` (with `~/scripts/llama-cpp-update.sh`) is enabled
  and refreshes the *secondary* ai-dock CUDA 12.8 build in
  `~/sources/llama.cpp-cuda` (see [Secondary engine](#secondary-engine-llamacpp-cuda-and-perplexity-testing)).
  No backend runs it; it exists for offline tools such as `llama-perplexity`.
- **Unsloth Studio owns that directory.** Do not edit or replace files under
  `~/.unsloth/llama.cpp/`: Unsloth Studio manages them and may replace them
  on its own updates.
- **No model needs a patched build any more.** Until 2026-12-22
  `inkling-2-mini` ran our own patched b12588 build (since removed),
  because stock b12588 did not use Inkling 2's banded flash-attention kernel
  with a q8_0 KV cache. b13171 supports quantized K/V there natively (see
  `use_banded` in `src/models/inkling2.cpp`), so the model uses
  `backend.binary` like the others. Measured the same day against the
  patched build: 70.5 vs 44.9 t/s on short prompts, 809 vs 569 t/s prompt
  processing at 238k tokens, and about 3 GB more free on GPU0. b13171 caps
  images at 1024 tokens by default; raising it with `--image-max-tokens` did
  not improve Inkling's Hindi OCR.
- **b13171 additions used here:** `--ple`/`--shard` loads an extra GGUF
  shard such as Qwen4's n-gram ("engram") table from any path, and
  `--lazy-mode on` reads the rows of large per-layer embedding tables from
  disk on demand instead of keeping them in RAM (default `auto`: tensors
  over 4 GiB). The engine also runs a "fit" step at load; it does not
  change a user-set context or tensor split, but read its log lines if a
  load behaves unexpectedly (`-fit off` disables it).
- **b13656 and built-in MTP (`draft-mtp`):** keep `output.weight` on the same
  GPU as the MTP head. On different cards the engine copies the whole tensor
  over PCIe for every drafted token (`davidau-27b`: 4.8 instead of 54 t/s).
  b13171 did not. The sign is several GB/s of PCIe traffic while generating
  (`nvidia-smi dmon -s ut`).
- **The CLI is flag-compatible** with the ai-dock build it replaced (the
  `--help` output was byte identical at the time of the swap), so the flags in
  `config/config.yaml` carry over unchanged.

## QEngine models

`muse-glimmer-1.5-30b` and `qwen4-35b` run on QEngine instead of
llama.cpp (since 2026-12-26; the numbers are in the `config.yaml` comments). llama-switch starts
the container image with `podman run`. Image, weights and cache are
outside the repo: `~/.local/share/qengine/` (never under `~/ai-files`, which
Syncthing copies to other machines).

- **Keepalive:** while it reads a prompt QEngine streams only `: keep-alive`
  comments, which do not satisfy a client's first-event gate (see
  [Prompt-progress keepalive](#prompt-progress-keepalive)). The `qengine`
  engine turns the first one (after 10 s) into an opening chunk.
  `server.stream_prompt_progress: false` turns this off too.
- **`context_size` is the total of all slots**, as for llama-server: clients are
  told `context_size / parallel`. QEngine itself serves 262144 per slot
  (`--max-ctx` to change it) and gets its slot count from `QE_MAX_SEQS`; keep
  `parallel` equal to that.
- **No access control:** QEngine checks no API key. Its port is published on
  loopback only; never publish it on another address.
- **Qwen4 has 4 slots and a 4-bit KV cache** (`QE_MAX_SEQS=4`, `QE_KV_BITS=4`). On
  this card all chats being answered share one pool of 262144 tokens, so four long
  ones take turns.
- **RTX 2060:** QEngine's code covers RTX 3000 and later, so only CUDA0 is used.
  It needs the 3090 almost to itself: the desktop runs on the 2060
  (`/etc/udev/rules.d/61-mutter-primary-gpu.rules`).
- **System RAM:** Muse holds about 7 GB, Qwen4 about 10 GB, up to 16 GB with a
  full conversation archive (`--memory` caps the container).
- **Qwen4 re-reads whole prompts:** the RAM archive lost the conversation (log:
  `archive: lost conversation`, `REPLY_REPREFILLED`). Its size is
  `QE_KV_ARCHIVE_GB`, but the memory pressure monitor can hold it far below that
  with plenty of RAM free (log: `host memory pressure: stage`), so
  `QE_MEMP_RECOVER_GB` is lowered too. Check with `kvquality.py replay`.
- **Stopping:** llama-switch sends SIGINT and waits up to 20 s (`stopGrace` in
  `src/backend.go`); QEngine takes 2-5.5 s. If a `podman run` client is killed,
  its container keeps running and keeps the VRAM. `--replace` clears it at the
  model's next start; by hand: `podman stop llama-switch-muse` (or `-qwen4`).
- **Not available:** `/tokenize` and the other llama.cpp helper endpoints.
- **Updating is automatic:** `qengine-update.timer` runs
  `tools/qengine-update.py` daily (`journalctl --user -u qengine-update`). It
  pulls a new version, waits until no QEngine model is loaded or none had a
  request for 15 minutes, moves the local tags `localhost/qengine:current` and
  `:current-vision` that `config.yaml` names, tests each QEngine model with one
  question and puts back the model that was loaded. llama-switch is not
  restarted. If a model fails, it returns to the old version and skips the bad
  one (`~/.local/share/qengine/update-state.json`). It keeps the current and
  the previous version and removes all other QEngine images. The test does not
  measure speed or accuracy: use ctxtest for that. By hand:
  `tools/qengine-update.py --check`, or `--version X.Y.Z` to go to a version
  (after a downgrade the next daily run updates again; add the unwanted version
  to `bad` in the state file to prevent that).

## Speech models

`cohere-transcribe-2` (speech to text) and `zonos3-tts` (text to speech) run on
the RTX 2060 beside Muse or Qwen4, which use only the 3090 (since 2026-12-28;
the comparison with other models is in the `config.yaml` comments). Both use
Unsloth Studio's audio.cpp (`~/.unsloth/audio.cpp/audiocpp_server`; Unsloth owns
that directory, do not edit it). Server settings are `stt.json` and `tts.json`
in `~/.local/share/audiocpp/`, weights in `models/` there.

- **Endpoints:** `POST /v1/audio/transcriptions` (upload form) and
  `POST /v1/audio/speech`. `/v1/models` marks the models with
  `input_modalities` and `output_modalities` (`audio`).
- **VRAM:** 1629 and 1113 MB right after loading; each grows by a few hundred MB
  in use. With both loaded and used, 1.8-2.0 GB of the 2060 stayed free.
- **What unloads them:** the idle timeout, and loading `qwen-27b` or
  `davidau-27b`, which need part of the 2060. In turn, a speech request while
  one of those is loaded and idle evicts it. Switching Muse and Qwen4 leaves
  them alone, because eviction only considers backends on a GPU that is short.
  Loading takes 1-7 s. `vram_headroom` for the 2060 must leave room for
  `davidau-27b` (3820 MB there) beside the desktop.
- **Voice:** "Rupert", a British male voice, as a speaker embedding
  (`models/zonos3/voices/`). It made far fewer mistakes than the same voice as
  reference codes (0.6% vs 3.0% wrong words when transcribed back). `tts.json`
  maps every OpenAI voice name (`alloy`, ...) to it; other names get a 400.
- **Speech input:** `speakable` strips Markdown, URLs down to the host,
  citation marks (`[3]`, Open WebUI's `[1#14]`, `¹`; not `[2023]`) and emoji, and spells out what
  ZONOS3 misreads: Rs/₹ and lakh/crore grouping, dd.mm.yyyy, sq. ft., `#13` ("number 13"), ranges ("50 to 100"), phone numbers (digit by digit, like any 10-digit number) and `/` between words ("slash"). A
  line that ends without punctuation gets a full stop, which makes the voice
  pause 0.3-0.5 s after a heading; a bare line break makes almost none. Text that
  is only emoji is read by name ("thumbs up emoji"); text with nothing to say
  gives 0.2 s of silence, because the model makes noises for a bare ".".
- **Short text babbles:** sent a heading or a few words alone, ZONOS3 went on
  with gibberish in 40 of 100 tries. `pace_short_speech: true` on the model adds
  a speaking rate (`shortSpeechRate`), which stopped it. Texts with hyphenated or
  long numbers get none, because the rate cuts them off. Do not try to fix this
  with temperature (0 still gave 20 of 100), guidance or the repetition penalty
  (both worse). Test on many different phrases: eight looked perfect at 0.
- **What Open WebUI sends:** it cleans and splits the text itself first
  (`getMessageContentParts` in its `src/lib/utils/index.ts`), so test with its
  output, not with raw Markdown. Its response splitting "Paragraphs" and "None"
  delete the number from "## 1. Title" and "1. item"; "Punctuation" keeps it
  but joins headings to the next sentence. llama-switch cannot restore either.
- **Formats:** audio.cpp reads and writes only WAV, so ffmpeg converts. Speech
  comes back as mp3 (default), opus, aac, flac, wav or pcm, with `speed`
  0.25-4. Uploads may be anything in `audioDemuxers`, including video files;
  that list and `-protocol_whitelist file` are a security limit (HLS or concat
  input could read other files), so do not add playlist formats.
- **Transcripts** are `json` or `text`. There are no timestamps, so `srt` and
  `vtt` get a 400. Cohere Transcribe does not support Hindi.
- **Long recordings** are cut into 20 s chunks (`stt.json`); longer chunks use
  more VRAM and were not more accurate.
- **The 5-bit Cohere GGUF was made here** from the Q8_0 one, which is therefore
  kept in `models/`.
- **Emoji names:** `src/emoji_en.tsv` comes from the `annotations` and
  `annotationsDerived` `en.xml` files of Fedora's `cldr-emoji-annotation`
  (the `tts` entries, without skin tones).

## Secondary engine: `llama.cpp-cuda` and perplexity testing

`~/sources/llama.cpp-cuda` (a symlink into `~/Nextcloud/Linux/Home/sources/`)
holds the **ai-dock CUDA 12.8 build** (`ai-dock/llama.cpp-cuda` releases,
asset `cuda-12.8-amd64.tar.gz`). It is **not** used to serve models. It is the
place for tools the Unsloth directory does not expose: `~/.unsloth/llama.cpp/`
only symlinks `llama-server` and `llama-quantize`, while this tree has
`llama-perplexity`, `llama-bench`, `llama-cli` and others. As of 2026-11-18: `v1.0.0`, build hash `2d8a3250`,
CUDA 12.8.1, archs 75/80/86/89/90/100/120 (`VERSION.txt` in that directory).

- **The updater replaces the whole directory.** `~/scripts/llama-cpp-update.sh`
  stages a new tarball and swaps it in, so anything you add inside
  `~/sources/llama.cpp-cuda` is lost on the next update. Keep scratch files,
  stubs and datasets elsewhere.
- **The launchers are tiny.** `llama-perplexity` and friends are about 14 KB
  and load `libllama-*-impl.so` from the same directory, so
  `LD_LIBRARY_PATH` must include that directory. The build's `RUNPATH` points
  at a CI path (`/workspace/llama.cpp/build/bin`) that does not exist here.
- **It does not start as-is.** `libggml-cuda.so` needs `libcudart.so.12`,
  `libcublas.so.12`, `libcublasLt.so.12` and `libnccl.so.2`; the system only
  has CUDA 13, and there is no NCCL anywhere. The workaround:
  - **CUDA 12 libs from LM Studio's vendor directory:**
    `~/.cache/lm-studio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1/`
    (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`; the files date
    from 2025-02). Add it to `LD_LIBRARY_PATH`. This is read-only use of
    LM Studio's cache; do not modify it.
  - **Empty NCCL stub:** NCCL is only called for multi-GPU all-reduce, so an
    empty library named `libnccl.so.2` is enough to satisfy the loader (the
    8 undefined NCCL symbols are lazily bound and never called). Build it
    outside the tree:
    `echo 'void stub(void){}' | gcc -shared -fPIC -x c - -o libnccl.so.2 -Wl,-soname,libnccl.so.2`
    and put its directory on `LD_LIBRARY_PATH`. **Run on one GPU
    (`CUDA_VISIBLE_DEVICES=0`)**; do not use this build for multi-GPU tensor
    or row split, where the stub would be called and crash.
  - The production engine still needs none of this: `backend.env.LD_LIBRARY_PATH`
    stays `/lib64:/usr/lib64`.
- **Flash-attention pairs differ between builds.** The ai-dock build prints
  `FA_QUANTS = q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,f8_e4m3-f8_e4m3` in its
  `system_info` line, so mixed K/V types are not among its compiled kernels.
  A `q8_0` K with `q5_0` V run still completed on it at a speed in line with
  `q8_0`/`q8_0` (about 12.7 s versus 14.0 s per 8192-token pass), so there was
  no sign of a slow CPU fallback, but that says nothing about the Unsloth
  engine. Confirm a mixed K/V pair on the engine that serves (load the model
  through llama-switch and check it generates at normal speed), not only here.
  **Confirmed on the Unsloth engine (2026-11-18):** `qwen-27b` with K `q8_0`
  and V `q5_0` loaded and served normally through llama-switch: 53.7 t/s
  generation on a short prompt, and 39.0 t/s generation at a 99k-token prompt
  (525 t/s prompt processing), with DFlash drafting active. The speeds match the
  `q8_0` figures recorded in the config comments, but there was no same-session
  `q8_0` A/B on this engine.
- **Perplexity results (2026-11-18).** `qwen-27b` UD-Q4_K_M, wikitext-2 test,
  `-c 8192`, 36 chunks, K `q8_0` in every run, all on the ai-dock build:

  | V cache | PPL | vs `q8_0` V |
  |---|---|---|
  | `q8_0` | 6.5111 ± 0.0435 | baseline |
  | `q5_0` | 6.5140 ± 0.0435 | +0.0029 (+0.04%) |
  | `q4_0` | 6.5344 ± 0.0437 | +0.0233 (+0.36%) |

  The runs use the same text, so the differences are tighter than the ± shown,
  which is the error of the absolute estimate. Even so, treat `q5_0` as
  indistinguishable from `q8_0` at this context length. Long-context recall
  was not measured.

### Measuring perplexity

Use this to check what a KV cache type, quant or engine change costs in
quality. It needs a text corpus; none is kept on the machine.

1. **Corpus (wikitext-2 test split, about 1.3 MB).** Download
   `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`
   (4.7 MB) into its own new empty directory and unzip it; the file you want is
   `wikitext-2-raw/wiki.test.raw`. Treat it as untrusted data: do not run
   anything from that directory. `~/.unsloth/llama.cpp/scripts/get-wikitext-2.sh`
   does the same job. The 2026-11-18 run used `/var/tmp/ppl-work/data/`, which
   is not persistent.
2. **Free the GPU first.** Unload the loaded model with
   `curl -X POST http://<server.host>:8080/models/unload -d '{"model":"<id>"}'`
   (`-H 'Content-Type: application/json'`). A 27B Q4_K_M model plus the
   desktop (about 1.2 GB on the 3090 with nothing loaded) fits on the 3090
   alone.
3. **Run it** (one run per setting, same model, same corpus):

   ```bash
   S=~/sources/llama.cpp-cuda
   V=~/.cache/lm-studio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1
   LD_LIBRARY_PATH=$S:$V:<dir with libnccl.so.2 stub> CUDA_VISIBLE_DEVICES=0 \
     $S/llama-perplexity -m <model.gguf> -f <corpus>/wiki.test.raw \
     -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -ctk q8_0 -ctv q5_0
   ```

   `-c 8192` gives 36 chunks and takes about 8 minutes per run on the 3090.
   Vary only `-ctk`/`-ctv` between runs so the numbers are comparable.
4. **Reading the result.** The tool prints `Final estimate: PPL = X +/- E`.
   Compare runs on the same corpus and context; differences smaller than
   about `E` are noise. Short Wikipedia articles do not exercise very long
   context, so this does not test recall at 250k+ tokens; use a
   long-context recall test for that.
5. **Do not compare across corpora.** The PPL values quoted in the
   `config/config.yaml` comments (for example 3.523 vs 3.531 for UD-Q4_K_XL)
   come from a different corpus; wikitext-2 gives roughly 6 on the same
   model. Record new results next to the setting they measure.
   `tools/ctxtest/ppl.sh MODEL CORPUS [-ctv q8_0 ...]` wraps step 3 and
   builds the NCCL stub in `tools/ctxtest/work/`.
6. **Reload after the test.** llama-switch loads nothing at startup; the next
   request loads the model again.

## Testing a new model or layout (`tools/ctxtest/`)

Before adding or re-tuning a model, measure it with the harness in
`tools/ctxtest/` (details in its `README.md`). Stop llama-switch first, run
`setup.sh` once, then:

- `launch.py <model-id> [--drop flag,flag] [-- flags...]` starts a test
  llama-server on `127.0.0.1:8300` with the same arguments llama-switch would
  build, plus your overrides. `--print` shows the command.
- `bench.py` for short-prompt speed and draft acceptance; `needle.py --fill 0.95 --image`
  for the worst-case VRAM low point (hold the card that drives the display, now the RTX 2060 = GPU1, at >= 600 MiB free; about 300 is enough on the other)
  and 10/50/90% recall; `ocr.py` for Hindi OCR accuracy; `quiz.py` for an
  Indian-law / Hindi-deed spot check with an answer key; `ppl.sh` for
  perplexity on the ai-dock build.
- `suite.py <model-id> --long` runs the long batch instead (long registers,
  reasoning, cache replay, four chats at once; about 40 minutes on `qwen4-35b`).
  Run it only when asked, and keep its arguments in `suite.yaml` unchanged so
  results stay comparable.
- QEngine models launch too; change one of their settings with
  `launch.py <model-id> --env K=V`.
- `suite.py <model-id>` runs the standard set from `suite.yaml`. Every test
  saves a JSON result under `tools/ctxtest/results/` (the format is in the
  harness README). Grade quiz results with `grade.py` and rebuild
  `results/SUMMARY.md` with `report.py`. `results/` is gitignored because the
  repository is public, but it is the permanent record: never write results
  to `/tmp` or `work/` and never clear `results/` (the earlier quiz results
  lived in `/tmp` or `work/` and are gone).

Restart llama-switch afterwards, and re-run `./bin/llama-switch profile` for
any model whose config changed.

## Configuration reference (`config/config.yaml`)

- `server`: `host`, `port`, `backend_port_start/end`, `max_models`, `max_models_per_type` (see [Load limits](#load-limits)), `idle_timeout_minutes`, `health_timeout_seconds`, `sweep_interval_seconds`, `stream_prompt_progress` (default true; see [Prompt-progress keepalive](#prompt-progress-keepalive)).
- `backend`: `binary` (path to `llama-server`), `env` (notably `LD_LIBRARY_PATH` for CUDA libs), `common_args` (flags prepended to every model invocation), `workdir`, `nvidia_smi`, `vram_headroom` (MB to keep free per GPU), `ctx_checkpoints` (global default for `--ctx-checkpoints`), `cache_ram` (global default for `--cache-ram`, in MiB).
- `models`: list of `ModelConfig`. Lookup by `id` or `name` (`FindModel` matches `id` exactly, `name` case-insensitively). Each builds its command line via `ModelConfig.BuildArgs`, which uses raw `args` or asks the model's engine. Supports `mmproj` (multimodal), `tensor_split`, `ctx_checkpoints`, `cache_ram`, and freeform `extra_args`. A flag set in a model's `extra_args` replaces the same flag (and its values) from `backend.common_args` rather than being passed twice (`dropOverriddenArgs`; the VRAM-cache snapshot still records the two lists separately). Optional per-model override fields (`engine`, `binary`, `args`, `health_path`, `env`) allow running non-llama-server backends — see [Per-model runtime override](#per-model-runtime-override). Both model lists (`/v1/models`, `/models`) emit `input_modalities` via `ModelConfig.InputModalities()`: `["text","image"]` when `mmproj` is set, else `["text"]`; audio models set `input_modalities`/`output_modalities` themselves; the optional `vision` bool overrides this (needed for raw-`args` models, whose projector llama-switch can't see). Clients such as sai-portal sync vision capability from it. `type` names the kind of model (`chat`, `tts`, `stt`, …) the per-type limit counts; without it, `ModelConfig.ModelType()` takes `tts` for audio output, `stt` for audio input without text, else `chat`. Both lists also carry `type` and, when set, `parallel`.
- Path expansion: `~`, `~/...`, and `$VAR` are expanded in config values (`expand()`), including colon-separated `LD_LIBRARY_PATH`-style lists.

**Defaults applied when fields are zero/empty:** `backend_port_start=8201`, `backend_port_end=8299`, `max_models=2`, `idle_timeout_minutes=60`, `health_timeout_seconds=180`, `sweep_interval_seconds=15`, `queue_max_depth=64`, `queue_timeout_seconds=600`, `profile_drain_seconds=60`, `shutdown_drain_seconds=120`, `nvidia_smi="nvidia-smi"`. Validation rejects `server.port` overlapping the backend port range.

### Load limits

`max_models` bounds all loaded models together and `max_models_per_type` the models of one type, e.g. `{chat: 1, tts: 1, stt: 1}`; a type without an entry is bounded by `max_models` alone.
VRAM still has the last word: a chat model that leaves no room for speech evicts it, whatever the limits allow.

`PUT /admin/limits` takes `{"max_models": 3, "max_models_per_type": {"chat": 1, "tts": null}}`: what is left out keeps its value, `null` removes a type's limit.
It is laid over what `config.yaml` says at that moment, written there, and then applied, so a limit edited by hand since the start is kept and comes into force with it.
The edit keeps the file's comments and layout, and refuses a file it cannot edit that way.
Every other setting is read at the start only: restart after editing the file.

`GET /admin/state` carries `config_hash`, which changes with the limits and the published model settings and with nothing else; sai-portal syncs its catalog when it sees a new one.
The state must not carry paths, command lines or environment values.

## Commands

```
./bin/llama-switch serve [config]    # start proxy (default if no command given)
./bin/llama-switch profile [config]  # load each model once, measure VRAM, save to config/vram-cache.json
./bin/llama-switch models [config]   # list configured models + VRAM estimates
./bin/llama-switch status [config]   # query a running server's /v1/loaded
./bin/llama-switch help
```

Config path resolution: positional arg → `$LLAMA_SWITCH_CONFIG` → `config.yaml` next to the binary (`./` and `../config/` relative to it) → `~/.config/llama-switch/config.yaml` → `./config/config.yaml`.

## Build & run

```bash
go build -o bin/llama-switch ./src   # produces ./bin/llama-switch
go vet ./...                         # static checks
go run ./src serve                   # run without explicit build
./bin/llama-switch serve             # run the built binary
./bin/llama-switch profile           # (re)profile VRAM for all models
./bin/llama-switch models            # print model table
```

systemd (user service, as deployed):

```bash
systemctl --user daemon-reload
systemctl --user restart llama-switch
journalctl --user -u llama-switch -f
```

## Conventions

- **Single package in `src/`.** All Go code is `package main` in `src/`. Do not introduce subpackages without reason; the project's style is one file per concern. Config files live in `config/`, the built binary in `bin/`.
- **Go 1.26** toolchain; only stdlib + `yaml.v3`. Avoid adding dependencies for things the stdlib can do.
- **Comment style:** section dividers use `// ── Name ──────` banners; exported functions carry doc comments; `Caller must hold <mu>` notes annotate lock contracts — respect these when editing.
- **Locking:** `BackendManager.mu` guards the `backends` map and port allocator interactions during lifecycle. Methods suffixed `Locked` require the caller to hold the lock (e.g. `startBackendLocked`, `stopLocked`, `ensureCapacityLocked`, `evictLRULocked`). Preserve the double-checked-locking pattern in `EnsureLoaded` (RLock fast path → Lock slow path).
- **Process output** from each backend is piped through `logPipe` and printed to stdout with a `[model-id]` prefix — keep this; it's how service logs are read.
- **Unload reasons are logged.** Every unload goes through `stopLocked(id, b, reason)`, which logs `[model-id] unloading: <reason>` (idle timeout, LRU eviction for `max_models`, `max_models_per_type` or VRAM with the model being admitted and free VRAM per GPU, `/models/unload` with the client address, profiling, health-check failure, shutdown). `evictLRULocked` and `StopModel` take a reason too; pass a specific one when adding a new unload path.
- **Streaming detection** in `forward()` keys off the backend response's `Content-Type`: SSE responses (`text/event-stream`) are forwarded event-by-event via `streamSSE` (flush after each `\n\n`-delimited event); all other responses use a plain `io.Copy`. `streamSSE` takes an optional `StreamRewriter` from the engine (nil = byte-for-byte passthrough).
- **Errors during backend start** (port alloc fail, binary missing, health timeout) must release the port and clean up — mirror the cleanup in `startBackendLocked`.
- **Config is authoritative.** `config/config.yaml` reflects a real deployment with specific GGUF paths, GPU topology, and a bind address. Treat it as live configuration, not an example template.
- **Tests exist** in `src/` (per-model runtime override in `llama_switch_test.go`, engines in `engine_test.go`, Chandra OCR handler in `chandra_handler_test.go`, plus `http_proxy_test.go`, `inflight_test.go`, `findmodel_vram_test.go`). Run `go test ./...` to execute all tests; use `-short` to skip integration tests.

## Common tasks for agents

- **Add a new model:** add an entry under `models:` in `config/config.yaml`; run `./bin/llama-switch profile` so admission control has VRAM estimates. Set `cache_ram: 0` on models with no prefix reuse (OCR, one-shot) to avoid wasting system RAM on the host-memory prompt cache.
- **Add support for a new server program:** see [Engines](#engines). For a one-off, the next item is enough.
- **Add a non-llama-server model:** set `binary`, `args` (with `{port}`), and optionally `health_path`/`env` on the model config. The rest of llama-switch handles it automatically.
- **Add a new HTTP endpoint:** add a path branch in `ProxyServer.handle` (`src/proxy.go`) and a `handleXxx` method. Management/model-list endpoints return JSON; proxying goes through `handleProxy` → `forward`.
- **Add a model handler:** implement the `ModelHandler` interface in a new `*_handler.go` file under `src/`, register it in `NewModelHandler()` (currently in `src/chandra_handler.go`). The handler intercepts responses in `forwardWithHandler`.
- **Remove a model handler:** delete its `*_handler.go` and `*_handler_test.go` files from `src/`, remove the registration line in `NewModelHandler()`. The generic infrastructure in `src/proxy.go` can stay.
- **Change eviction policy:** `ensureCapacityLocked`, `evictLRULocked` and `evictLRUOfLocked` in `src/backend.go`. The limit for the model's own type comes first and evicts only that type, so a second chat model replaces the first and leaves the speech models alone. For VRAM, only backends on a GPU that is short are evicted; `max_models` applies last, to any backend. LRU is based on `Backend.lastReq`, updated via `Touch()` on every proxied request.
- **Change CLI surface:** `src/main.go` `switch cmd` block + `usageText`. `parseConfigArg` handles config-path discovery.
- **Rebuild after edits:** `go build -o bin/llama-switch ./src` (replaces `bin/llama-switch`); restart the systemd unit if running as a service.
- **After an engine change:** `config.yaml` is read only at startup, so restart the `llama-switch` unit to apply a new `backend.binary` or `backend.env`. Then re-measure VRAM with `./bin/llama-switch profile --force` (the plain `profile` command reuses cached measurements from `config/vram-cache.json`, which are engine specific).

## Things to watch out for

- `ReadTimeout`/`WriteTimeout` on the proxy server are intentionally `0` to allow long-lived streaming requests — do not set finite timeouts without accounting for streaming.
- `backend.vram_headroom` is the free VRAM (MB) admission control keeps per GPU index, for the desktop and other programs. Default `[1024]` (GPU 0 only). Put the largest value on the card that drives the display. The aggregate fallback adds the values up.
- Per-GPU admission control (`vramFitsPerGPU` in `src/vram.go`) checks each GPU the model targets individually (for a model without `devices`, the GPU it was measured on; one that was spread over several GPUs without a `tensor_split` is divided anew at each start, so only its total is checked). If per-GPU profile data is unavailable (legacy cache entries without `gpu_vram`), it falls back to the aggregate VRAM check. Keep this fallback intact.
- VRAM measurements are validated during profiling (`validateVRAMMeasurement` in `src/vram.go`): rejected if below 256 MB or below the engine's minimum (`Engine.MinVRAMMB`: the model file size, where known). Both the `profile` command and auto-profiling during `serve` enforce this. Rejected measurements are not cached.
- `waitHealth` polls every 200 ms; large models may take close to `health_timeout_seconds` (default 180 s) to become ready. The proxy returns `503` with `Retry-After: 30` if a model fails to load.
- `nvidia-smi` is required for VRAM-aware scheduling; if it is unavailable, `ensureCapacityLocked` falls through optimistically (loads without VRAM checks) — keep this fallback intact.
- `config/config.yaml` contains absolute paths specific to the deployment machine; don't generalize them.
- In-flight request tracking: each `Backend` has an atomic `inFlight` counter, incremented in `handleProxy` before forwarding and decremented via `defer`. Eviction (`evictLRULocked`), idle sweeping (`sweepIdle`), and explicit unload (`StopModel`) all skip backends with `InFlight() > 0` to avoid killing active requests.
- Capacity queue: when `EnsureLoaded` can't evict (all backends in-flight), the caller releases the write lock and blocks on a channel (`capCh`) until a request completes and calls `SignalCapacity()`, or until the queue timeout (default 600s / 10 min). Requests for already-loaded models hit the fast path and never wait. Max queue depth is `queue_max_depth` (default 64); beyond that, new requests get an error. The queue is best-effort FIFO (goroutine scheduling order, not guaranteed).
- Drain mode: `BackendManager.StartDraining()` sets an atomic flag that causes `EnsureLoaded` and `handleProxy` to return 503. Used during remote profiling and shutdown: the signal handler calls `StartDraining()` then `WaitIdle(shutdown_drain_seconds)` before `Stop()`, so active requests complete before backends are killed. `WaitIdle(timeout)` blocks until all in-flight counters reach zero.
- Remote profiling: `POST /admin/profile` (or `?force=true`) triggers profiling on the running service. The CLI `profile` command auto-detects a running service and delegates to this endpoint, streaming SSE output to stdout. Concurrent profiling requests are rejected.
- The `loading` map (in `EnsureLoaded`) only de-duplicates concurrent requests for the *same* model; it is registered before the capacity wait loop and does **not** reserve resources. Resource reservation lives in `BackendManager.reserved`, which `ensureCapacityLocked` sets only when a model starts evicting on its own behalf or is admitted, and clears on error return or in `deleteLoading`. Only `reserved` models count toward `MaxModels` and pending VRAM. Do not count `loading` entries as pending: two different models queued behind a busy backend would each treat the other as about to consume VRAM, both report "waiting for 1 loading model(s)" after the busy backend is evicted, and the GPU sits empty until `queue_timeout_seconds` (regression test: `TestCapacityQueueTwoWaitersDoNotDeadlock`).
- `ensureCapacityLocked` counts `len(backends) + (other reserved models not yet running) + 1` against `MaxModels`; the `+1` is the model being admitted.
- Host-memory prompt cache (`--cache-ram`): llama-server b10142+ defaults to 8192 MiB of system RAM for a prompt cache that stores KV states of completed requests for prefix reuse. This is separate from VRAM and from `--ctx-checkpoints`. The `cache_ram` config field (backend-level global, per-model override) controls this. Set `cache_ram: 0` on models with no prefix reuse (OCR, one-shot models). The model-level field uses `*int` so that explicit `0` (disable) is distinguishable from unset (inherit backend default).
