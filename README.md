# llama-switch

A GPU model multiplexer for [llama-server](https://github.com/ggml-org/llama.cpp). It acts as an OpenAI-compatible reverse proxy that dynamically loads and unloads GGUF models based on demand, available VRAM, and recent usage.

No model is loaded until the first request for it arrives. When VRAM is tight, the least-recently-used model is evicted to make room. Each model runs as a separate `llama-server` process on a loopback port; clients only ever talk to the proxy.

> **Config:** llama-switch is configured via `config/config.yaml` (gitignored). Copy `config/config.example.yaml` as a starting point and configure for your own hardware and models.

## How it works

```
Client ──HTTP──▶ llama-switch (:8080)
                    │
                    ├─ GET  /v1/models       → model list with loaded/unloaded status + input_modalities
                    ├─ GET  /models          → llama.cpp router-style model list
                    ├─ POST /models/load     → explicitly load a model
                    ├─ POST /models/unload   → eject a model from VRAM
                    ├─ GET  /admin/state     → limits, GPUs, and what each model needs and does
                    ├─ PUT  /admin/limits    → change the load limits
                    └─ POST /v1/chat/*        → proxy to the right backend
                         │
                    parse "model" from JSON body
                    spawn or reuse llama-server on 127.0.0.1:8201-8299
                    evict LRU models if VRAM or max_models limit hit
```

Key behaviours:

- **On-demand loading** — no GPU memory used until a model is requested
- **LRU eviction** — when a new model won't fit, the least-recently-used one is unloaded
- **Idle timeout** — models unload automatically after 60 minutes (configurable) with no requests
- **Per-GPU VRAM admission control** — profiling captures per-GPU VRAM usage; admission checks each GPU individually (see [VRAM & scheduling](#vram--scheduling))
- **Pluggable engines** — server-specific behaviour sits behind one interface; `llama-server` and `generic` (any HTTP server) are built in (see [Engines](#engines))
- **Per-model runtime override** — models can use custom binaries (vLLM, Python servers) with their own args, env, and health endpoints (see [Per-model runtime override](#per-model-runtime-override))
- **Model handlers** — pluggable response post-processing for models that need it (e.g. Chandra 2 OCR: HTML-to-markdown conversion, Devanagari conjunct fixes) (see [Model handlers](#model-handlers))
- **Stdout prefixing** — each backend's log output is prefixed with `[model-id]`
- **OpenAI-compatible** — works with Open WebUI, opencode, agent frameworks, and anything that speaks the OpenAI Chat Completions API
- **True SSE streaming** — token chunks are flushed per SSE event (not per fixed-size buffer), so clients see tokens as they're generated

## Getting started

### Requirements

- Linux with NVIDIA GPUs and `nvidia-smi`
- `llama-server` binary (CUDA build)
- Go 1.26+ (to build)

### Build

```bash
mkdir -p bin && go build -o bin/llama-switch ./src
```

### Configure

Copy the template and edit for your machine:

```bash
cp config/config.example.yaml config/config.yaml
```

Key settings:

| Field | Description |
|---|---|
| `server.host` / `server.port` | Proxy bind address |
| `server.max_models` | Max simultaneously loaded models |
| `server.max_models_per_type` | Max simultaneously loaded models of one type, e.g. `{chat: 1, tts: 1, stt: 1}` |
| `server.idle_timeout_minutes` | Auto-unload after this many minutes idle |
| `server.queue_max_depth` | Max requests queued when eviction blocked (default 64) |
| `server.queue_timeout_seconds` | Max wait in capacity queue, seconds (default 600) |
| `server.profile_drain_seconds` | Drain timeout before profiling, seconds (default 60) |
| `server.port` | Must not overlap `backend_port_start`–`backend_port_end` (validated at startup) |
| `backend.binary` | Path to `llama-server` |
| `backend.env.LD_LIBRARY_PATH` | CUDA library paths |
| `backend.cache_ram` | Host-memory prompt cache limit in MiB (default: 8192 if unset; set 0 to disable) |
| `models[].id` | Short routing ID (used in logs and internal tracking) |
| `models[].name` | Display name (what clients see in API responses) |
| `models[].path` | Path to `.gguf` file |
| `models[].devices` | Which CUDA devices to use |
| `models[].cache_ram` | Per-model override of `backend.cache_ram` (0 = disable for this model) |

### Security

The proxy is the only client of `llama-server`, so it owns the security
boundary. Four controls are enforced there:

**CORS.** The proxy decides which browser origins may call it
(`server.cors_allow_origins`) and strips the backend's own
`Access-Control-*` response headers, so a backend started with
`--cors-origins *` cannot widen the policy. Preflight (`OPTIONS`) requests
are answered by the proxy and never forwarded. Entries are exact origins
(`https://app.example`); the special values `localhost`, `*` and `none`
are also accepted. Non-browser clients (curl, Hermes, opencode, Open
WebUI's server) send no `Origin` header and are unaffected.

**CSRF.** A state-changing request (`POST`, `PUT`, `DELETE`) that carries
an `Origin` header from a browser is rejected unless that origin is
allow-listed. This protects `/models/load`, `/models/unload` and `/admin/*` against cross-site requests from a page the user happens
to have open.

**Without `server.api_key`** anyone who can reach the port can use these routes too,
and `PUT /admin/limits` changes `config.yaml` for good. Set a key if the network is shared.

**Backend authentication.** The backends listen on loopback, but any local
process could still reach them and bypass the proxy's routing and VRAM
admission control. Each backend is therefore given an API key
(`backend.api_key`; generated automatically when unset) that only the proxy
knows. The key is passed to `llama-server` via `LLAMA_API_KEY` in the
process environment rather than on the command line, so it does not show up
in `ps`.

**Path allow-list.** Only known inference endpoints are forwarded to a
backend. `llama.cpp`'s administrative surface — `/props`, `/slots`,
`/lora-adapters`, `/cors-proxy`, `/tools`, `/metrics` — is not reachable
through the proxy. Override with `server.forward_paths` if you need
something else.

Client-facing authentication is optional and off by default: set
`server.api_key` to require `Authorization: Bearer <key>` (or
`X-Api-Key: <key>`) on every endpoint except `/health`. The value may be
written as `$VAR` so it can live in the environment instead of the config
file.

After configuring, profile each model's VRAM usage once so admission control has data to work with:

```bash
./bin/llama-switch profile
```

### Run

```bash
# Start the proxy
./bin/llama-switch serve

# List configured models and VRAM estimates (includes PER-GPU column)
./bin/llama-switch models
```

The `model` field in API requests accepts the display name or the short ID. The proxy loads the model on first request (blocking up to `health_timeout_seconds`), then forwards the request.

### Run as a systemd service

A user service unit is included. Install:

```bash
cp config/llama-switch.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now llama-switch
```

Tail logs:

```bash
journalctl --user -u llama-switch -f
```

## Using the API

### Chat completions

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ornith-1.0-9B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 100
  }'
```

### Explicit load / unload

```bash
# Load without sending a completion
curl -X POST http://localhost:8080/models/load \
  -H "Content-Type: application/json" \
  -d '{"model": "Ornith-1.0-9B"}'

# Free VRAM (Open WebUI "Eject" button calls this)
curl -X POST http://localhost:8080/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model": "Ornith-1.0-9B"}'
```

### Inspect state

```bash
# Query loaded models on a running server
curl http://localhost:8080/v1/loaded

# Everything a front end needs: limits, GPUs, and every model with its type, VRAM need and status
curl http://localhost:8080/admin/state
```

### Change the load limits

```bash
# Keep one chat and one speech model at most; null removes a type's limit.
# Saved in config.yaml as well (comments and layout are kept).
curl -X PUT http://localhost:8080/admin/limits \
  -d '{"max_models": 3, "max_models_per_type": {"chat": 1, "tts": 1, "stt": null}}'
```

## VRAM & scheduling

llama-switch profiles VRAM usage by loading each model, measuring the delta via `nvidia-smi`, and caching the result in `config/vram-cache.json`. This cache drives admission control: when a model is requested, the proxy checks whether enough VRAM is free before loading it (evicting LRU models if necessary).

**Per-GPU admission control.** Profiling captures VRAM usage per GPU (not just aggregate). The cache file has a `gpu_vram` field — an array of MB values indexed by `nvidia-smi` GPU index. When deciding whether a model fits, `ensureCapacityLocked` checks each GPU the model targets individually: every GPU must have enough free VRAM for the model's profiled share on that GPU.

**Headroom.** `backend.vram_headroom` lists the free VRAM (MB) to keep on each GPU, by `nvidia-smi` index, for the display server and other programs. The default is `[1024]`: 1 GB on GPU 0 and nothing on the others. If the display is on another card, set it there, e.g. `[256, 600]`.

**Validation.** Profiled VRAM measurements are validated before caching. A measurement is rejected if it is below 256 MB or below the model's `.gguf` file size — both indicate a corrupted or incomplete measurement. This applies to both the `profile` command and auto-profiling during `serve`.

**Fallback.** If per-GPU data is unavailable (e.g. legacy cache entries without `gpu_vram`), admission control falls back to the aggregate VRAM check.

### Profiling commands

```bash
./bin/llama-switch profile              # profile all unprofiled models
./bin/llama-switch profile --force      # force re-profiling (skip cache)
```

### Remote profiling

If `llama-switch serve` is already running, the `profile` command automatically detects it and delegates profiling to the running service:

```bash
./bin/llama-switch profile              # auto-detects running service
./bin/llama-switch profile --force      # force re-profiling (skip cache)
```

The service drains active requests (up to `profile_drain_seconds`, default 60s), evicts all backends, profiles each model one at a time, and streams progress via SSE. New requests during profiling get `503` with `Retry-After: 60`.

## Engines

An engine is the kind of server a model runs on. `llama-server` is the default; a model with raw `args` uses `generic`, which runs any HTTP server without assuming anything about it. `qengine` runs QEngine, and `audiocpp` runs audio.cpp for `/v1/audio/transcriptions` and `/v1/audio/speech` (it needs `ffmpeg` to accept and return formats other than WAV). Set `engine:` on a model to choose explicitly. New engines implement the `Engine` interface in `src/engine.go`; see [AGENTS.md](AGENTS.md#engines) for how to add one.

## Per-model runtime override

Models can use a different binary than `backend.binary`, with their own arguments, environment, and health endpoint. This allows running non-llama-server backends (vLLM, Python servers, etc.) alongside regular GGUF models, managed through the same VRAM management, LRU eviction, and idle sweeping infrastructure.

Optional `ModelConfig` fields:

| Field | YAML | Purpose | Default |
|-------|------|---------|---------|
| `Engine` | `engine` | Kind of server (`llama-server`, `generic`, `qengine` or `audiocpp`) | `generic` if `args` is set, else `llama-server` |
| `Binary` | `binary` | Per-model binary path | `backend.binary` |
| `Args` | `args` | Raw args with `{port}` placeholder, bypasses llama-server flags | `BuildArgs()` output |
| `HealthPath` | `health_path` | Custom health check endpoint | `/health` |
| `Env` | `env` | Per-model env vars, merged on top of `backend.env` | `backend.env` only |

Example — a Python OCR server:

```yaml
models:
  - id: custom-ocr
    name: custom-ocr
    binary: "python3"
    args:
      - "-m"
      - "ocr_server"
      - "--port"
      - "{port}"
    health_path: "/health"
    env:
      CUDA_VISIBLE_DEVICES: "0"
```

Existing llama-server models are unchanged — no new fields are required.

## Model handlers

Some models produce output that needs post-processing before it's useful to clients (e.g. a VLM that returns structured HTML instead of plain text). Model handlers intercept the backend response and transform it transparently.

A handler implements the `ModelHandler` interface:

```go
type ModelHandler interface {
    MatchesModel(modelID string) bool
    ProcessResponse(resp *http.Response, isStream bool) ([]byte, error)
}
```

When a request targets a model with a registered handler, the proxy forces non-streaming, reads the full response, runs `ProcessResponse()`, and returns the transformed JSON. Models without handlers use the normal streaming proxy path.

### Chandra 2 OCR handler

The included Chandra handler (`src/chandra_handler.go`) post-processes responses from the [Chandra 2 OCR](https://huggingface.co/datalab-to/chandra-ocr-2) model. Chandra is a Qwen3.5-based VLM that outputs structured HTML with bounding boxes. The handler:

1. Extracts HTML from `content` or `reasoning_content` (handles Qwen3.5 thinking mode)
2. Strips chain-of-thought leakage
3. Converts HTML to clean markdown (tables, lists, bold, headers, images)
4. Fixes known Devanagari conjunct-drop errors (कय→क्रय, केता→क्रेता, etc.)
5. Strips page headers/footers

Clients send a standard chat completions request with an `image_url` and receive clean markdown in the `content` field — no knowledge of the model's HTML format is required.

**To remove the handler:** delete `src/chandra_handler.go` and `src/chandra_handler_test.go`, remove the registration line in `NewModelHandler()`. The generic handler infrastructure in `src/proxy.go` stays for future use.

## Project structure

| Path | Purpose |
|---|---|
| `src/main.go` | CLI entry point (`serve`, `profile`, `models`, `status`) |
| `src/config.go` | Config types, YAML loading, path expansion, per-model binary/args/env resolution |
| `src/engine.go` | `Engine` interface, registry, generic engine |
| `src/engine_llama.go` | llama-server engine: flags, API key, prompt progress |
| `src/engine_qengine.go` | QEngine engine |
| `src/engine_audiocpp.go` | audio.cpp engine: speech to text and text to speech, audio format conversion |
| `src/speechtext.go` | Cleans up text before it is spoken |
| `src/backend.go` | Backend process lifecycle, port allocation, health checks, LRU eviction, idle sweeper |
| `src/proxy.go` | HTTP proxy server, model routing, streaming support, load/unload endpoints, model handler hook |
| `src/chandra_handler.go` | Model handler for Chandra 2 OCR (HTML→markdown, Devanagari fixes, thinking stripping) |
| `src/limits.go` | Load limits, in total and per model type, and saving them to `config.yaml` |
| `src/state.go` | `GET /admin/state` and `PUT /admin/limits` |
| `src/vram.go` | `nvidia-smi` querying, VRAM cache, per-GPU admission control |
| `src/logger.go` | Thin stdout logger |
| `src/*_test.go` | Unit and integration tests |
| `config/config.example.yaml` | Configuration template |
| `config/llama-switch.service` | systemd user unit |
| `bin/` | Compiled binary (built by `go build -o bin/llama-switch ./src`) |

## License

[MIT](LICENSE.md)
