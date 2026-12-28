package main

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strings"
)

// ── Engine interface ─────────────────────────
//
// An engine is the kind of inference server a model runs on. Everything
// that is specific to one server program lives behind this interface: how
// its command line is built, how it takes an API key, what a valid model
// entry looks like, and any request/response adaptation the proxy applies.
//
// The rest of llama-switch (process lifecycle, admission control, LRU
// eviction, queueing, HTTP forwarding) must not test for a particular
// engine. If it needs to know something engine-specific, add a method here.
//
// Engines are stateless and shared by all models, so implementations must
// be safe for concurrent use. To add one, embed genericEngine for the
// defaults, override what differs, and register it in engines.

// Engine describes one kind of backend server.
type Engine interface {
	// Name is the value used for a model's `engine` field.
	Name() string

	// ValidateModel checks the engine-specific parts of a model entry.
	ValidateModel(m *ModelConfig) error

	// DefaultBinary is the program to run when the model sets no `binary`.
	// It may contain ~ and $VAR, and is looked up on PATH if not absolute.
	DefaultBinary(b *BackendConfig) string

	// BuildArgs returns the command line for the model. common is
	// backend.common_args. Not called for models with raw `args`, which
	// replace the command line whatever the engine.
	BuildArgs(m *ModelConfig, common []string, port int) []string

	// DefaultHealthPath is polled until it answers 200, unless the model
	// sets `health_path`.
	DefaultHealthPath() string

	// APIKeyEnv names the environment variable the server reads its
	// required API key from. "" means the server is started without a key.
	APIKeyEnv(m *ModelConfig) string

	// MinVRAMMB is a lower bound on the model's VRAM use, for rejecting
	// implausible measurements. 0 means unknown.
	MinVRAMMB(m *ModelConfig) int

	// PrepareRequest may adapt a request body before it is forwarded. A
	// non-nil StreamRewriter is applied to the response if it is an SSE
	// stream. Return a literal nil, not a nil pointer, for "no rewriter".
	PrepareRequest(s *ServerConfig, m *ModelConfig, path string, body []byte) ([]byte, StreamRewriter)
}

// RequestAdapter is an optional extra an Engine may implement when its server
// needs more than PrepareRequest offers: a request body that is not JSON, or
// a reply that has to be converted.
type RequestAdapter interface {
	// AdaptRequest is called with the client's body before PrepareRequest.
	// An error is the client's fault and is answered with 400.
	AdaptRequest(ctx context.Context, m *ModelConfig, path, contentType string, body []byte) (AdaptedRequest, error)
}

// AdaptedRequest is what a RequestAdapter sends to the server instead.
type AdaptedRequest struct {
	Body        []byte
	ContentType string
	// Response, if set, may replace the reply's body and headers.
	Response func(ctx context.Context, resp *http.Response) error
}

// StreamRewriter rewrites one SSE response line by line. It is used by a
// single response, so it may keep state.
type StreamRewriter interface {
	// rewrite takes one line, newline included, and returns the text to
	// send to the client in its place.
	rewrite(line string) string
}

// ── Registry ─────────────────────────────────

const (
	engineLlamaServer = "llama-server"
	engineGeneric     = "generic"
)

// engines holds every known engine by name.
var engines = map[string]Engine{
	engineLlamaServer: llamaServerEngine{},
	engineGeneric:     genericEngine{},
	engineQEngine:     qengineEngine{},
	engineAudioCpp:    audioCppEngine{},
}

// engineNames returns the registered names, sorted, for error messages.
func engineNames() string {
	names := make([]string, 0, len(engines))
	for name := range engines {
		names = append(names, name)
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// engineName returns the model's engine name. When `engine` is unset, a
// model with raw `args` is generic (llama-switch cannot tell what it runs)
// and any other model is llama-server.
func (m *ModelConfig) engineName() string {
	switch {
	case m.Engine != "":
		return m.Engine
	case len(m.Args) > 0:
		return engineGeneric
	default:
		return engineLlamaServer
	}
}

// engine returns the model's engine. Config.Validate rejects unknown
// names; without validation they behave as generic.
func (m *ModelConfig) engine() Engine {
	if e, ok := engines[m.engineName()]; ok {
		return e
	}
	return engines[engineGeneric]
}

// ── Generic engine ───────────────────────────

// genericEngine runs any HTTP server from a raw `args` list and assumes
// nothing else about it. Other engines embed it for its defaults.
type genericEngine struct{}

func (genericEngine) Name() string { return engineGeneric }

func (genericEngine) ValidateModel(m *ModelConfig) error {
	if len(m.Args) == 0 {
		return fmt.Errorf("model %s has no args (required for engine %q)", m.ID, engineGeneric)
	}
	return nil
}

func (genericEngine) DefaultBinary(b *BackendConfig) string { return b.Binary }

func (genericEngine) BuildArgs(*ModelConfig, []string, int) []string { return nil }

func (genericEngine) DefaultHealthPath() string { return "/health" }

func (genericEngine) APIKeyEnv(*ModelConfig) string { return "" }

// MinVRAMMB is the size of the local model file, if `path` names one. It is
// unknown for a custom binary, whose path may mean something else.
func (genericEngine) MinVRAMMB(m *ModelConfig) int {
	if m.Path == "" || m.Binary != "" {
		return 0
	}
	return modelFileSizeMB(m)
}

func (genericEngine) PrepareRequest(_ *ServerConfig, _ *ModelConfig, _ string, body []byte) ([]byte, StreamRewriter) {
	return body, nil
}
