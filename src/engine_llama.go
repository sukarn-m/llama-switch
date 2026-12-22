package main

import (
	"fmt"
	"strconv"
	"strings"
)

// ── llama-server engine ──────────────────────

// llamaServerEngine runs llama.cpp's llama-server (or a build of it).
type llamaServerEngine struct{ genericEngine }

func (llamaServerEngine) Name() string { return engineLlamaServer }

// unconfirmed reports whether the model got this engine only by default
// while naming its own binary. That binary is given llama-server flags, but
// it may be a wrapper or another program, so the path, API key and
// file-size rules are not applied. Setting `engine: llama-server` opts in.
func (llamaServerEngine) unconfirmed(m *ModelConfig) bool {
	return m.Engine == "" && m.Binary != ""
}

func (e llamaServerEngine) ValidateModel(m *ModelConfig) error {
	if m.Path == "" && len(m.Args) == 0 && !e.unconfirmed(m) {
		return fmt.Errorf("model %s has empty path (required for llama-server models)", m.ID)
	}
	return nil
}

// APIKeyEnv uses the environment rather than --api-key on the command line:
// argv is world-readable through ps, a process environment is not.
func (e llamaServerEngine) APIKeyEnv(m *ModelConfig) string {
	if e.unconfirmed(m) {
		return ""
	}
	return "LLAMA_API_KEY"
}

// MinVRAMMB is the size of the .gguf file: the weights alone exceed it.
func (e llamaServerEngine) MinVRAMMB(m *ModelConfig) int {
	if m.Path == "" || e.unconfirmed(m) {
		return 0
	}
	return modelFileSizeMB(m)
}

// PrepareRequest turns on the prompt-progress keepalive (promptprogress.go).
func (llamaServerEngine) PrepareRequest(s *ServerConfig, _ *ModelConfig, path string, body []byte) ([]byte, StreamRewriter) {
	return preparePromptProgress(s, path, body)
}

// ── Argument building ────────────────────────

func (llamaServerEngine) BuildArgs(m *ModelConfig, common []string, port int) []string {
	args := []string{"-m", expand(m.Path)}

	if m.Mmproj != "" {
		args = append(args, "--mmproj", expand(m.Mmproj))
	}
	if m.Name != "" {
		args = append(args, "--alias", m.Name)
	}
	args = append(args, "-c", strconv.Itoa(m.ContextSize))
	if m.Parallel != 0 {
		args = append(args, "--parallel", strconv.Itoa(m.Parallel))
	}
	if len(m.Devices) > 0 {
		args = append(args, "--device", strings.Join(m.Devices, ","))
	}
	if m.TensorSplit != "" {
		args = append(args, "--tensor-split", m.TensorSplit)
	}
	if m.CtxCheckpoints != 0 {
		args = append(args, "--ctx-checkpoints", strconv.Itoa(m.CtxCheckpoints))
	}
	if m.CacheRAM != nil {
		args = append(args, "--cache-ram", strconv.Itoa(*m.CacheRAM))
	}

	// Dynamic host/port (always loopback for backend)
	args = append(args, "--host", "127.0.0.1", "--port", strconv.Itoa(port))

	// Common args from config, minus any flag the model overrides in
	// extra_args (llama-server warns when a flag is repeated).
	args = append(args, dropOverriddenArgs(common, m.ExtraArgs)...)

	// Model-specific extra args
	args = append(args, m.ExtraArgs...)

	return args
}

// argFlagName reports whether tok is a command-line flag and returns its
// name without any "=value" suffix. Negative numbers ("-1") are values, not
// flags.
func argFlagName(tok string) (string, bool) {
	if !strings.HasPrefix(tok, "-") || len(tok) == 1 {
		return "", false
	}
	if _, err := strconv.ParseFloat(tok, 64); err == nil {
		return "", false
	}
	if i := strings.IndexByte(tok, '='); i > 0 {
		tok = tok[:i]
	}
	return tok, true
}

// dropOverriddenArgs returns common with every flag (and its values) removed
// that also appears in override, so a per-model extra_args flag replaces the
// backend-level common_args one instead of being passed twice. A flag's values
// are the tokens that follow it up to the next flag.
func dropOverriddenArgs(common, override []string) []string {
	overridden := map[string]bool{}
	for _, tok := range override {
		if name, ok := argFlagName(tok); ok {
			overridden[name] = true
		}
	}
	if len(overridden) == 0 {
		return common
	}
	out := make([]string, 0, len(common))
	skipping := false
	for _, tok := range common {
		if name, ok := argFlagName(tok); ok {
			skipping = overridden[name]
		}
		if !skipping {
			out = append(out, tok)
		}
	}
	return out
}
