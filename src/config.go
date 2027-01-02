package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// ── Config types ─────────────────────────────

type Config struct {
	Server  ServerConfig  `yaml:"server"`
	Backend BackendConfig `yaml:"backend"`
	Models  []ModelConfig `yaml:"models"`
}

type ServerConfig struct {
	Host                 string `yaml:"host"`
	Port                 int    `yaml:"port"`
	BackendPortStart     int    `yaml:"backend_port_start"`
	BackendPortEnd       int    `yaml:"backend_port_end"`
	MaxModels            int    `yaml:"max_models"`
	// MaxModelsPerType limits the loaded models of one type (ModelType),
	// inside MaxModels, e.g. {chat: 1, tts: 1, stt: 1}.
	MaxModelsPerType map[string]int `yaml:"max_models_per_type"`
	IdleTimeoutMinutes   int    `yaml:"idle_timeout_minutes"`
	HealthTimeoutSeconds int    `yaml:"health_timeout_seconds"`
	SweepIntervalSeconds int    `yaml:"sweep_interval_seconds"`
	QueueMaxDepth         int    `yaml:"queue_max_depth"`
	QueueTimeoutSeconds   int    `yaml:"queue_timeout_seconds"`
	ProfileDrainSeconds   int    `yaml:"profile_drain_seconds"`
	ShutdownDrainSeconds  int    `yaml:"shutdown_drain_seconds"`

	// StreamPromptProgress asks llama-server for prompt-processing progress
	// on streamed chat requests and forwards it as an early opening chunk
	// plus SSE comments, so clients with a first-event timeout do not give
	// up on a long prompt (see promptprogress.go). Unset means true.
	StreamPromptProgress *bool `yaml:"stream_prompt_progress"`

	// ── Security ──
	//
	// APIKey, when set, is required on every endpoint except /health.
	// Clients send it as "Authorization: Bearer <key>" or "X-Api-Key: <key>".
	APIKey string `yaml:"api_key"`

	// CORSAllowOrigins is the list of browser origins allowed to call the
	// proxy. Entries are exact origins ("https://app.example"); "*" allows
	// any origin. An empty list means no browser origin is allowed.
	CORSAllowOrigins []string `yaml:"cors_allow_origins"`

	// CORSAllowCredentials sends Access-Control-Allow-Credentials: true.
	// Only meaningful with an explicit origin list — with "*" the concrete
	// origin is echoed back instead, since "*" is invalid with credentials.
	CORSAllowCredentials bool `yaml:"cors_allow_credentials"`

	// CORSPreflightMaxAge is the Access-Control-Max-Age value for
	// preflight responses, in seconds.
	CORSPreflightMaxAge int `yaml:"cors_preflight_max_age"`

	// ForwardPaths overrides the built-in list of backend paths the proxy
	// will forward. An empty list uses defaultForwardPaths.
	ForwardPaths []string `yaml:"forward_paths"`
}

type BackendConfig struct {
	Binary         string            `yaml:"binary"`
	Env            map[string]string `yaml:"env"`
	CommonArgs     []string          `yaml:"common_args"`
	Workdir        string            `yaml:"workdir"`
	NvidiaSMI      string            `yaml:"nvidia_smi"`
	CtxCheckpoints int               `yaml:"ctx_checkpoints"`
	CacheRAM       int               `yaml:"cache_ram"`

	// VRAMHeadroom is the free VRAM in MB that admission control keeps on
	// each GPU, by nvidia-smi index, for the desktop and other programs.
	// GPUs past the end of the list get none. Default: 1024 on GPU 0.
	VRAMHeadroom []int `yaml:"vram_headroom"`

	// APIKey, when set, is the credential the backends require. The proxy
	// passes it in the environment variable the model's engine names
	// (Engine.APIKeyEnv) and sends it on every request, so no other local
	// process can use a backend directly and bypass the proxy's routing
	// and VRAM management. Not applied when the engine names none.
	APIKey string `yaml:"api_key"`
}

type ModelConfig struct {
	ID             string   `yaml:"id"`
	Name           string   `yaml:"name"`
	Path           string   `yaml:"path"`
	Mmproj         string   `yaml:"mmproj"`
	ContextSize    int      `yaml:"context_size"`
	Parallel       int      `yaml:"parallel"`
	Devices        []string `yaml:"devices"`
	TensorSplit    string   `yaml:"tensor_split"`
	CtxCheckpoints int      `yaml:"ctx_checkpoints"`
	CacheRAM       *int     `yaml:"cache_ram"`
	ExtraArgs      []string `yaml:"extra_args"`

	// Engine names the kind of server this model runs on (see engine.go).
	// Unset means "generic" when Args is set, else "llama-server".
	Engine string `yaml:"engine"`

	// ── Per-model runtime override ──
	// When Binary is set, it overrides the engine's default binary.
	// When Args is set, it replaces the engine's generated command line
	// entirely. The {port} placeholder in each arg is replaced with the
	// dynamically assigned port.
	// HealthPath overrides the engine's health endpoint.
	// Env is merged on top of backend.env for per-model overrides.
	Binary     string            `yaml:"binary"`
	Args       []string          `yaml:"args"`
	HealthPath string            `yaml:"health_path"`
	Env        map[string]string `yaml:"env"`

	// Vision overrides image-input detection for the model lists. Unset:
	// a model accepts images iff Mmproj is set. Set it on models whose
	// raw Args load a vision projector (or to hide one).
	Vision *bool `yaml:"vision"`

	// InputModality and OutputModality override what the model lists report
	// (default: text, plus image with vision, in; text out), so that clients
	// can tell speech models from chat models.
	InputModality  []string `yaml:"input_modalities"`
	OutputModality []string `yaml:"output_modalities"`
	// Type is the kind of model (chat, tts, stt, embedding, ...) that
	// server.max_models_per_type counts. Unset: see ModelType.
	Type string `yaml:"type"`
	// PaceShortSpeech gives a text-to-speech model a speaking rate for short
	// texts. ZONOS3 often babbles on after a heading or a single word without.
	PaceShortSpeech bool `yaml:"pace_short_speech,omitempty"`
}

// InputModalities reports what the model accepts as input, for the
// /v1/models and /models catalogs: ["text","image"] for vision models,
// ["text"] otherwise.
func (m *ModelConfig) InputModalities() []string {
	if len(m.InputModality) > 0 {
		return m.InputModality
	}
	vision := m.Mmproj != ""
	if m.Vision != nil {
		vision = *m.Vision
	}
	if vision {
		return []string{"text", "image"}
	}
	return []string{"text"}
}

// OutputModalities reports what the model produces, for the same catalogs.
func (m *ModelConfig) OutputModalities() []string {
	if len(m.OutputModality) > 0 {
		return m.OutputModality
	}
	return []string{"text"}
}

// ModelType returns the kind of model: the configured type, else "tts" for one
// that puts out audio, "stt" for one that takes audio and no text, and "chat"
// for the rest.
func (m *ModelConfig) ModelType() string {
	switch {
	case m.Type != "":
		return m.Type
	case slices.Contains(m.OutputModalities(), "audio"):
		return "tts"
	case slices.Contains(m.InputModalities(), "audio") && !slices.Contains(m.InputModalities(), "text"):
		return "stt"
	}
	return "chat"
}

// displayName is the name clients use: Name, or the id without one.
func (m *ModelConfig) displayName() string {
	if m.Name != "" {
		return m.Name
	}
	return m.ID
}

// ── Path & env expansion ─────────────────────

// expand resolves ~ and $VAR in a string. Handles colon-separated
// path lists (each component is expanded independently).
func expand(s string) string {
	home, err := os.UserHomeDir()
	if err != nil {
		home = os.Getenv("HOME")
	}

	parts := strings.Split(s, ":")
	for i, part := range parts {
		switch {
		case part == "~":
			parts[i] = home
		case strings.HasPrefix(part, "~/"):
			parts[i] = filepath.Join(home, part[2:])
		}
		parts[i] = os.Expand(parts[i], os.Getenv)
	}

	if len(parts) == 1 {
		return parts[0]
	}
	return strings.Join(parts, ":")
}

// expandSecret resolves $VAR and ${VAR} references in a secret value.
//
// Unlike expand(), it does not treat ":" as a path-list separator and
// does not expand "~" — a secret is a single opaque token, and mangling
// it would change the credential.
func expandSecret(s string) string {
	return os.Expand(s, func(key string) string {
		if key == "" {
			return ""
		}
		return os.Getenv(key)
	})
}

// ── Loading ──────────────────────────────────

func LoadConfig(path string) (*Config, error) {
	path = expand(path)
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}

	// Apply defaults
	if cfg.Server.Port == 0 {
		cfg.Server.Port = 8080
	}
	if cfg.Server.Host == "" {
		cfg.Server.Host = "127.0.0.1"
	}
	if cfg.Server.BackendPortStart == 0 {
		cfg.Server.BackendPortStart = 8201
	}
	if cfg.Server.BackendPortEnd == 0 {
		cfg.Server.BackendPortEnd = 8299
	}
	if cfg.Server.MaxModels == 0 {
		cfg.Server.MaxModels = 2
	}
	if cfg.Server.IdleTimeoutMinutes == 0 {
		cfg.Server.IdleTimeoutMinutes = 60
	}
	if cfg.Server.HealthTimeoutSeconds == 0 {
		cfg.Server.HealthTimeoutSeconds = 180
	}
	if cfg.Server.SweepIntervalSeconds == 0 {
		cfg.Server.SweepIntervalSeconds = 15
	}
	if cfg.Server.QueueMaxDepth == 0 {
		cfg.Server.QueueMaxDepth = 64
	}
	if cfg.Server.QueueTimeoutSeconds == 0 {
		cfg.Server.QueueTimeoutSeconds = 600 // 10 minutes
	}
	if cfg.Server.ProfileDrainSeconds == 0 {
		cfg.Server.ProfileDrainSeconds = 60
	}
	if cfg.Server.ShutdownDrainSeconds == 0 {
		cfg.Server.ShutdownDrainSeconds = 120
	}
	if cfg.Backend.NvidiaSMI == "" {
		cfg.Backend.NvidiaSMI = "nvidia-smi"
	}
	if cfg.Backend.VRAMHeadroom == nil {
		cfg.Backend.VRAMHeadroom = []int{1024}
	}
	if cfg.Server.CORSPreflightMaxAge == 0 {
		cfg.Server.CORSPreflightMaxAge = 600
	}
	// The API keys may be given as $VAR so they can live in the
	// environment rather than in the config file.
	cfg.Server.APIKey = expandSecret(cfg.Server.APIKey)
	cfg.Backend.APIKey = expandSecret(cfg.Backend.APIKey)

	// Apply global ctx_checkpoints default to models that don't set their own.
	if cfg.Backend.CtxCheckpoints != 0 {
		for i := range cfg.Models {
			if cfg.Models[i].CtxCheckpoints == 0 {
				cfg.Models[i].CtxCheckpoints = cfg.Backend.CtxCheckpoints
			}
		}
	}

	// Apply global cache_ram default to models that don't set their own.
	// Uses *int so that an explicit 0 (disable) is distinguishable from
	// unset (inherit). When the backend default is 0 (unset), models with
	// no override get nothing — llama-server's own default (8192 MiB) applies.
	if cfg.Backend.CacheRAM != 0 {
		for i := range cfg.Models {
			if cfg.Models[i].CacheRAM == nil {
				cfg.Models[i].CacheRAM = &cfg.Backend.CacheRAM
			}
		}
	}

	return &cfg, nil
}

// Validate checks the config for logical errors and returns the first issue found.
func (c *Config) Validate() error {
	if c.Server.BackendPortStart >= c.Server.BackendPortEnd {
		return fmt.Errorf("backend_port_start (%d) must be less than backend_port_end (%d)",
			c.Server.BackendPortStart, c.Server.BackendPortEnd)
	}
	if c.Server.Port >= c.Server.BackendPortStart && c.Server.Port <= c.Server.BackendPortEnd {
		return fmt.Errorf("server port %d overlaps with backend port range %d-%d",
			c.Server.Port, c.Server.BackendPortStart, c.Server.BackendPortEnd)
	}
	if err := c.limits().validate(); err != nil {
		return err
	}
	for _, origin := range c.Server.CORSAllowOrigins {
		origin = strings.TrimSpace(origin)
		if origin == "" {
			continue
		}
		switch origin {
		case "*", "none", "localhost":
			continue
		}
		if !strings.Contains(origin, "://") {
			return fmt.Errorf("cors_allow_origins entry %q must be a full origin (scheme://host[:port]), \"*\", \"none\" or \"localhost\"", origin)
		}
	}
	for _, p := range c.Server.ForwardPaths {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if !strings.HasPrefix(p, "/") {
			return fmt.Errorf("forward_paths entry %q must start with \"/\"", p)
		}
	}
	seenID := make(map[string]bool, len(c.Models))
	seenModel := make(map[string]bool, len(c.Models))
	for i := range c.Models {
		m := &c.Models[i]
		if m.ID == "" {
			return fmt.Errorf("model at index %d has empty id", i)
		}
		if seenID[m.ID] {
			return fmt.Errorf("duplicate model id: %s", m.ID)
		}
		seenID[m.ID] = true
		if m.Type != "" && !modelTypeRE.MatchString(m.Type) {
			return fmt.Errorf("model %s has invalid type %q (lower-case letters, digits, - and _)", m.ID, m.Type)
		}

		if _, ok := engines[m.engineName()]; !ok {
			return fmt.Errorf("model %s has unknown engine %q (known: %s)", m.ID, m.Engine, engineNames())
		}
		if err := m.engine().ValidateModel(m); err != nil {
			return err
		}

		if m.Name != "" {
			if seenModel[m.Name] {
				return fmt.Errorf("duplicate model display name: %s", m.Name)
			}
			seenModel[m.Name] = true
		}
	}
	return nil
}

// FindModel looks up a model by ID (exact match) or by display name
// (case-insensitive, covering the former alias behavior).
func (c *Config) FindModel(id string) *ModelConfig {
	for i := range c.Models {
		m := &c.Models[i]
		if m.ID == id {
			return m
		}
		if m.Name != "" && strings.EqualFold(m.Name, id) {
			return m
		}
	}
	return nil
}

// setEnv returns env with the given variable set to value, replacing any
// existing entry for that name. The result preserves the original
// ordering of unrelated variables.
func setEnv(env []string, name, value string) []string {
	prefix := name + "="
	out := make([]string, 0, len(env)+1)
	replaced := false
	for _, e := range env {
		if strings.HasPrefix(e, prefix) {
			if !replaced {
				out = append(out, prefix+value)
				replaced = true
			}
			continue
		}
		out = append(out, e)
	}
	if !replaced {
		out = append(out, prefix+value)
	}
	return out
}

// ── Argument building ────────────────────────

// BuildArgs constructs the CLI args for launching this model's backend.
// If m.Args (the "args" YAML field) is set, it is used verbatim (after
// expansion and {port} substitution). Otherwise the model's engine builds
// them from the individual model fields.
func (m *ModelConfig) BuildArgs(common []string, port int) []string {
	// Raw args mode: use the args list directly, substituting {port}.
	if len(m.Args) > 0 {
		args := make([]string, 0, len(m.Args))
		for _, a := range m.Args {
			a = expand(a)
			a = strings.ReplaceAll(a, "{port}", strconv.Itoa(port))
			args = append(args, a)
		}
		return args
	}

	return m.engine().BuildArgs(m, common, port)
}

// ResolveBinary returns the binary path to use for this model. If the
// model has a per-model Binary override, it is used (with expansion and
// PATH lookup). Otherwise the engine's default binary is resolved.
func (m *ModelConfig) ResolveBinary(b *BackendConfig) (string, error) {
	if m.Binary != "" {
		return lookupBinary(m.Binary)
	}
	return lookupBinary(m.engine().DefaultBinary(b))
}

// HealthEndpoint returns the health check path for this model, defaulting
// to the engine's if not overridden.
func (m *ModelConfig) HealthEndpoint() string {
	if m.HealthPath != "" {
		return m.HealthPath
	}
	return m.engine().DefaultHealthPath()
}

// BuildModelEnv constructs the full environment for the backend process,
// starting from the current environment, overlaying backend-level env
// vars, and finally overlaying per-model env vars. Per-model env takes
// precedence over backend env, which takes precedence over the OS env.
func (m *ModelConfig) BuildModelEnv(b *BackendConfig) []string {
	envMap := make(map[string]string)
	for _, e := range os.Environ() {
		if idx := strings.IndexByte(e, '='); idx >= 0 {
			envMap[e[:idx]] = e[idx+1:]
		}
	}
	// Backend env (lower priority)
	for k, v := range b.Env {
		envMap[k] = expand(v)
	}
	// Per-model env (higher priority)
	for k, v := range m.Env {
		envMap[k] = expand(v)
	}

	env := make([]string, 0, len(envMap))
	for k, v := range envMap {
		env = append(env, k+"="+v)
	}
	return env
}

// ResolveBinary returns the backend-level binary path.
func (b *BackendConfig) ResolveBinary() (string, error) {
	return lookupBinary(b.Binary)
}

// lookupBinary expands a binary path, checking PATH if it is not absolute.
func lookupBinary(bin string) (string, error) {
	bin = expand(bin)
	if filepath.IsAbs(bin) {
		return bin, nil
	}
	return exec.LookPath(bin)
}
