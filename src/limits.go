package main

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// ── Load limits ──────────────────────────────
//
// How many models may be loaded at once, in total and per model type. They
// come from config.yaml and can be changed while the service runs (PUT
// /admin/limits), which also writes them back to config.yaml, so that the
// file stays the single source of truth.

// Limits bounds the number of loaded models. A type without an entry in
// PerType is bounded by MaxModels alone.
type Limits struct {
	MaxModels int            `json:"max_models"`
	PerType   map[string]int `json:"max_models_per_type"`
}

// maxLimit is far above what any machine can hold; it catches typing errors.
const maxLimit = 1000

var modelTypeRE = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,31}$`)

func (l Limits) validate() error {
	if l.MaxModels < 1 || l.MaxModels > maxLimit {
		return fmt.Errorf("max_models must be between 1 and %d, got %d", maxLimit, l.MaxModels)
	}
	for _, typ := range slices.Sorted(maps.Keys(l.PerType)) {
		if !modelTypeRE.MatchString(typ) {
			return fmt.Errorf("max_models_per_type: %q is not a valid model type (lower-case letters, digits, - and _)", typ)
		}
		if n := l.PerType[typ]; n < 1 || n > maxLimit {
			return fmt.Errorf("max_models_per_type: the limit for %s must be between 1 and %d, got %d", typ, maxLimit, n)
		}
	}
	return nil
}

func (c *Config) limits() Limits {
	return Limits{MaxModels: c.Server.MaxModels, PerType: c.Server.MaxModelsPerType}
}

// limitsLocked returns the limits in force. Caller must hold bm.mu.
func (bm *BackendManager) limitsLocked() Limits {
	if bm.limits != nil {
		return *bm.limits
	}
	return bm.cfg.limits()
}

// Limits returns the limits in force. The map must not be changed.
func (bm *BackendManager) Limits() Limits {
	bm.mu.RLock()
	defer bm.mu.RUnlock()
	return bm.limitsLocked()
}

// LimitsChange is an edit of the limits: a field or type that is left out
// keeps its value, and a type set to null loses its limit.
type LimitsChange struct {
	MaxModels *int            `json:"max_models"`
	PerType   map[string]*int `json:"max_models_per_type"`
}

func (c LimitsChange) apply(l Limits) Limits {
	if c.MaxModels != nil {
		l.MaxModels = *c.MaxModels
	}
	l.PerType = maps.Clone(l.PerType)
	for typ, n := range c.PerType {
		if n == nil {
			delete(l.PerType, typ)
			continue
		}
		if l.PerType == nil {
			l.PerType = map[string]int{}
		}
		l.PerType[typ] = *n
	}
	return l
}

// SetLimits changes the limits in the config file and then applies what the
// file now says, so that a limit edited there by hand since the start is kept
// and comes into force too. If the file cannot be updated nothing changes.
// Models already loaded stay loaded; a lower limit takes effect at the next
// load.
func (bm *BackendManager) SetLimits(c LimitsChange) error {
	// Serializes the read-edit-write of the file without holding bm.mu.
	bm.limitsFileMu.Lock()
	defer bm.limitsFileMu.Unlock()
	l, err := saveLimits(bm.configPath, c)
	if err != nil {
		return err
	}

	bm.mu.Lock()
	defer bm.mu.Unlock()
	bm.limits = &l
	bm.signalCapacityLocked() // a request may fit now
	bm.logger.Printf("limits changed: max_models=%d max_models_per_type=%s", l.MaxModels, formatPerType(l.PerType))
	return nil
}

// limitsSaveError is a failure to update the config file, as opposed to
// limits that are not valid.
type limitsSaveError struct{ err error }

func (e *limitsSaveError) Error() string { return "config file not updated: " + e.err.Error() }
func (e *limitsSaveError) Unwrap() error { return e.err }

// saveLimits changes the limits in the config file, replacing it atomically,
// and returns the limits it then holds. An error is a *limitsSaveError unless
// the new limits are not valid.
func saveLimits(path string, c LimitsChange) (Limits, error) {
	fail := func(err error) (Limits, error) { return Limits{}, &limitsSaveError{err} }
	if path == "" {
		return fail(errors.New("no config file"))
	}
	path, err := filepath.EvalSymlinks(expand(path)) // keep a symlinked config a symlink
	if err != nil {
		return fail(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		return fail(err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		return fail(err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		return fail(err)
	}
	l := c.apply(cfg.limits())
	if err := l.validate(); err != nil {
		return Limits{}, err
	}
	after, err := editLimits(before, l)
	if err != nil {
		return fail(err)
	}
	if !bytes.Equal(before, after) {
		if err := replaceFile(path, after, info.Mode().Perm()); err != nil {
			return fail(err)
		}
	}
	return l, nil
}

func replaceFile(path string, data []byte, perm fs.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".config-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // fails once renamed
	_, err = tmp.Write(data)
	err = errors.Join(err, tmp.Chmod(perm), tmp.Sync(), tmp.Close())
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// editLimits returns the config text with the limits set. It changes only
// the lines of the two settings: re-encoding the YAML would reformat a file
// whose comments and layout are kept by hand. The result is parsed again and
// refused if anything but the limits changed.
func editLimits(data []byte, l Limits) ([]byte, error) {
	var want Config
	if err := yaml.Unmarshal(data, &want); err != nil {
		return nil, err
	}
	if want.Server.MaxModels == l.MaxModels && maps.Equal(want.Server.MaxModelsPerType, l.PerType) {
		return data, nil
	}

	lines := strings.Split(string(data), "\n")
	lines, err := setServerKey(lines, "max_models", strconv.Itoa(l.MaxModels), "")
	if err != nil {
		return nil, err
	}
	perType := ""
	if len(l.PerType) > 0 {
		perType = formatPerType(l.PerType)
	}
	lines, err = setServerKey(lines, "max_models_per_type", perType, "max_models")
	if err != nil {
		return nil, err
	}
	out := []byte(strings.Join(lines, "\n"))

	want.Server.MaxModels = l.MaxModels
	want.Server.MaxModelsPerType = l.PerType
	if len(l.PerType) == 0 {
		want.Server.MaxModelsPerType = nil
	}
	var got Config
	if err := yaml.Unmarshal(out, &got); err != nil || !reflect.DeepEqual(got, want) {
		return nil, errors.New("max_models is written in a way that cannot be edited automatically; change it by hand")
	}
	return out, nil
}

// formatPerType renders the limits as a one-line YAML mapping.
func formatPerType(perType map[string]int) string {
	parts := make([]string, 0, len(perType))
	for _, typ := range slices.Sorted(maps.Keys(perType)) {
		parts = append(parts, fmt.Sprintf("%s: %d", typ, perType[typ]))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// setServerKey sets one key of the "server" mapping to a one-line value, or
// removes the key if value is empty. A new key goes below the key named
// after, or first in the mapping.
func setServerKey(lines []string, key, value, after string) ([]string, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal([]byte(strings.Join(lines, "\n")), &doc); err != nil {
		return nil, err
	}
	if len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return nil, errors.New("the config file is not a mapping")
	}
	root := doc.Content[0]
	at := mappingIndex(root, "server")
	if at < 0 {
		if value == "" {
			return lines, nil
		}
		return slices.Insert(lines, root.Content[0].Line-1, "server:", "  "+key+": "+value, ""), nil
	}
	server := root.Content[at+1]
	if server.Kind != yaml.MappingNode || server.Style&yaml.FlowStyle != 0 || len(server.Content) == 0 {
		return nil, errors.New("the server section is not a block of settings; change it by hand")
	}
	indent := strings.Repeat(" ", server.Content[0].Column-1)

	i := mappingIndex(server, key)
	if i < 0 {
		if value == "" {
			return lines, nil
		}
		line := server.Content[0].Line - 1
		if j := mappingIndex(server, after); j >= 0 {
			line = server.Content[j].Line
		}
		return slices.Insert(lines, line, indent+key+": "+value), nil
	}

	k, v := server.Content[i], server.Content[i+1]
	if v.Kind == yaml.ScalarNode && v.Line == k.Line && value != "" {
		// Replace the value alone, keeping the comment behind it.
		line := lines[v.Line-1]
		start := v.Column - 1
		if start+len(v.Value) <= len(line) && line[start:start+len(v.Value)] == v.Value {
			lines[v.Line-1] = line[:start] + value + line[start+len(v.Value):]
			return lines, nil
		}
	}

	// The entry ends before the next key, less the blank and comment lines
	// above that key.
	end := len(lines)
	if i+2 < len(server.Content) {
		end = server.Content[i+2].Line - 1
	} else if at+2 < len(root.Content) {
		end = root.Content[at+2].Line - 1
	}
	for end > k.Line {
		text := strings.TrimSpace(lines[end-1])
		if text != "" && !strings.HasPrefix(text, "#") {
			break
		}
		end--
	}
	var with []string
	if value != "" {
		line := indent + key + ": " + value
		if c := k.LineComment + v.LineComment; c != "" {
			line += "  " + c
		}
		with = []string{line}
	}
	return slices.Replace(lines, k.Line-1, end, with...), nil
}

// mappingIndex returns the index of key in a mapping node's Content, or -1.
func mappingIndex(m *yaml.Node, key string) int {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return i
		}
	}
	return -1
}
