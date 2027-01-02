package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"strings"
	"time"
)

// ProxyServer is the HTTP server that clients connect to.
type ProxyServer struct {
	cfg    *Config
	bm     *BackendManager
	srv    *http.Server
	client *http.Client // shared client for backend requests
}

func NewProxyServer(cfg *Config, bm *BackendManager) *ProxyServer {
	ps := &ProxyServer{
		cfg: cfg,
		bm:  bm,
		client: &http.Client{
			Timeout:   0, // no timeout — streaming and long inference
			Transport: backendTransport(),
		},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", ps.handle)
	ps.srv = &http.Server{
		Handler:           mux,
		ReadTimeout:       0,                // streaming bodies can be long-lived
		WriteTimeout:      0,                // streaming responses can be long-lived
		ReadHeaderTimeout: 10 * time.Second, // prevents slowloris
	}
	return ps
}

// backendTransport is http.DefaultTransport for loopback use: it does not ask
// for gzip on the client's behalf, which would only cost time and could change
// the response the client sees.
func backendTransport() *http.Transport {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Proxy = nil
	t.DisableCompression = true
	return t
}

func (ps *ProxyServer) ListenAndServe() error {
	addr := fmt.Sprintf("%s:%d", ps.cfg.Server.Host, ps.cfg.Server.Port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	return ps.srv.Serve(ln)
}

func (ps *ProxyServer) Shutdown() {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ps.srv.Shutdown(ctx)
}

// ── Request handling ─────────────────────────

func (ps *ProxyServer) handle(w http.ResponseWriter, r *http.Request) {
	// Security middleware, in order:
	//   1. CORS preflight is answered here and never forwarded upstream.
	//   2. The client API key gates every endpoint but /health.
	//   3. A disallowed Origin on a state-changing request is refused.
	if ps.applyCORS(w, r) {
		return
	}
	if !ps.authenticate(w, r) {
		return
	}
	if !ps.checkOrigin(w, r) {
		return
	}
	if r.URL.Path == "/" || r.URL.Path == "/health" {
		ps.handleHealth(w, r)
		return
	}
	if r.URL.Path == "/v1/models" {
		ps.handleV1Models(w, r)
		return
	}
	if r.URL.Path == "/models" && r.Method == "GET" {
		ps.handleModels(w, r)
		return
	}
	if r.URL.Path == "/models/load" && r.Method == "POST" {
		ps.handleModelLoad(w, r)
		return
	}
	if r.URL.Path == "/models/unload" && r.Method == "POST" {
		ps.handleModelUnload(w, r)
		return
	}
	if r.URL.Path == "/v1/loaded" {
		ps.handleLoaded(w, r)
		return
	}
	if r.URL.Path == "/admin/state" && r.Method == "GET" {
		ps.handleAdminState(w, r)
		return
	}
	if r.URL.Path == "/admin/limits" && r.Method == "PUT" {
		ps.handleAdminLimits(w, r)
		return
	}
	if r.URL.Path == "/admin/profile" && r.Method == "POST" {
		ps.handleAdminProfile(w, r)
		return
	}
	ps.handleProxy(w, r)
}

func (ps *ProxyServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"status": "ok"})
}

// handleLoaded returns just the loaded models (legacy endpoint).
func (ps *ProxyServer) handleLoaded(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	loaded := ps.bm.LoadedBackends()
	data := make([]map[string]any, 0, len(loaded))
	for _, b := range loaded {
		entry := map[string]any{
			"id":        b.ID,
			"status":    "loaded",
			"in_flight": b.InFlight(),
		}
		if mc := ps.cfg.FindModel(b.ID); mc != nil {
			entry["id"] = mc.Name
			entry["engine"] = mc.engine().Name()
		}
		if last := b.lastRequest(); !last.IsZero() {
			entry["idle_seconds"] = int(time.Since(last).Seconds())
		}
		data = append(data, entry)
	}
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (ps *ProxyServer) handleV1Models(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	loaded := ps.bm.LoadedModelsSet()
	models := make([]map[string]any, 0, len(ps.cfg.Models))
	for _, m := range ps.cfg.Models {
		statusVal := "unloaded"
		if loaded[m.ID] {
			statusVal = "loaded"
		}
		entry := map[string]any{
			"id":       m.Name,
			"object":   "model",
			"created":  0,
			"owned_by": "llama-switch",
			"status":   map[string]any{"value": statusVal},

			"input_modalities":  m.InputModalities(),
			"output_modalities": m.OutputModalities(),
			"type":              m.ModelType(),
		}
		if m.Parallel > 0 {
			entry["parallel"] = m.Parallel // requests answered at the same time
		}
		if n := m.ContextPerSlot(); n > 0 {
			entry["context_length"] = n
		}
		models = append(models, entry)
	}
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   models,
	})
}

func (ps *ProxyServer) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	loaded := ps.bm.LoadedModelsSet()
	data := make([]map[string]any, 0, len(ps.cfg.Models))
	for _, m := range ps.cfg.Models {
		statusVal := "unloaded"
		if loaded[m.ID] {
			statusVal = "loaded"
		}
		entry := map[string]any{
			"id":     m.Name,
			"path":   expand(m.Path),
			"status": map[string]any{"value": statusVal},

			"input_modalities":  m.InputModalities(),
			"output_modalities": m.OutputModalities(),
			"type":              m.ModelType(),
		}
		if m.Parallel > 0 {
			entry["parallel"] = m.Parallel // requests answered at the same time
		}
		if n := m.ContextPerSlot(); n > 0 {
			entry["context_length"] = n
		}
		data = append(data, entry)
	}
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (ps *ProxyServer) handleModelLoad(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20) // 1 MB
	body, err := io.ReadAll(r.Body)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	var req struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &req); err != nil || req.Model == "" {
		writeJSONError(w, http.StatusBadRequest, "missing or invalid 'model' field")
		return
	}

	if ps.cfg.FindModel(req.Model) == nil {
		writeJSONError(w, http.StatusBadRequest, "unknown model: "+req.Model)
		return
	}

	if ps.bm.IsDraining() {
		w.Header().Set("Retry-After", "60")
		writeJSONError(w, http.StatusServiceUnavailable,
			"service is profiling models, please retry later")
		return
	}

	b, err := ps.bm.EnsureLoaded(req.Model)
	if err != nil {
		w.Header().Set("Retry-After", "30")
		writeJSONError(w, http.StatusServiceUnavailable,
			fmt.Sprintf("failed to load model %s: %v", req.Model, err))
		return
	}
	// EnsureLoaded incremented in-flight; this endpoint isn't forwarding
	// a request, so decrement immediately.
	b.InFlightDone()
	ps.bm.SignalCapacity()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"success": true})
}

func (ps *ProxyServer) handleModelUnload(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20) // 1 MB
	body, err := io.ReadAll(r.Body)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	var req struct {
		Model string `json:"model"`
		Force bool   `json:"force"`
	}
	if err := json.Unmarshal(body, &req); err != nil || req.Model == "" {
		writeJSONError(w, http.StatusBadRequest, "missing or invalid 'model' field")
		return
	}

	if ps.cfg.FindModel(req.Model) == nil {
		writeJSONError(w, http.StatusBadRequest, "unknown model: "+req.Model)
		return
	}

	// Check if loaded first, so we distinguish "not loaded" from real errors
	if !ps.bm.IsLoaded(req.Model) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"success": true, "note": "model was not loaded"})
		return
	}

	err = ps.bm.StopModel(req.Model, req.Force,
		fmt.Sprintf("unload requested via /models/unload by %s (force=%v)", r.RemoteAddr, req.Force))
	if err != nil {
		if strings.Contains(err.Error(), "active request(s)") {
			writeJSONError(w, http.StatusConflict,
				fmt.Sprintf("failed to unload model %s: %v", req.Model, err))
		} else {
			writeJSONError(w, http.StatusInternalServerError,
				fmt.Sprintf("failed to unload model %s: %v", req.Model, err))
		}
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"success": true})
}

func writeJSONError(w http.ResponseWriter, code int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{
		"success": false,
		"error":   message,
	})
}

// handleAdminProfile triggers VRAM profiling on the running service.
// It drains active requests, evicts all backends, profiles each model
// one at a time, and streams progress as SSE events. The service is
// unavailable for proxied requests during profiling.
func (ps *ProxyServer) handleAdminProfile(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSONError(w, http.StatusInternalServerError, "streaming not supported")
		return
	}

	force := r.URL.Query().Get("force") == "true"

	progress := func(format string, args ...any) {
		fmt.Fprintf(w, "data: "+format+"\n\n", args...)
		flusher.Flush()
	}

	progress("Profiling VRAM for %d models (one at a time)", len(ps.cfg.Models))

	_, err := ps.bm.ProfileModels(force, progress)
	if err != nil {
		progress("Profiling error: %v", err)
		return
	}
}

// ── Core proxy logic ─────────────────────────

func (ps *ProxyServer) handleProxy(w http.ResponseWriter, r *http.Request) {
	// Only known inference endpoints may be forwarded to a backend.
	// llama.cpp's administrative surface (/props, /slots, /lora-adapters,
	// /cors-proxy, /tools, /metrics) is not reachable through the proxy.
	if !ps.cfg.forwardPathAllowed(r.URL.Path) {
		writeJSONError(w, http.StatusForbidden,
			fmt.Sprintf("path %s is not available through llama-switch", r.URL.Path))
		return
	}

	// Limit request body size (SEC-1)
	r.Body = http.MaxBytesReader(w, r.Body, 100<<20) // 100 MB

	var bodyBytes []byte
	var err error
	if r.Body != nil {
		bodyBytes, err = readAllSized(r.Body, r.ContentLength)
		if err != nil {
			var mbe *http.MaxBytesError
			if errors.As(err, &mbe) {
				http.Error(w, "request body too large (100MB limit)", http.StatusRequestEntityTooLarge)
			} else {
				http.Error(w, "failed to read request body", http.StatusBadRequest)
			}
			return
		}
		r.Body.Close()
	}

	modelID, err := requestModel(r.Header.Get("Content-Type"), bodyBytes)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("could not determine model: %v", err))
		return
	}

	mc := ps.cfg.FindModel(modelID)
	if mc == nil {
		writeJSONError(w, http.StatusBadRequest,
			fmt.Sprintf("unknown model: %s. Use GET /v1/models to list available models.", modelID))
		return
	}

	// During profiling/maintenance, reject proxied requests
	if ps.bm.IsDraining() {
		w.Header().Set("Retry-After", "60")
		writeJSONError(w, http.StatusServiceUnavailable,
			"service is profiling models, please retry later")
		return
	}

	backend, err := ps.bm.EnsureLoaded(modelID)
	if err != nil {
		w.Header().Set("Retry-After", "30")
		writeJSONError(w, http.StatusServiceUnavailable,
			fmt.Sprintf("failed to load model %s: %v", modelID, err))
		return
	}

	backend.Touch()
	// In-flight was already incremented by EnsureLoaded to protect the
	// backend during the gap between loading and forwarding. handleProxy
	// owns the decrement via defer.
	defer func() {
		backend.Touch() // idle time counts from the end of a request
		backend.InFlightDone()
		ps.bm.SignalCapacity()
	}()

	// Check if this model has a registered handler for response post-processing
	handler := NewModelHandler(modelID)
	if handler != nil {
		ps.forwardWithHandler(w, r, bodyBytes, backend, handler)
		return
	}

	ps.forward(w, r, bodyBytes, backend)
}

// forward proxies the request to the backend. Always uses the streaming
// path (flush after each write) so SSE works regardless of how the client
// formatted the JSON body. (HTTP-1 fix)
func (ps *ProxyServer) forward(w http.ResponseWriter, r *http.Request, bodyBytes []byte, backend *Backend) {
	target := backend.BaseURL() + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}

	// Let the model's engine adapt the request and its response stream.
	var rewriter StreamRewriter
	var adapted AdaptedRequest
	if mc := ps.cfg.FindModel(backend.ID); mc != nil {
		if a, ok := mc.engine().(RequestAdapter); ok {
			var err error
			adapted, err = a.AdaptRequest(r.Context(), mc, r.URL.Path, r.Header.Get("Content-Type"), bodyBytes)
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, err.Error())
				return
			}
			bodyBytes = adapted.Body
		}
		bodyBytes, rewriter = mc.engine().PrepareRequest(&ps.cfg.Server, mc, r.URL.Path, bodyBytes)
	}

	proxyReq, err := http.NewRequestWithContext(r.Context(), r.Method, target, bytes.NewReader(bodyBytes))
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to create request: %v", err), http.StatusInternalServerError)
		return
	}

	// Copy headers (except hop-by-hop)
	for key, values := range r.Header {
		if isHopByHop(key) {
			continue
		}
		for _, v := range values {
			proxyReq.Header.Add(key, v)
		}
	}
	if adapted.ContentType != "" {
		proxyReq.Header.Set("Content-Type", adapted.ContentType)
	}
	// Forward the original Host (HTTP-2 fix: use proxyReq.Host, not Header.Set)
	proxyReq.Host = r.Host

	// Authenticate to the backend with the backend's own API key. The
	// client's Authorization header is dropped: it is the proxy's
	// credential, and the backend would otherwise reject it as an
	// invalid backend key.
	ps.prepareBackendRequest(proxyReq, backend)

	// Add forwarding headers (HTTP-3)
	// Append to X-Forwarded-For instead of overwriting (BUG-R2-5)
	if prior := r.Header.Get("X-Forwarded-For"); prior != "" {
		proxyReq.Header.Set("X-Forwarded-For", prior+", "+r.RemoteAddr)
	} else {
		proxyReq.Header.Set("X-Forwarded-For", r.RemoteAddr)
	}
	proxyReq.Header.Set("X-Forwarded-Proto", "http")

	// Use shared client (HTTP-4 fix)
	resp, err := ps.client.Do(proxyReq)
	if err != nil {
		http.Error(w, fmt.Sprintf("backend request failed: %v", err), http.StatusBadGateway)
		return
	}
	defer func() { resp.Body.Close() }() // adapted.Response may replace the body
	if adapted.Response != nil {
		if err := adapted.Response(r.Context(), resp); err != nil {
			writeJSONError(w, http.StatusBadGateway, err.Error())
			return
		}
	}

	// Copy response headers, minus hop-by-hop and CORS headers.
	// The backend's Access-Control-* headers are dropped: CORS is decided
	// by the proxy (see security.go), so the backend must not be able to
	// widen the policy or emit a contradictory second header.
	for key, values := range resp.Header {
		if isHopByHop(key) {
			continue
		}
		if isBackendCORSHeader(key) {
			continue
		}
		for _, v := range values {
			w.Header().Add(key, v)
		}
	}

	w.WriteHeader(resp.StatusCode)

	// SSE streams token chunks that are typically far smaller than any read
	// buffer. A fixed-size Read + Flush loop forwards data as it arrives,
	// which is correct, but flushes per Read syscall rather than per event.
	// Use a line scanner for SSE so every complete event (delimited by a
	// blank line) is forwarded as one write+flush. Non-SSE responses
	// (JSON bodies, downloads) use a plain 32 KB copy.
	flusher, _ := w.(http.Flusher)
	if flusher != nil && strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") {
		streamSSE(w, resp.Body, flusher, rewriter)
		return
	}
	io.Copy(w, resp.Body) // client disconnect aborts via write error
}

// streamSSE copies an SSE stream from src to w line by line, flushing
// after every blank line (end of an SSE event). Trailing partial data is
// flushed when the stream ends. Returns on client write error. A non-nil
// rewriter is applied to every complete line; nil passes the stream
// through unchanged.
func streamSSE(w http.ResponseWriter, src io.Reader, flusher http.Flusher, rewriter StreamRewriter) {
	br := bufio.NewReaderSize(src, 4096)
	for {
		chunk, err := br.ReadString('\n')
		if rewriter != nil && err == nil {
			chunk = rewriter.rewrite(chunk)
		}
		if chunk != "" {
			if _, werr := io.WriteString(w, chunk); werr != nil {
				return // client disconnected
			}
			// A blank line terminates an SSE event.
			if chunk == "\n" || chunk == "\r\n" {
				flusher.Flush()
			}
		}
		if err != nil {
			flusher.Flush() // flush any trailing partial line
			return
		}
	}
}

// forwardWithHandler proxies the request to the backend, then passes
// the response through the model handler for post-processing. The handler
// reads the full response, transforms it, and returns a modified JSON body.
// Streaming responses are converted to non-streaming (the handler needs
// the complete output to process it correctly).
func (ps *ProxyServer) forwardWithHandler(w http.ResponseWriter, r *http.Request, bodyBytes []byte, backend *Backend, handler ModelHandler) {
	target := backend.BaseURL() + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}

	// Force non-streaming by removing "stream":true from the request body.
	// The handler needs the complete response to process it.
	modifiedBody := forceNonStream(bodyBytes)

	proxyReq, err := http.NewRequestWithContext(r.Context(), r.Method, target, bytes.NewReader(modifiedBody))
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to create request: %v", err), http.StatusInternalServerError)
		return
	}

	// Copy headers (except hop-by-hop)
	for key, values := range r.Header {
		if isHopByHop(key) {
			continue
		}
		for _, v := range values {
			proxyReq.Header.Add(key, v)
		}
	}
	proxyReq.Host = r.Host
	ps.prepareBackendRequest(proxyReq, backend)
	if prior := r.Header.Get("X-Forwarded-For"); prior != "" {
		proxyReq.Header.Set("X-Forwarded-For", prior+", "+r.RemoteAddr)
	} else {
		proxyReq.Header.Set("X-Forwarded-For", r.RemoteAddr)
	}
	proxyReq.Header.Set("X-Forwarded-Proto", "http")

	resp, err := ps.client.Do(proxyReq)
	if err != nil {
		http.Error(w, fmt.Sprintf("backend request failed: %v", err), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	// Process the response through the handler
	processed, err := handler.ProcessResponse(resp, false)
	if err != nil {
		// On error, fall back to raw forwarding
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		raw, _ := io.ReadAll(resp.Body)
		w.Write(raw)
		return
	}

	// Return the processed response
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	w.Write(processed)
}

// forceNonStream sets "stream":false in the JSON body so the backend
// returns a single JSON response instead of SSE chunks.
func forceNonStream(body []byte) []byte {
	var data map[string]any
	if err := json.Unmarshal(body, &data); err != nil {
		return body
	}
	data["stream"] = false
	out, err := json.Marshal(data)
	if err != nil {
		return body
	}
	return out
}

// ── Helpers ──────────────────────────────────

// readAllSized is io.ReadAll with a buffer of the announced size, so that a
// large body is not copied each time the buffer grows. size may be -1 or
// wrong; it is only a hint, and trusted only up to 16 MB.
func readAllSized(r io.Reader, size int64) ([]byte, error) {
	var buf bytes.Buffer
	if size > 0 {
		// ReadFrom wants MinRead spare bytes to see EOF without growing.
		buf.Grow(int(min(size, 16<<20)) + bytes.MinRead)
	}
	_, err := buf.ReadFrom(r)
	return buf.Bytes(), err
}

// requestModel returns the model a request names, in a JSON body or in the
// "model" field of an upload form (OpenAI's audio transcriptions).
func requestModel(contentType string, body []byte) (string, error) {
	mt, params, err := mime.ParseMediaType(contentType)
	if err != nil || mt != "multipart/form-data" {
		return extractModel(body)
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		p, err := mr.NextPart()
		if err == io.EOF {
			return "", errors.New("missing or empty 'model' field in upload form")
		}
		if err != nil {
			return "", fmt.Errorf("invalid multipart body: %w", err)
		}
		if p.FormName() != "model" {
			continue
		}
		v, err := io.ReadAll(io.LimitReader(p, 1024))
		if err != nil {
			return "", fmt.Errorf("invalid multipart body: %w", err)
		}
		if name := strings.TrimSpace(string(v)); name != "" {
			return name, nil
		}
	}
}

func extractModel(body []byte) (string, error) {
	if f, ok := scanRequest(body); ok && f.model != "" {
		return f.model, nil
	}
	// Not plainly well-formed, or no model: let encoding/json decide.
	var partial struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &partial); err != nil {
		return "", fmt.Errorf("invalid JSON body: %w", err)
	}
	if partial.Model == "" {
		return "", fmt.Errorf("missing or empty 'model' field in request body")
	}
	return partial.Model, nil
}

func isHopByHop(header string) bool {
	switch strings.ToLower(header) {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
		"te", "trailers", "transfer-encoding", "upgrade":
		return true
	}
	return false
}
