package main

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

func testWAV(t *testing.T) []byte {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not installed")
	}
	f := t.TempDir() + "/a.wav"
	if out, err := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", f).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	b, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func uploadForm(t *testing.T, file []byte, fields ...string) (string, []byte) {
	t.Helper()
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	fw, _ := w.CreateFormFile("file", "clip.bin")
	fw.Write(file)
	for i := 0; i < len(fields); i += 2 {
		w.WriteField(fields[i], fields[i+1])
	}
	w.Close()
	return w.FormDataContentType(), buf.Bytes()
}

// audioProxy is a proxy with one loaded audiocpp model, whose server is h.
func audioProxy(t *testing.T, h http.HandlerFunc) *ProxyServer {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	port, _ := strconv.Atoi(srv.URL[strings.LastIndex(srv.URL, ":")+1:])
	cfg := settleTestConfig("", 3)
	cfg.Models = append(cfg.Models, ModelConfig{ID: "voice", Name: "My Voice", Engine: engineAudioCpp, Binary: "x", Args: []string{"x"}})
	bm := NewBackendManager(cfg, "", NewLogger())
	bm.backends["voice"] = &Backend{ID: "voice", Port: port}
	return NewProxyServer(cfg, bm)
}

func TestTranscriptionUpload(t *testing.T) {
	wav := testWAV(t)
	mp3, err := convertAudio(t.Context(), wav, "mp3")
	if err != nil {
		t.Fatal(err)
	}
	ulaw, err := convertAudio(t.Context(), wav, "wav", "-c:a", "pcm_mulaw", "-ar", "8000")
	if err != nil {
		t.Fatal(err)
	}
	var form map[string]string
	ps := audioProxy(t, func(w http.ResponseWriter, r *http.Request) {
		form = map[string]string{}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Error(err)
			return
		}
		for k, v := range r.MultipartForm.Value {
			form[k] = v[0]
		}
		f, _, _ := r.FormFile("file")
		b, _ := io.ReadAll(f)
		if !isPlainWAV(b) {
			t.Error("the server got something other than WAV")
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"text":"hi"}`)
	})
	for name, file := range map[string][]byte{"wav": wav, "mp3": mp3, "mu-law wav": ulaw} {
		ctype, body := uploadForm(t, file, "model", "my voice", "language", "", "prompt", "GGUF")
		req := httptest.NewRequest("POST", "/v1/audio/transcriptions", bytes.NewReader(body))
		req.Header.Set("Content-Type", ctype)
		rec := httptest.NewRecorder()
		ps.handle(rec, req)
		if rec.Code != 200 || rec.Body.String() != `{"text":"hi"}` {
			t.Fatalf("%s: %d %s", name, rec.Code, rec.Body)
		}
		if _, sent := form["language"]; form["model"] != "voice" || form["prompt"] != "GGUF" || sent {
			t.Errorf("%s: server got %v", name, form)
		}
	}

	for format, want := range map[string]string{"text": "200 hi\n", "json": `200 {"text":"hi"}`, "srt": "400 "} {
		ctype, body := uploadForm(t, wav, "model", "voice", "response_format", format)
		req := httptest.NewRequest("POST", "/v1/audio/transcriptions", bytes.NewReader(body))
		req.Header.Set("Content-Type", ctype)
		rec := httptest.NewRecorder()
		ps.handle(rec, req)
		if got := strconv.Itoa(rec.Code) + " " + rec.Body.String(); got != want && (want != "400 " || rec.Code != 400) {
			t.Errorf("%s: got %q, want %q", format, got, want)
		}
	}

	// An upload is untrusted: a playlist naming other files must not be read.
	ctype, body := uploadForm(t, []byte("#EXTM3U\n#EXTINF:1,\n/etc/hostname\n"), "model", "voice")
	req := httptest.NewRequest("POST", "/v1/audio/transcriptions", bytes.NewReader(body))
	req.Header.Set("Content-Type", ctype)
	rec := httptest.NewRecorder()
	ps.handle(rec, req)
	if rec.Code != 400 {
		t.Errorf("playlist upload: %d %s", rec.Code, rec.Body)
	}
}

func TestSpeechFormats(t *testing.T) {
	wav := testWAV(t)
	var got map[string]any
	ps := audioProxy(t, func(w http.ResponseWriter, r *http.Request) {
		got = nil
		json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "audio/wav")
		w.Write(wav)
	})
	post := func(body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/audio/speech", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		ps.handle(rec, req)
		return rec
	}
	rec := post(`{"model":"My Voice","input":"Rs. 45,00,000","voice":"alloy","response_format":"WAV"}`)
	if rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), wav) {
		t.Errorf("wav was not passed through: %d", rec.Code)
	}
	if got["model"] != "voice" || got["input"] != "45 lakh rupees." || got["voice"] != "alloy" {
		t.Errorf("server got %v", got)
	}
	for format, ctype := range map[string]string{"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "pcm": "audio/pcm"} {
		rec := post(`{"model":"voice","input":"x","response_format":"` + format + `"}`)
		if rec.Code != 200 || rec.Header().Get("Content-Type") != ctype || rec.Body.Len() == 0 || isPlainWAV(rec.Body.Bytes()) {
			t.Errorf("%s: %d %s %d bytes", format, rec.Code, rec.Header().Get("Content-Type"), rec.Body.Len())
		}
		if format == "pcm" && rec.Body.Len() != 2*24000*2 {
			t.Errorf("pcm: %d bytes, want 2 s of 24 kHz 16-bit mono", rec.Body.Len())
		}
	}
	if rec := post(`{"model":"voice","input":"x","response_format":"pcm","speed":2}`); rec.Code != 200 || rec.Body.Len() > 50000 {
		t.Errorf("speed 2: %d, %d bytes", rec.Code, rec.Body.Len())
	}
	if got["options"] != nil {
		t.Errorf("options sent to a model without pace_short_speech: %v", got["options"])
	}
	ps.cfg.FindModel("voice").PaceShortSpeech = true
	for body, want := range map[string]any{
		`"input":"Fan fiction"`:                                                    10.0,
		`"input":"Fan fiction","options":{"speaking_rate_bps":7}`:                  7.0,
		`"input":"FY 2025-26"`:                                                     nil,
		`"input":"Ref 87654321"`:                                                   nil,
		`"input":"Call 9876543210"`:                                                nil,
		`"input":"Fan fiction","options":null`:                                     10.0,
		`"input":"` + strings.Repeat("a long text ", 9) + `","options":{"seed":1}`: nil,
	} {
		rec := post(`{"model":"voice","response_format":"wav",` + body + `}`)
		options, _ := got["options"].(map[string]any)
		if rec.Code != 200 || options["speaking_rate_bps"] != want {
			t.Errorf("%s: %d, options %v, want rate %v", body, rec.Code, options, want)
		}
	}
	if rec := post(`{"model":"voice","input":"x"}`); rec.Header().Get("Content-Type") != "audio/mpeg" {
		t.Errorf("default format: %s, want MP3 as in the OpenAI API", rec.Header().Get("Content-Type"))
	}
	if rec := post(`{"model":"voice","input":"---","response_format":"pcm"}`); rec.Code != 200 || rec.Body.Len() > 12000 || len(bytes.Trim(rec.Body.Bytes(), "\x00")) > 0 {
		t.Errorf("nothing to say: %d, %d bytes, want a short silence", rec.Code, rec.Body.Len())
	}
	for _, bad := range []string{`"response_format":"exe"`, `"speed":9`} {
		if rec := post(`{"model":"voice","input":"x",` + bad + `}`); rec.Code != 400 {
			t.Errorf("%s: %d", bad, rec.Code)
		}
	}
}

// Switching the model on one GPU must not unload models on another, even if
// they were used longer ago and max_models is reached.
func TestEvictionLeavesOtherGPUAlone(t *testing.T) {
	smi := t.TempDir() + "/smi"
	if err := os.WriteFile(smi, []byte("#!/bin/sh\necho '24000, 21000, 3000'\necho '6000, 3000, 3000'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := settleTestConfig(smi, 3)
	for _, id := range []string{"stt", "tts"} {
		cfg.Models = append(cfg.Models, ModelConfig{ID: id, Name: id, Path: "/dev/null", Devices: []string{"CUDA1"}})
	}
	bm := NewBackendManager(cfg, "", NewLogger())
	settleTestCache(bm, cfg, "b")                    // 15000 MB on GPU 0
	for i, id := range []string{"stt", "tts", "a"} { // a is the most recently used
		bm.backends[id] = exitingBackend(t, id, "0")
		bm.backends[id].lastReq = bm.backends[id].lastReq.AddDate(2000+i, 0, 0)
	}
	bm.mu.Lock()
	defer bm.mu.Unlock()
	// The fake nvidia-smi never shows the VRAM freed, so once "a" is gone
	// nothing on GPU 0 is left to evict and b is admitted.
	if err := bm.ensureCapacityLocked(cfg.FindModel("b")); err != nil {
		t.Fatal(err)
	}
	if bm.backends["a"] != nil || bm.backends["stt"] == nil || bm.backends["tts"] == nil {
		t.Errorf("left loaded: %v", bm.backends)
	}
}
