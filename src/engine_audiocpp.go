package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// ── audio.cpp ────────────────────────────────

const engineAudioCpp = "audiocpp"

// audioCppEngine runs audio.cpp's audiocpp_server
// (github.com/0xShug0/audio.cpp) for speech-to-text and text-to-speech.
//
// The server speaks the OpenAI audio API, with gaps that ordinary clients
// run into: it knows a model only by the exact id in its own config, reads
// only WAV, and always answers with WAV. This engine closes them, using
// ffmpeg for the conversions.
type audioCppEngine struct{ genericEngine }

func (audioCppEngine) Name() string { return engineAudioCpp }

func (audioCppEngine) ValidateModel(m *ModelConfig) error {
	if len(m.Args) == 0 || m.Binary == "" {
		return fmt.Errorf("model %s needs binary and args (required for engine %q)", m.ID, engineAudioCpp)
	}
	return nil
}

func (audioCppEngine) AdaptRequest(ctx context.Context, m *ModelConfig, path, contentType string, body []byte) (AdaptedRequest, error) {
	switch {
	case strings.HasSuffix(path, "/audio/transcriptions"):
		if mt, params, err := mime.ParseMediaType(contentType); err == nil && mt == "multipart/form-data" {
			return adaptTranscription(ctx, m, params["boundary"], body)
		}
	case strings.HasSuffix(path, "/audio/speech"):
		return adaptSpeech(m, contentType, body)
	}
	return AdaptedRequest{Body: body, ContentType: contentType}, nil
}

// adaptTranscription rebuilds an upload form with the server's model id and
// the recording as WAV.
func adaptTranscription(ctx context.Context, m *ModelConfig, boundary string, body []byte) (AdaptedRequest, error) {
	var out bytes.Buffer
	w := multipart.NewWriter(&out)
	format := ""
	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	for {
		p, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return AdaptedRequest{}, fmt.Errorf("invalid multipart body: %w", err)
		}
		data, err := io.ReadAll(p)
		if err != nil {
			return AdaptedRequest{}, fmt.Errorf("invalid multipart body: %w", err)
		}
		switch name := p.FormName(); {
		case name == "file":
			if !isPlainWAV(data) {
				if data, err = convertAudio(ctx, data, "wav", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"); err != nil {
					return AdaptedRequest{}, fmt.Errorf("cannot read the uploaded audio: %w", err)
				}
			}
			fw, err := w.CreateFormFile("file", "audio.wav")
			if err != nil {
				return AdaptedRequest{}, err
			}
			fw.Write(data)
		case name == "model":
			w.WriteField("model", m.ID)
		case name == "response_format": // the server ignores it: always JSON
			switch format = strings.ToLower(string(data)); format {
			case "", "json", "verbose_json", "text":
			default:
				return AdaptedRequest{}, fmt.Errorf("unsupported response_format %q: use json or text", format)
			}
		case len(data) > 0: // an empty language means "detect it"
			w.WriteField(name, string(data))
		}
	}
	if err := w.Close(); err != nil {
		return AdaptedRequest{}, err
	}
	a := AdaptedRequest{Body: out.Bytes(), ContentType: w.FormDataContentType()}
	if format == "text" {
		a.Response = func(_ context.Context, resp *http.Response) error {
			if resp.StatusCode != http.StatusOK {
				return nil
			}
			var result struct{ Text string }
			if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
				return fmt.Errorf("cannot read the transcript: %w", err)
			}
			setResponse(resp, "text/plain; charset=utf-8", []byte(result.Text+"\n"))
			return nil
		}
	}
	return a, nil
}

// shortSpeechRate is the speaking rate, in bytes per second, for a short text,
// or 0 to let the model choose. Of 100 one- to five-word texts ZONOS3 went on
// with gibberish after 40; with a rate of 10, after none (2026-12-28). Longer
// sentences do not need it and sound livelier without.
//
// Numbers with a hyphen and long runs of digits take far longer to say than
// their length suggests, so a rate cuts them off ("FY 2025-26" became "FY 2025").
func shortSpeechRate(text string) float64 {
	switch n := len(text); {
	case longToSayRE.MatchString(text):
		return 0
	case n <= 26:
		return 10
	case n <= 50:
		return 12
	case n <= 80:
		return 13.5
	}
	return 0
}

var longToSayRE = regexp.MustCompile(`\d[-–—]\d|\d{5}|(?:\d ){3}`)

func setResponse(resp *http.Response, contentType string, data []byte) {
	resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(data))
	resp.Header.Set("Content-Type", contentType)
	resp.Header.Set("Content-Length", strconv.Itoa(len(data)))
}

// speechFormats maps an OpenAI response_format to its content type and the
// ffmpeg output options, container first. WAV needs no conversion.
var speechFormats = map[string]struct {
	contentType string
	args        []string
}{
	"mp3":  {"audio/mpeg", []string{"mp3", "-c:a", "libmp3lame", "-q:a", "2"}},
	"opus": {"audio/ogg", []string{"ogg", "-c:a", "libopus", "-b:a", "64k"}},
	"aac":  {"audio/aac", []string{"adts", "-c:a", "aac", "-b:a", "160k"}},
	"flac": {"audio/flac", []string{"flac", "-c:a", "flac"}},
	// The OpenAI API defines pcm as 24 kHz, 16-bit, mono.
	"pcm": {"audio/pcm", []string{"s16le", "-c:a", "pcm_s16le", "-ac", "1", "-ar", "24000"}},
}

// adaptSpeech sets the server's model id and takes over response_format and
// speed, which it ignores or refuses.
func adaptSpeech(m *ModelConfig, contentType string, body []byte) (AdaptedRequest, error) {
	var req map[string]json.RawMessage
	if err := json.Unmarshal(body, &req); err != nil {
		return AdaptedRequest{}, fmt.Errorf("invalid JSON body: %w", err)
	}
	format, speed := "", 1.0
	if raw, ok := req["response_format"]; ok {
		if err := json.Unmarshal(raw, &format); err != nil {
			return AdaptedRequest{}, errors.New("response_format must be a string")
		}
	}
	if raw, ok := req["speed"]; ok {
		if err := json.Unmarshal(raw, &speed); err != nil {
			return AdaptedRequest{}, errors.New("speed must be a number")
		}
	}
	if format = strings.ToLower(format); format == "" {
		format = "mp3" // the OpenAI default, which clients rely on
	}
	if speed == 0 {
		speed = 1
	}
	out, known := speechFormats[format]
	if !known && format != "wav" {
		return AdaptedRequest{}, fmt.Errorf("unsupported response_format %q", format)
	}
	if speed < 0.25 || speed > 4 {
		return AdaptedRequest{}, errors.New("speed must be between 0.25 and 4")
	}
	delete(req, "speed")
	delete(req, "response_format")
	for k := range req { // clients may spell it in any case, like the proxy
		if strings.EqualFold(k, "model") {
			delete(req, k)
		}
	}
	req["model"], _ = json.Marshal(m.ID)
	var filters []string
	if speed != 1 {
		filters = append(filters, "atempo="+strconv.FormatFloat(speed, 'f', -1, 64))
	}
	var text string
	if json.Unmarshal(req["input"], &text) == nil && text != "" {
		spoken := speakable(text)
		if spoken == "" {
			// Only a citation or a rule, say. A client reading an answer out
			// piece by piece should get a short silence, not an error.
			spoken, filters = ".", []string{"volume=0", "atrim=end=0.2"}
		}
		req["input"], _ = json.Marshal(spoken)
		if rate := shortSpeechRate(spoken); m.PaceShortSpeech && rate > 0 {
			options := map[string]json.RawMessage{}
			if raw, ok := req["options"]; ok && json.Unmarshal(raw, &options) != nil {
				return AdaptedRequest{}, errors.New("options must be an object")
			}
			if options == nil { // "options": null
				options = map[string]json.RawMessage{}
			}
			if _, set := options["speaking_rate_bps"]; !set {
				options["speaking_rate_bps"], _ = json.Marshal(rate)
				req["options"], _ = json.Marshal(options)
			}
		}
	}
	body, err := json.Marshal(req)
	if err != nil {
		return AdaptedRequest{}, err
	}
	a := AdaptedRequest{Body: body, ContentType: contentType}
	if format == "wav" && len(filters) == 0 {
		return a, nil
	}
	a.Response = func(ctx context.Context, resp *http.Response) error {
		if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "audio/") {
			return nil // an error message: pass it on
		}
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			return err
		}
		ctype, args := "audio/wav", []string{"wav"}
		if format != "wav" {
			ctype, args = out.contentType, append([]string(nil), out.args...)
		}
		if len(filters) > 0 {
			args = append(args, "-af", strings.Join(filters, ","))
		}
		if data, err = convertAudio(ctx, data, args[0], args[1:]...); err != nil {
			return fmt.Errorf("cannot convert the speech to %s: %w", format, err)
		}
		setResponse(resp, ctype, data)
		return nil
	}
	return a, nil
}

// isPlainWAV reports whether b is a 16-bit PCM WAV file, which the server
// reads itself. Others, such as mu-law call recordings, go through ffmpeg.
func isPlainWAV(b []byte) bool {
	return len(b) >= 44 && string(b[:4]) == "RIFF" && string(b[8:16]) == "WAVEfmt " &&
		binary.LittleEndian.Uint16(b[20:]) == 1 && binary.LittleEndian.Uint16(b[34:]) == 16
}

// audioDemuxers are the input containers ffmpeg may open. Uploads are
// untrusted, and formats such as HLS or concat can name other files or URLs
// to read, so nothing else is allowed.
const audioDemuxers = "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,aac,aiff,caf,amr,asf,avi,mpegts"

// convertAudio runs data through ffmpeg into the given container. It uses
// files, not pipes: MP4 may need seeking to be read, and WAV to be written.
func convertAudio(ctx context.Context, data []byte, container string, args ...string) ([]byte, error) {
	dir, err := os.MkdirTemp("", "llama-switch-audio-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	in, out := filepath.Join(dir, "in"), filepath.Join(dir, "out")
	if err := os.WriteFile(in, data, 0o600); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	cmdline := append([]string{"-nostdin", "-v", "error",
		"-protocol_whitelist", "file", "-format_whitelist", audioDemuxers,
		"-i", in, "-map", "0:a:0", "-map_metadata", "-1"}, args...)
	cmdline = append(cmdline, "-f", container, out)
	if msg, err := exec.CommandContext(ctx, "ffmpeg", cmdline...).CombinedOutput(); err != nil {
		if errors.Is(err, exec.ErrNotFound) {
			return nil, errors.New("ffmpeg is not installed")
		}
		text := strings.TrimSpace(strings.ReplaceAll(string(msg), dir+string(filepath.Separator), ""))
		return nil, fmt.Errorf("ffmpeg: %v: %.300s", err, text)
	}
	return os.ReadFile(out)
}
