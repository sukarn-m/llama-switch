package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// checkScan compares scanRequest with encoding/json, which defines the
// right answer.
func checkScan(t *testing.T, body []byte) (accepted bool) {
	t.Helper()
	f, ok := scanRequest(body)
	if !ok {
		return false // callers fall back to encoding/json
	}
	var want struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal(body, &want); err != nil {
		t.Fatalf("accepted a body encoding/json rejects (%v): %q", err, body)
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(body, &top); err != nil {
		t.Fatal(err)
	}
	_, hasRP := top["return_progress"]
	stream := string(bytes.TrimSpace(top["stream"])) == "true"
	if f.model != want.Model || f.streamTrue != stream || f.hasReturnProgress != hasRP ||
		f.empty != (len(top) == 0) || f.open != bytes.IndexByte(body, '{') {
		t.Fatalf("got %+v, want model=%q stream=%v return_progress=%v members=%d for %q",
			f, want.Model, stream, hasRP, len(top), body)
	}
	return true
}

var scanAccepted = []string{
	`{}`, " \n{ }\t",
	`{"model":"a","stream":true}`,
	`{"MODEL":"a","model":"b"}`, `{"model":"b","Model":"c"}`, `{"model":"a","model":null}`,
	`{"model":"\u0061\n\"é"}`,
	`{"stream":true,"stream":false}`, `{"stream" : true , "return_progress":null}`,
	`{"messages":[{"role":"user","content":"stream\":true \\"}],"model":"x"}`,
	`{"a":[1,-0,0.5,1e9,-1.5E-3,[],{},[[]],true,false,null],"model":"x"}`,
	`{"nested":{"model":"no","stream":true},"model":"yes"}`,
	"{\"a\":\"\xff\xfe\x7f\",\"model\":\"x\"}",
}

var scanRejected = []string{
	``, `[]`, `null`, `"x"`, `{`, `{"a"}`, `{"a":}`, `{"a":1,}`, `{,}`, `{"a":1}x`, `{"a":1 "b":2}`,
	`{"model":1}`, `{"model":{}}`, `{"a":01}`, `{"a":1.}`, `{"a":-}`, `{"a":1e}`, `{"a":+1}`, `{"a":.5}`,
	`{"a":tru}`, `{"a":[1,]}`, `{"a":[1 2]}`, `{"a":{"b"}}`, `{"a":"\x"}`, `{"a":"\u12g4"}`, `{"a":"\u12`,
	"{\"a\":\"line\nbreak in a longer string\"}", "{\"a\":\"\x00\"}", `{"a":"unterminated`, `{"a":"\`,
	`{"mod\u0065l":"x"}`, // valid, but left to encoding/json
}

func TestScanRequest(t *testing.T) {
	for _, s := range scanAccepted {
		if !checkScan(t, []byte(s)) {
			t.Errorf("not accepted: %q", s)
		}
	}
	for _, s := range scanRejected {
		if checkScan(t, []byte(s)) {
			t.Errorf("accepted: %q", s)
		}
	}
	deep := `{"a":` + strings.Repeat("[", 5000) + strings.Repeat("]", 5000) + `,"model":"x"}`
	if checkScan(t, []byte(deep)) {
		t.Error("deep nesting should be left to encoding/json")
	}
	if m, err := extractModel([]byte(deep)); err != nil || m != "x" {
		t.Errorf("fallback: %q, %v", m, err)
	}
}

// Every special byte must be found at every offset within the eight-byte
// steps of scanString.
func TestScanStringOffsets(t *testing.T) {
	for n := range 20 {
		for _, mid := range []string{``, `\"`, `\\`, `\u00e9`, "\x01", "\x1f", "\xa2", "\xdc", "\x80", " ", "!", "#", "[", "]"} {
			for tail := range 10 {
				checkScan(t, []byte(`{"model":"`+strings.Repeat("x", n)+mid+strings.Repeat("y", tail)+`"}`))
			}
		}
	}
}

func FuzzScanRequest(f *testing.F) {
	for _, s := range scanAccepted {
		f.Add([]byte(s))
	}
	for _, s := range scanRejected {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, body []byte) { checkScan(t, body) })
}
