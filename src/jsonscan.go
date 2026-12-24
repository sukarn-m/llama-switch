package main

import (
	"encoding/binary"
	"encoding/json"
	"math/bits"
	"strings"
)

// ── Request body scan ────────────────────────
//
// The proxy needs three top-level members of a request body: model, stream
// and return_progress. Decoding the body with encoding/json to get them costs
// about 5 ms per 400 KB of prompt and 40 ms for an 8 MB image, per pass.
// scanRequest finds them in one pass that validates the syntax but decodes
// nothing else, and skips string contents eight bytes at a time.
//
// It is only a fast path: whenever it reports !ok, callers fall back to
// encoding/json, which decides what the body means and words the error. It
// must therefore never accept a body encoding/json rejects, nor read one
// differently (FuzzScanRequest checks both).

// requestFields is what scanRequest finds in a request body.
type requestFields struct {
	model             string // last "model" member, in any letter case, as encoding/json matches it
	streamTrue        bool   // the last "stream" member is the literal true
	hasReturnProgress bool
	open              int  // offset of the opening brace
	empty             bool // the object has no members
}

// maxScanDepth is the nesting beyond which scanRequest gives up. It is far
// below encoding/json's own limit of 10000.
const maxScanDepth = 200

func scanRequest(body []byte) (f requestFields, ok bool) {
	i := skipSpace(body, 0)
	if i >= len(body) || body[i] != '{' {
		return f, false
	}
	f.open = i
	i = skipSpace(body, i+1)
	if i < len(body) && body[i] == '}' {
		f.empty = true
		return f, skipSpace(body, i+1) == len(body)
	}
	for {
		keyStart := i
		if i, ok = scanString(body, i); !ok {
			return f, false
		}
		key := body[keyStart+1 : i-1]
		if i = skipSpace(body, i); i >= len(body) || body[i] != ':' {
			return f, false
		}
		valStart := skipSpace(body, i+1)
		if i, ok = scanValue(body, valStart, 1); !ok {
			return f, false
		}
		val := body[valStart:i]

		for _, c := range key {
			if c == '\\' {
				return f, false // could spell one of our names with escapes
			}
		}
		switch {
		case string(key) == "stream":
			f.streamTrue = string(val) == "true"
		case string(key) == "return_progress":
			f.hasReturnProgress = true
		case len(key) == len("model") && strings.EqualFold(string(key), "model"):
			if string(val) == "null" {
				break // encoding/json leaves the field as it was
			}
			if val[0] != '"' || json.Unmarshal(val, &f.model) != nil {
				return f, false
			}
		}

		if i = skipSpace(body, i); i >= len(body) {
			return f, false
		}
		switch body[i] {
		case ',':
			i = skipSpace(body, i+1)
		case '}':
			return f, skipSpace(body, i+1) == len(body)
		default:
			return f, false
		}
	}
}

func skipSpace(b []byte, i int) int {
	for i < len(b) && (b[i] == ' ' || b[i] == '\n' || b[i] == '\r' || b[i] == '\t') {
		i++
	}
	return i
}

// scanValue returns the offset just past the JSON value starting at i.
func scanValue(b []byte, i, depth int) (int, bool) {
	if i >= len(b) || depth > maxScanDepth {
		return i, false
	}
	switch b[i] {
	case '"':
		return scanString(b, i)
	case '{', '[':
		return scanContainer(b, i, depth)
	case 't':
		return scanLiteral(b, i, "true")
	case 'f':
		return scanLiteral(b, i, "false")
	case 'n':
		return scanLiteral(b, i, "null")
	}
	return scanNumber(b, i)
}

func scanLiteral(b []byte, i int, lit string) (int, bool) {
	end := i + len(lit)
	return end, end <= len(b) && string(b[i:end]) == lit
}

// scanContainer returns the offset just past the object or array at i.
func scanContainer(b []byte, i, depth int) (end int, ok bool) {
	object, closer := b[i] == '{', byte(']')
	if object {
		closer = '}'
	}
	if i = skipSpace(b, i+1); i < len(b) && b[i] == closer {
		return i + 1, true
	}
	for {
		if object {
			if i, ok = scanString(b, i); !ok {
				return i, false
			}
			if i = skipSpace(b, i); i >= len(b) || b[i] != ':' {
				return i, false
			}
			i = skipSpace(b, i+1)
		}
		if i, ok = scanValue(b, i, depth+1); !ok {
			return i, false
		}
		if i = skipSpace(b, i); i >= len(b) {
			return i, false
		}
		switch b[i] {
		case ',':
			i = skipSpace(b, i+1)
		case closer:
			return i + 1, true
		default:
			return i, false
		}
	}
}

// scanString returns the offset just past the string whose opening quote is
// at i.
func scanString(b []byte, i int) (int, bool) {
	const (
		ones  = 0x0101010101010101
		highs = 0x8080808080808080
	)
	if i >= len(b) || b[i] != '"' {
		return i, false
	}
	i++
	for {
		// Skip bytes that need no attention: anything but a quote, a
		// backslash or a control character. Each term has the high bit set
		// in the first byte that matches; bits above that may be spurious.
		for i+8 <= len(b) {
			x := binary.LittleEndian.Uint64(b[i:])
			q, s := x^(ones*'"'), x^(ones*'\\')
			hit := ((q-ones)&^q | (s-ones)&^s | (x-ones*0x20)&^x) & highs
			if hit != 0 {
				i += bits.TrailingZeros64(hit) / 8
				break
			}
			i += 8
		}
		if i >= len(b) {
			return i, false
		}
		switch c := b[i]; {
		case c == '"':
			return i + 1, true
		case c < 0x20:
			return i, false
		case c != '\\':
			i++ // tail shorter than eight bytes
		default:
			if i+1 >= len(b) {
				return i, false
			}
			switch b[i+1] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				i += 2
			case 'u':
				if i+6 > len(b) {
					return i, false
				}
				for _, h := range b[i+2 : i+6] {
					if !('0' <= h && h <= '9' || 'a' <= h|0x20 && h|0x20 <= 'f') {
						return i, false
					}
				}
				i += 6
			default:
				return i, false
			}
		}
	}
}

// scanNumber returns the offset just past the number at i.
func scanNumber(b []byte, i int) (int, bool) {
	digits := func() bool {
		start := i
		for i < len(b) && '0' <= b[i] && b[i] <= '9' {
			i++
		}
		return i > start
	}
	if b[i] == '-' {
		i++
	}
	if i < len(b) && b[i] == '0' {
		i++
	} else if !digits() {
		return i, false
	}
	if i < len(b) && b[i] == '.' {
		i++
		if !digits() {
			return i, false
		}
	}
	if i < len(b) && b[i]|0x20 == 'e' {
		i++
		if i < len(b) && (b[i] == '+' || b[i] == '-') {
			i++
		}
		if !digits() {
			return i, false
		}
	}
	return i, true
}
