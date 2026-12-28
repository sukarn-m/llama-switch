package main

import (
	_ "embed"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

// ── Text for speech ──────────────────────────
//
// audio.cpp spells out ordinary numbers, dates and prices itself, but not the
// forms common in Indian documents: it read "Rs. 45,00,000" as "R forty five
// thousand thousand" and "14.01.2026" as "14.01 to 2026" (2026-12-28).
// spokenNumbers rewrites those forms, and only those, into words it reads right.
// plainText first removes what a chat answer has for the eye only.

// speakable returns "" if the text has nothing to say.
func speakable(text string) string {
	s := spokenNumbers(plainText(text))
	if !strings.ContainsFunc(s, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) {
		return emojiOnly(text) // the voice makes wordless noises for "." or "👍"
	}
	return s
}

// ── Emoji ────────────────────────────────────
//
// Emoji are skipped inside a sentence and named when they are all there is.

//go:embed emoji_en.tsv
var emojiTSV string

var emojiNames = sync.OnceValue(func() map[string]string {
	names := map[string]string{}
	for l := range strings.Lines(emojiTSV) {
		if emoji, name, ok := strings.Cut(strings.TrimSpace(l), "\t"); ok {
			names[emoji] = name
		}
	}
	return names
})

// isEmojiModifier covers variation selectors and skin tones, which are not in
// the name list.
func isEmojiModifier(r rune) bool {
	return r >= 0xFE00 && r <= 0xFE0F || r >= 0x1F3FB && r <= 0x1F3FF
}

// emojiOnly names each different emoji in text once: "thumbs up emoji."
func emojiOnly(text string) string {
	var found []string
	runes := slices.DeleteFunc([]rune(text), isEmojiModifier)
	for i := 0; i < len(runes); {
		n := min(10, len(runes)-i) // the longest sequences: families, flags
		for ; n > 0; n-- {
			if name, ok := emojiNames()[string(runes[i:i+n])]; ok {
				if name += " emoji"; !slices.Contains(found, name) {
					found = append(found, name)
				}
				break
			}
		}
		i += max(n, 1)
	}
	return endSentence(strings.Join(found, ", "))
}

// ── Markdown, citations, symbols ─────────────

var (
	fenceRE    = regexp.MustCompile("^\\s*(?:```|~~~)")
	ruleRE     = regexp.MustCompile(`^\s*(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$`)
	tableSepRE = regexp.MustCompile(`^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$`)
	headingRE  = regexp.MustCompile(`^\s*#{1,6}\s+`)
	bulletRE   = regexp.MustCompile(`^\s*[-*+•]\s+(?:\[[ xX]\]\s+)?`)
	numberedRE = regexp.MustCompile(`^\s*\d{1,3}[.)]\s+`)
	quoteRE    = regexp.MustCompile(`^\s*(?:>\s?)+`)

	linkRE   = regexp.MustCompile(`!?\[([^\[\]\n]*)\]\([^()\s]*(?:\([^()\s]*\)[^()\s]*)*(?:\s+"[^"\n]*")?\)`)
	urlRE    = regexp.MustCompile(`<?\bhttps?://(?:www\.)?([^/\s<>()?#]+)[^\s<>()]*>?`)
	codeRE   = regexp.MustCompile("`+([^`\n]+)`+")
	starsRE  = regexp.MustCompile(`(^|[^\w*])\*{1,3}([^\s*](?:[^*\n]*[^\s*])?)\*{1,3}`)
	scoresRE = regexp.MustCompile(`(^|[^\w])_{1,3}([^\s_](?:[^_\n]*[^\s_])?)_{1,3}($|[^\w])`)
	strikeRE = regexp.MustCompile(`~~([^~\n]+)~~`)
	blankRE  = regexp.MustCompile(`_{3,}`)
	// Not a year: "[2023] UKSC 5". Open WebUI writes [source#passage]: "[1#14]",
	// and its own cleanup turns "[1#14][1#16]" into a bare "1#14".
	citeRE    = regexp.MustCompile(`\s*(?:\[+` + citeNum + `(?:\s*[,–-]\s*` + citeNum + `)*\]+|\b\d{1,3}#\d+\b)+`)
	unit2RE   = regexp.MustCompile(`\b(ft|m|km|yd)²`)
	squaredRE = regexp.MustCompile(`\b([a-zA-Z])([²³])`)
	superRE   = regexp.MustCompile(` ?[⁰¹²³⁴⁵⁶⁷⁸⁹]+`)
	openEndRE = regexp.MustCompile(`(?i)\b(?:a|an|the|of|to|in|on|at|by|for|from|with|and|or|but|is|are|was|were|that)$`)
	escapeRE  = regexp.MustCompile("\\\\([!-/:-@\\[-`{-~])")
	spacesRE  = regexp.MustCompile(`[ \t]{2,}`)
)

func plainText(text string) string {
	type line struct {
		text  string
		block bool // starts a new block: heading, list item, table row
		ends  bool // nothing after it belongs to the same sentence
	}
	var lines []line
	for raw := range strings.Lines(text) {
		s := strings.TrimSpace(raw)
		if fenceRE.MatchString(s) || ruleRE.MatchString(s) || tableSepRE.MatchString(s) {
			lines = append(lines, line{block: true})
			continue
		}
		s = quoteRE.ReplaceAllString(s, "")
		l := line{}
		switch {
		case headingRE.MatchString(s):
			s, l.block, l.ends = strings.TrimRight(headingRE.ReplaceAllString(s, ""), "# "), true, true
		case len(s) > 1 && s[0] == '|' && s[len(s)-1] == '|':
			var cells []string
			for c := range strings.SplitSeq(strings.Trim(s, "|"), "|") {
				if c = strings.TrimSpace(c); c != "" {
					cells = append(cells, c)
				}
			}
			s, l.block, l.ends = strings.Join(cells, ", "), true, true
		case bulletRE.MatchString(s):
			s, l.block = bulletRE.ReplaceAllString(s, ""), true
		case numberedRE.MatchString(s):
			l.block = true
		}
		l.text = plainInline(s)
		lines = append(lines, l)
	}

	var out strings.Builder
	for i, l := range lines {
		if i > 0 {
			out.WriteByte('\n')
		}
		if l.ends || i == len(lines)-1 || lines[i+1].block || startsBlock(l.text, lines[i+1].text) {
			l.text = endSentence(l.text) // for a pause, or it runs into the next one
		}
		out.WriteString(l.text)
	}
	return strings.TrimSpace(out.String())
}

// startsBlock reports whether next begins a new sentence or paragraph after
// line, instead of being the same sentence wrapped. Open WebUI has already
// removed heading marks and blank lines, so only the words are left to go by.
func startsBlock(line, next string) bool {
	if next == "" {
		return true
	}
	first, _ := utf8.DecodeRuneInString(strings.TrimLeft(next, `"'(“‘*_`))
	return !unicode.IsLower(first) && !openEndRE.MatchString(line)
}

func plainInline(s string) string {
	s = escapeRE.ReplaceAllString(s, "$1")
	s = linkRE.ReplaceAllString(s, "$1")
	s = urlRE.ReplaceAllStringFunc(s, func(u string) string {
		host := strings.TrimRight(urlRE.FindStringSubmatch(u)[1], ".,;:!'\"")
		u = strings.TrimSuffix(u, ">")
		return host + u[len(strings.TrimRight(u, ".,;:!'\"")):]
	})
	s = codeRE.ReplaceAllString(s, "$1")
	s = starsRE.ReplaceAllString(s, "$1$2")
	s = scoresRE.ReplaceAllString(s, "$1$2$3")
	s = strikeRE.ReplaceAllString(s, "$1")
	s = blankRE.ReplaceAllString(s, " blank ")
	s = strings.ReplaceAll(s, "**", "") // half of a pair that was split up
	s = citeRE.ReplaceAllString(s, "")
	s = unit2RE.ReplaceAllString(s, "sq $1")
	s = squaredRE.ReplaceAllStringFunc(s, func(m string) string {
		if strings.HasSuffix(m, "²") {
			return m[:1] + " squared"
		}
		return m[:1] + " cubed"
	})
	s = superRE.ReplaceAllString(s, "")
	s = strings.Map(func(r rune) rune {
		switch {
		case isEmojiModifier(r), r == 0x200D, r == 0x20E3, r >= 0xE0020 && r <= 0xE007F:
			return -1 // parts of emoji: joiner, keycap, tags of regional flags
		case r >= 0x2600 && unicode.Is(unicode.So, r):
			return -1
		}
		return r
	}, s)
	return strings.TrimSpace(spacesRE.ReplaceAllString(s, " "))
}

// endSentence adds a full stop to text that ends without punctuation.
func endSentence(s string) string {
	r, _ := utf8.DecodeLastRuneInString(strings.TrimRight(s, `)]"'”’`))
	if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '%' {
		return s + "."
	}
	return s
}

// ── Numbers, money, dates ────────────────────

const (
	citeNum       = `\d{1,3}(?:#\d+)?`
	indianGrouped = `\d{1,2}(?:,\d{2})+,\d{3}`
	anyAmount     = `(?:` + indianGrouped + `|\d{1,3}(?:,\d{3})+|\d+)`
)

var (
	rupeesRE = regexp.MustCompile(`(?i)(?:₹|\brs\b\.?|\binr\b)\s*(` + anyAmount + `)(\.\d+)?(?:\s*(lakhs?|lacs?|crores?|thousand|million|billion)\b)?(?:\s*/-)?`)
	indianRE = regexp.MustCompile(`\b(` + indianGrouped + `)\b`)
	dateRE   = regexp.MustCompile(`\b(\d{1,2})([./-])(\d{1,2})([./-])(\d{4})\b`)
	// "₹10-20 lakh", and any "50-100"; the group before is not part of the range.
	rupeeRangeRE = regexp.MustCompile(`(?i)(?:₹|\brs\b\.?|\binr\b)\s*(` + anyAmount + `(?:\.\d+)?)\s?[-–—]\s?(?:(?:₹|rs\b\.?|inr\b)\s*)?(` + anyAmount + `(?:\.\d+)?)(?:\s*(lakhs?|lacs?|crores?|thousand|million|billion)\b)?(?:\s*/-)?`)
	rangeRE      = regexp.MustCompile(`(^|[^\pL\pN_.,:/+–—-])(\d+(?:,\d+)*(?:\.\d+)?)\s?[-–—]\s?(\d+(?:,\d+)*(?:\.\d+)?)`)
	caseNoRE     = regexp.MustCompile(`(^|[^\w/.])(\d{1,6})/((?:19|20)\d{2})\b`) // "Case no. 1234/2025"
	hashRE       = regexp.MustCompile(`(^|[^\w&#])#(\d{1,5})\b`)
	perRE        = regexp.MustCompile(`(?i)(\d|rupees|lakh|crore|million|billion|thousand)\s*/\s*(hour|day|night|week|month|year|person|unit|sq)\b`)
	slashRE      = regexp.MustCompile(`([\pL\pN]+)[)"'”’]?(?:\s+/\s+|/)([("'“‘]?[\pL\pN]+)`)
	squareRE     = regexp.MustCompile(`(?i)\bsq\.?\s*(ft|feet|mtrs?|metres?|meters?|m|yds?|yards?)\b(\.(?:\s+[a-z])?)?`)
)

func spokenNumbers(text string) string {
	text = dateRE.ReplaceAllStringFunc(text, func(s string) string {
		p := dateRE.FindStringSubmatch(s)
		day, _ := strconv.Atoi(p[1])
		month, _ := strconv.Atoi(p[3])
		year, _ := strconv.Atoi(p[5])
		d := time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC)
		if p[2] != p[4] || d.Day() != day || int(d.Month()) != month {
			return s // not a day-month-year date
		}
		return d.Format("2 January 2006")
	})
	text = spokenPhones(text)
	text = spokenRanges(text)
	text = rupeesRE.ReplaceAllStringFunc(text, func(s string) string {
		p := rupeesRE.FindStringSubmatch(s)
		amount, fraction, unit := p[1], p[2], p[3]
		if unit != "" {
			return amount + fraction + " " + unit + " rupees"
		}
		out := indianNumber(amount) + " rupees"
		if len(fraction) == 3 && fraction != ".00" { // two digits: paise
			out += " and " + strings.TrimPrefix(fraction[1:], "0") + " paise"
		} else if fraction != "" && fraction != ".00" {
			out = amount + fraction + " rupees"
		}
		return out
	})
	text = indianRE.ReplaceAllStringFunc(text, indianNumber)
	text = caseNoRE.ReplaceAllString(text, "$1$2 of $3")  // else "two thousand twenty fifths"
	text = hashRE.ReplaceAllString(text, "${1}number $2") // else "hashtag 13"
	text = perRE.ReplaceAllString(text, "$1 per $2")
	text = spokenSlashes(text)
	return squareRE.ReplaceAllStringFunc(text, func(s string) string {
		p := squareRE.FindStringSubmatch(s)
		unit := "square feet"
		switch strings.ToLower(p[1])[0] {
		case 'm':
			unit = "square metres"
		case 'y':
			unit = "square yards"
		}
		// Keep the dot only where it can end a sentence.
		if tail := p[2]; tail == "." || len(tail) > 1 && tail[len(tail)-1] < 'a' {
			return unit + tail
		} else if tail != "" {
			return unit + tail[1:]
		}
		return unit
	})
}

// phoneRE matches the ways phone numbers are written: with a country code, in
// full, as an Indian mobile or landline number in groups, toll-free, or US style.
var phoneRE = regexp.MustCompile(`\+91[ -]?(?:\(0?\d{2,4}\)[ -]?\d{6,8}|\d{10}|\d{5}[ -]\d{5}|\d{3}[ -]\d{3}[ -]\d{4}|\d{2}[ -]\d{4}[ -]\d{4}|\d{2,4}[ -]\d{6,8})` +
	`|\+\d{1,3}[ -]?(?:\(\d{1,4}\)[ -]?)?\d{2,5}(?:[ -]\d{2,5}){1,3}|\+\d{8,15}` +
	`|\(\d{3}\)[ -]?\d{3}[ -]\d{4}|\(0\d{2,4}\)[ -]?\d{6,8}` +
	`|0\d{10}|0\d{2}[ -]\d{4}[ -]\d{4}|0\d{2,4}[ -]\d{6,8}` +
	`|91[ -][6-9]\d{4}[ -]?\d{5}|1[89]\d0[ -]\d{3}[ -]\d{3,4}` +
	`|(?:1-)?\d{3}-\d{3}-\d{4}|\d{10}|[6-9]\d{4}[ -]\d{5}`)

var (
	phoneBeforeRE = regexp.MustCompile(`(?i)(?:[\pL\pN_.,:/+–—-]|(?:[₹$€£]|\brs\.?|\binr)\s*)$`)
	phoneAfterRE  = regexp.MustCompile(`^(?:[\pL\pN_/]|[.,–—-]\d)`)
)

// spokenPhones spells phone numbers, and any other 10-digit number, digit by
// digit with a pause between groups. The voice reads them as billions.
func spokenPhones(text string) string {
	var out strings.Builder
	last := 0
	for _, m := range phoneRE.FindAllStringIndex(text, -1) {
		number, before := text[m[0]:m[1]], text[last:m[0]]
		if number[0] != '+' && phoneBeforeRE.MatchString(before) && !labelRE.MatchString(before) || phoneAfterRE.MatchString(text[m[1]:]) {
			continue
		}
		groups := strings.FieldsFunc(number, func(r rune) bool { return !unicode.IsDigit(r) })
		if a, b := groups[0], groups[len(groups)-1]; len(groups) == 2 && len(a) == 5 && number[0] != '+' &&
			(a < b && strings.HasSuffix(a, "00") && strings.HasSuffix(b, "00")) {
			continue // "60000-70000"
		}
		var spoken []string
		if number[0] == '+' {
			if len(groups) == 1 && strings.HasPrefix(number, "+91") {
				groups = []string{"91", groups[0][2:]}
			}
			out.WriteString(before + "plus ")
		} else {
			out.WriteString(before)
		}
		for _, g := range groups {
			if half := (len(g) + 1) / 2; len(g) > 6 { // in full: "98765 43210"
				spoken = append(spoken, strings.Join(strings.Split(g[:half], ""), " "))
				g = g[half:]
			}
			spoken = append(spoken, strings.Join(strings.Split(g, ""), " "))
		}
		out.WriteString(strings.Join(spoken, ", "))
		last = m[1]
	}
	return out.String() + text[last:]
}

// labelRE matches "Ph:", "Tel.:" and the like, unlike "3:9876543210".
var labelRE = regexp.MustCompile(`\pL[.:-]+$`)

// spokenRanges turns "50-100" into "50 to 100", which the voice otherwise
// sometimes reads as "5100". Anything that does not count up is left alone:
// scores ("5-4"), financial years ("2025-26"), phone numbers, dates, times.
func spokenRanges(text string) string {
	text = rupeeRangeRE.ReplaceAllStringFunc(text, func(s string) string {
		p := rupeeRangeRE.FindStringSubmatch(s)
		if !countsUp(p[1], p[2]) {
			return s
		}
		if p[3] != "" {
			return p[1] + " to " + p[2] + " " + p[3] + " rupees"
		}
		return indianNumber(p[1]) + " to " + indianNumber(p[2]) + " rupees"
	})
	var out strings.Builder
	last := 0
	for _, m := range rangeRE.FindAllStringSubmatchIndex(text, -1) {
		from, to, rest := text[m[4]:m[5]], text[m[6]:m[7]], text[m[1]:]
		if !countsUp(from, to) || rangeGoesOnRE.MatchString(rest) {
			continue
		}
		out.WriteString(text[last:m[4]] + from + " to " + to)
		last = m[1]
	}
	return out.String() + text[last:]
}

// rangeGoesOnRE matches what follows two numbers that are part of something
// longer: "1-800-555", "10-11:30", "3-4x4".
var rangeGoesOnRE = regexp.MustCompile(`^(?:[-–—:/]\d|[\pL_])`)

func countsUp(from, to string) bool {
	a, errA := strconv.ParseFloat(strings.ReplaceAll(from, ",", ""), 64)
	b, errB := strconv.ParseFloat(strings.ReplaceAll(to, ",", ""), 64)
	padded := func(s string) bool { return len(s) > 1 && s[0] == '0' && s[1] != '.' }
	return errA == nil && errB == nil && a < b && !padded(from) && !padded(to)
}

// spokenSlashes replaces a slash between words, which the voice sometimes
// garbles, with the word: "Harvard/HBR" becomes "Harvard slash HBR". It leaves numbers and units
// ("24/7", "80 km/h") to audio.cpp.
func spokenSlashes(text string) string {
	var out strings.Builder
	for {
		m := slashRE.FindStringSubmatchIndex(text)
		if m == nil {
			out.WriteString(text)
			return out.String()
		}
		left, right := text[m[2]:m[3]], strings.TrimLeft(text[m[4]:m[5]], `("'“‘`)
		gap := text[m[3]:m[4]]
		sep := " slash "
		switch before := strings.TrimRight(text[:m[2]], " "); {
		case !strings.Contains(gap, " ") && (isNumber(left) && isNumber(right) || before != "" && isNumber(before[len(before)-1:]) && len(left) <= 3):
			sep = "/"
		case strings.EqualFold(left, "and") || len(left) <= 4 && len(right) <= 4 && isUpper(left) && isUpper(right):
			sep = " " // "and/or", "TCP/IP"
		}
		out.WriteString(text[:m[3]])
		out.WriteString(strings.Replace(strings.TrimSpace(strings.ReplaceAll(gap, "/", "")), " ", "", -1) + sep)
		text = text[m[4]:] // the right word may have a slash after it too
	}
}

func isNumber(s string) bool {
	return !strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsDigit(r) })
}

func isUpper(s string) bool {
	return !strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsUpper(r) })
}

// indianNumber puts a grouped or plain integer into crore, lakh and thousand,
// leaving the small numbers in between as digits.
func indianNumber(s string) string {
	n, err := strconv.ParseInt(strings.ReplaceAll(s, ",", ""), 10, 64)
	if err != nil || n < 100_000 {
		return strings.ReplaceAll(s, ",", "")
	}
	var parts []string
	for _, u := range []struct {
		size int64
		name string
	}{{10_000_000, " crore"}, {100_000, " lakh"}, {1000, " thousand"}, {1, ""}} {
		if q := n / u.size; q > 0 {
			parts = append(parts, strconv.FormatInt(q, 10)+u.name)
			n %= u.size
		}
	}
	return strings.Join(parts, " ")
}
