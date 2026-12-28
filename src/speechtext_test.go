package main

import "testing"

func TestSpokenNumbers(t *testing.T) {
	for in, want := range map[string]string{
		"The price is Rs. 45,00,000, payable by 14.01.2026.": "The price is 45 lakh rupees, payable by 14 January 2026.",
		"₹32.5 lakh":                  "32.5 lakh rupees",
		"Rs 1,23,45,678/- only":       "1 crore 23 lakh 45 thousand 678 rupees only",
		"INR 500":                     "500 rupees",
		"Rs. 1,250.50":                "1250 rupees and 50 paise",
		"Rs.1,250.05":                 "1250 rupees and 5 paise",
		"₹100.00":                     "100 rupees",
		"a crowd of 12,34,567 people": "a crowd of 12 lakh 34 thousand 567 people",
		"on 21/03/2026 and 1-2-1999":  "on 21 March 2026 and 1 February 1999",
		"2,400 sq. ft. and more":      "2,400 square feet and more",
		"It is 90 sq. mtrs. The rest": "It is 90 square metres. The rest",
		"It is 90 sq ft.":             "It is 90 square feet.",
		// Left for audio.cpp, or not what they look like.
		"$1,250.50 and 1,234,567":      "$1,250.50 and 1,234,567",
		"version 10.13.2026, 1.2.3":    "version 10.13.2026, 1.2.3",
		"hrs 500, cars 20, 31.02.2026": "hrs 500, cars 20, 31.02.2026",
		"":                             "",
	} {
		if got := spokenNumbers(in); got != want {
			t.Errorf("spokenNumbers(%q)\n got %q\nwant %q", in, got, want)
		}
	}
}

func TestSpokenPhones(t *testing.T) {
	const mobile = "9 8 7 6 5, 4 3 2 1 0"
	for in, want := range map[string]string{
		"Call 9876543210.":                     "Call " + mobile + ".",
		"98765-43210 or 98765 43210":           mobile + " or " + mobile,
		"Ph:9876543210":                        "Ph:" + mobile,
		"+919876543210, +91 98765 43210":       "plus 9 1, " + mobile + ", plus 9 1, " + mobile,
		"+91-98765-43210 and (+91-9876543210)": "plus 9 1, " + mobile + " and (plus 9 1, " + mobile + ")",
		"91-9876543210":                        "9 1, " + mobile,
		"022-26543210":                         "0 2 2, 2 6 5 4, 3 2 1 0",
		"+91 22 2654 3210, (022) 26543210":     "plus 9 1, 2 2, 2 6 5 4, 3 2 1 0, 0 2 2, 2 6 5 4, 3 2 1 0",
		"1800-123-4567 or 1-800-555-0199":      "1 8 0 0, 1 2 3, 4 5 6 7 or 1, 8 0 0, 5 5 5, 0 1 9 9",
		"+44 20 7946 0958, 987-654-3210":       "plus 4 4, 2 0, 7 9 4 6, 0 9 5 8, 9 8 7, 6 5 4, 3 2 1 0",
		"Call 9876543210 2 times":              "Call " + mobile + " 2 times",
		"+91 98765 43210 25 people":            "plus 9 1, " + mobile + " 25 people",
		// Not phone numbers.
		"₹9876543210 and Rs. 1234567890": "987 crore 65 lakh 43 thousand 210 rupees and 123 crore 45 lakh 67 thousand 890 rupees",
		"$9876543210, 1234567890.55":     "$9876543210, 1234567890.55",
		"10000-20000, 60000-70000":       "10000 to 20000, 60000 to 70000",
		"2019-2024 100, 2026-12-28":      "2019 to 2024 100, 2026-12-28",
		"98765432101, 123456789, +5":     "98765432101, 123456789, +5",
		"AB9876543210, 4-6 of 2025-26":   "AB9876543210, 4 to 6 of 2025-26",
	} {
		if got := spokenNumbers(in); got != want {
			t.Errorf("spokenNumbers(%q)\n got %q\nwant %q", in, got, want)
		}
	}
}

func TestSpokenRanges(t *testing.T) {
	for in, want := range map[string]string{
		"50-100 years of progress":       "50 to 100 years of progress",
		"pages 10–12, 3 - 5% and 1.5-2":  "pages 10 to 12, 3 to 5% and 1.5 to 2",
		"1,000-2,000 (2019-2024), #5-7.": "1,000 to 2,000 (2019 to 2024), number 5 to 7.",
		"a 5-10-fold rise in 7-8 days":   "a 5 to 10-fold rise in 7 to 8 days",
		"Rs. 10-20 lakh":                 "10 to 20 lakh rupees",
		"₹1,00,000-₹2,50,000":            "1 lakh to 2 lakh 50 thousand rupees",
		"5-10 lakh people":               "5 to 10 lakh people",
		// Not ranges.
		"won 5-4 in 2025-26":                          "won 5-4 in 2025-26",
		"2026-12-28, 3:30-4:30, 10-11:30, 01-02":      "2026-12-28, 3:30-4:30, 10-11:30, 01-02",
		"GTG-50014, COVID-19, F-16-18, 20-year, 4-6x": "GTG-50014, COVID-19, F-16-18, 20-year, 4-6x",
	} {
		if got := spokenNumbers(in); got != want {
			t.Errorf("spokenNumbers(%q)\n got %q\nwant %q", in, got, want)
		}
	}
}

func TestSpokenSymbols(t *testing.T) {
	for in, want := range map[string]string{
		"a Harvard/HBR review":                    "a Harvard slash HBR review",
		"a work friend / coworker":                "a work friend slash coworker",
		"Renaissance / 50-100 years / Cybercab":   "Renaissance slash 50 to 100 years slash Cybercab",
		"red/green/blue and/or TCP/IP":            "red slash green slash blue and or TCP IP",
		"open 24/7 at 80 km/h, 1/2 cup":           "open 24/7 at 80 km/h, 1/2 cup",
		"₹500/month":                              "500 rupees per month",
		"(yes)/(no)":                              "(yes) slash (no)",
		"Case no. 1234/2025, 7/1998":              "Case no. 1234 of 2025, 7 of 1998",
		"on 45/13/2025 at a/2025":                 "on 45/13/2025 at a slash 2025",
		"from #38 to #7":                          "from number 38 to number 7",
		"thinking: #14, #6 and C#, #hashtag, a#1": "thinking: number 14, number 6 and C#, #hashtag, a#1",
	} {
		if got := spokenNumbers(in); got != want {
			t.Errorf("spokenNumbers(%q)\n got %q\nwant %q", in, got, want)
		}
	}
}

func TestPlainText(t *testing.T) {
	for in, want := range map[string]string{
		"statement [3]. next":                                    "statement. next.",
		"item [4], a [[1]] b":                                    "item, a b.",
		"shown [1][2] and [1, 3]":                                "shown and.",
		"shared intelligence with partners [1#1][1#2][1#7].":     "shared intelligence with partners.",
		"using Radio Lengo Songo [1#117][1#119]; a French firm.": "using Radio Lengo Songo; a French firm.",
		"- **GTG-20006, Russian espionage:** An actor targeted organisations [1#14][1#16][1#1028].\n- next [2#3, 12#4]": "GTG-20006, Russian espionage: An actor targeted organisations.\nnext.",
		"operations and fraud 1#1.":        "operations and fraud.",
		"groups 1#14[1#28], and more 2#3":  "groups, and more.",
		"1. AI-augmented cyber operations": "1. AI-augmented cyber operations.",
		// As Open WebUI sends it: no heading marks, no blank lines.
		"Fan fiction\nDylan is dismissive.\nGeneral advice\n9 people": "Fan fiction.\nDylan is dismissive.\nGeneral advice.\n9 people.",
		"a review of the\nHarvard list":                               "a review of the\nHarvard list.",
		"**15.\nGenerating images**":                                  "15.\nGenerating images.",
		"## 1\\. Title":                                               "1. Title.",
		"issue #12 and [a#b]":                                         "issue #12 and [a#b].",
		"[2023] UKSC 5":                                               "[2023] UKSC 5.",
		"Methods². text¹²³ more":                                      "Methods. text more.",
		"90 m² and x²":                                                "90 sq m and x squared.",
		"[1]":                                                         "",
		"hello?":                                                      "hello?",
		"He said \"yes\"":                                             "He said \"yes\".",
		"## Key points\n\n- **Price:** *high*\n- `rent` due\n1. First": "Key points.\n\nPrice: high.\nrent due.\n1. First.",
		"wrapped\nline here\n\nnew":                                    "wrapped\nline here.\n\nnew.",
		"See [the Act](https://x.in/a_(b)) at https://www.x.in/a?b=1.": "See the Act at x.in.",
		"| Item | Cost |\n|---|---|\n| Rent | 5 |":                     "Item, Cost.\n\nRent, 5.",
		"signed on ____ day of ____ by snake_case_name":                "signed on blank day of blank by snake_case_name.",
		"2 * 3 * 4 and 2*3*4":                                          "2 * 3 * 4 and 2*3*4.",
		"Done ✅ 👍🏽 at 20°C":                                            "Done at 20°C.",
		"```go\nx := 1\n```":                                           "x := 1.",
	} {
		if got := plainText(in); got != want {
			t.Errorf("plainText(%q)\n got %q\nwant %q", in, got, want)
		}
	}
	if got := speakable("- Area 2,400 sq. ft.\n- 90 m² for ₹45,00,000"); got != "Area 2,400 square feet.\n90 square metres for 45 lakh rupees." {
		t.Errorf("speakable: got %q", got)
	}
}

func TestSpeakableEmoji(t *testing.T) {
	for in, want := range map[string]string{
		"👍":           "thumbs up emoji.",
		"👍🏽👍 ✅.":      "thumbs up emoji, check mark button emoji.",
		"🇮🇳":          "flag of India emoji.",
		"👨‍👩‍👧":       "family, man, woman, girl emoji.",
		"❤️":          "red heart emoji.",
		"1️⃣ First 👍": "1 First.",
		"Great job 🎉": "Great job.",
		"---":         "",
		"[1]":         "",
		"...":         "",
		"":            "",
	} {
		if got := speakable(in); got != want {
			t.Errorf("speakable(%q) = %q, want %q", in, got, want)
		}
	}
}
