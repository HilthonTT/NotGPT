package data

import (
	"html"
	"regexp"
	"strings"
)

var (
	reRef      = regexp.MustCompile(`(?s)<ref[^>]*/>|<ref[^>]*>.*?</ref>`)
	reComment  = regexp.MustCompile(`(?s)<!--.*?-->`)
	reTag      = regexp.MustCompile(`</?[a-zA-Z][^>]*>`)
	reFileLink = regexp.MustCompile(`(?i)\[\[(File|Image|Category):[^\[\]]*(\[\[[^\]]*\]\][^\[\]]*)*\]\]`)
	reLink     = regexp.MustCompile(`\[\[([^\]|]*\|)?([^\]]*)\]\]`)
	reExtLink  = regexp.MustCompile(`\[https?://[^ \]]+ ?([^\]]*)\]`)
	reHeading  = regexp.MustCompile(`(?m)^=+\s*(.*?)\s*=+\s*$`)
	reQuotes   = regexp.MustCompile(`'{2,}`)
	reMagic    = regexp.MustCompile(`__[A-Z]+__`)
	reBlank    = regexp.MustCompile(`\n{3,}`)
)

// CleanWikitext strips the most common wikitext markup. It is crude on purpose.
func CleanWikitext(s string) string {
	s = reComment.ReplaceAllString(s, "")
	s = reRef.ReplaceAllString(s, "")
	s = stripNested(s, "{{", "}}")
	s = stripNested(s, "{|", "|}")
	s = reFileLink.ReplaceAllString(s, "")
	s = reLink.ReplaceAllString(s, "$2")
	s = reExtLink.ReplaceAllString(s, "$1")
	s = reTag.ReplaceAllString(s, "")
	s = reHeading.ReplaceAllString(s, "\n$1\n")
	s = reQuotes.ReplaceAllString(s, "")
	s = reMagic.ReplaceAllString(s, "")
	s = html.UnescapeString(s)
	var lines []string
	for l := range strings.SplitSeq(s, "\n") {
		l = strings.TrimSpace(l)
		if strings.HasPrefix(l, "*") || strings.HasPrefix(l, "#") {
			l = strings.TrimSpace(strings.TrimLeft(l, "*#:"))
			if l != "" { // a bullet whose text was all markup
				l = "- " + l
			}
		}
		lines = append(lines, l)
	}
	return strings.TrimSpace(reBlank.ReplaceAllString(strings.Join(lines, "\n"), "\n\n"))
}

func stripNested(s, open, close string) string {
	var b strings.Builder
	depth := 0
	for i := 0; i < len(s); {
		switch {
		case strings.HasPrefix(s[i:], open):
			depth++
			i += len(open)
		case depth > 0 && strings.HasPrefix(s[i:], close):
			depth--
			i += len(close)
		default:
			if depth == 0 {
				b.WriteByte(s[i])
			}
			i++
		}
	}
	return b.String()
}
