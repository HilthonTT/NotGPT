package tokenizer

import (
	"iter"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Split cuts text into the chunks that BPE encodes one at a time, so a merge never crosses a
// chunk boundary. This keeps words, numbers and punctuation apart: "dog." and "dog!" share the
// token for "dog". Joining the chunks gives back the text, invalid UTF-8 included.
//
// It follows GPT-2's pre-tokenizer pattern:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// so a word, number or punctuation run takes one leading space with it.
func Split(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		for rest := text; len(rest) > 0; {
			n := chunkLen(rest)
			if !yield(rest[:n]) {
				return
			}
			rest = rest[n:]
		}
	}
}

// charClass groups characters into the runs that make up a chunk.
type charClass int

const (
	classSpace charClass = iota
	classLetter
	classNumber
	classOther // punctuation, symbols and invalid UTF-8
)

func classOf(r rune) charClass {
	switch {
	case unicode.IsSpace(r):
		return classSpace
	case unicode.IsLetter(r):
		return classLetter
	case unicode.IsNumber(r):
		return classNumber
	}
	return classOther
}

// contractions are the English suffixes that become chunks of their own, as in "don" + "'t".
var contractions = []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}

// chunkLen returns the length in bytes of the chunk at the start of s, which must not be empty.
func chunkLen(s string) int {
	for _, suffix := range contractions {
		if strings.HasPrefix(s, suffix) {
			return len(suffix)
		}
	}

	// A word, number or punctuation run, with at most one leading space.
	start := 0
	if s[0] == ' ' && len(s) > 1 {
		start = 1
	}
	r, _ := utf8.DecodeRuneInString(s[start:])
	if class := classOf(r); class != classSpace {
		return start + runLen(s[start:], class)
	}

	// Whitespace. When something follows, its last character is left for the next chunk, so
	// that a space can lead the word after it.
	n := runLen(s, classSpace)
	if n == len(s) {
		return n
	}
	if _, lastSize := utf8.DecodeLastRuneInString(s[:n]); n > lastSize {
		return n - lastSize
	}
	return n
}

// runLen returns the length in bytes of the run of class characters at the start of s.
func runLen(s string, class charClass) int {
	for i, r := range s {
		if classOf(r) != class {
			return i
		}
	}
	return len(s)
}
