package tokenizer

import (
	"strings"
	"testing"
)

// TestStreamDecoderMatchesDecode checks that streaming one token at a time gives the same text
// as Decode, including for invalid UTF-8 that spans several tokens.
func TestStreamDecoderMatchesDecode(t *testing.T) {
	tok := newTestTokenizer(t)
	cases := [][]int32{
		{0xFF, 0xFE, 'x'},             // a run of invalid bytes, one per token
		{'a', 0xFF, 0xFE},             // a run of invalid bytes at the end
		{0xFF, 0xE2, 0x82, 0xAC, 'b'}, // an invalid byte, then a character split over tokens
		{0xE2, 0x82, 0xFF, 'c'},       // a cut-off character, then an invalid byte
		{0xF0, 0x9F, 0x99, 0x82, 258}, // a character split over tokens, then a special token
		{'a', 257, -1, 1000, 'b'},     // unknown IDs are skipped
	}
	for _, ids := range cases {
		d := tok.NewStreamDecoder()
		var out strings.Builder
		for _, id := range ids {
			out.WriteString(d.Push(id))
		}
		out.WriteString(d.Flush())
		if want := tok.Decode(ids); out.String() != want {
			t.Errorf("streaming %v gave %q, Decode gave %q", ids, out.String(), want)
		}
	}
}
