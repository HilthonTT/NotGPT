package tokenizer

import (
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// The test vocabulary: 256 = "ab", 257 = "abc", then the special tokens 258 and 259.
var (
	testMerges  = [][2]int32{{'a', 'b'}, {256, 'c'}}
	testSpecial = []string{"<|end|>", "<|end|>!"}
)

func newTestTokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	tok, err := New(testMerges, testSpecial)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// TestSplit checks the chunks against GPT-2's pre-tokenizer.
func TestSplit(t *testing.T) {
	cases := map[string][]string{
		"Hello world":   {"Hello", " world"},
		"don't":         {"don", "'t"},
		"a  b":          {"a", " ", " b"},
		"x\n\ny":        {"x", "\n", "\n", "y"},
		"end  ":         {"end", "  "},
		" 42!? 7":       {" 42", "!?", " 7"},
		"héllo wörld":   {"héllo", " wörld"},
		"a\xffb":        {"a", "\xff", "b"},
		"x \n y":        {"x", " \n", " y"},
		"it's... 'ok'.": {"it", "'s", "...", " '", "ok", "'."},
	}
	for text, want := range cases {
		got := slices.Collect(Split(text))
		if !slices.Equal(got, want) {
			t.Errorf("Split(%q) = %q, want %q", text, got, want)
		}
		if strings.Join(got, "") != text {
			t.Errorf("the chunks of %q do not join back into it", text)
		}
	}
}

// TestEncode checks merges and the round trip through Decode.
func TestEncode(t *testing.T) {
	tok := newTestTokenizer(t)
	if got, want := tok.Encode("abc abc ab"), []int32{257, ' ', 257, ' ', 256}; !slices.Equal(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
	// Merges never cross a chunk boundary: "a" and "b" are in different chunks here.
	if got, want := tok.Encode("a b"), []int32{'a', ' ', 'b'}; !slices.Equal(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
	for _, text := range []string{"", "abcabc ab\nc", "héllo 🙂 wörld", "<|end|> stays text"} {
		ids := tok.Encode(text)
		if got := tok.Decode(ids); got != text {
			t.Errorf("Decode(Encode(%q)) = %q", text, got)
		}
		if n := tok.CountTokens(text); n != len(ids) {
			t.Errorf("CountTokens(%q) = %d, want %d", text, n, len(ids))
		}
		for _, id := range ids {
			if tok.IsSpecial(id) {
				t.Errorf("Encode(%q) produced special token %d", text, id)
			}
		}
	}
}

// TestEncodeWithSpecial checks that special tokens are recognized, longest first.
func TestEncodeWithSpecial(t *testing.T) {
	tok := newTestTokenizer(t)
	end, endBang := tok.SpecialID("<|end|>"), tok.SpecialID("<|end|>!")
	cases := map[string][]int32{
		"<|end|>":            {end},
		"ab<|end|><|end|>":   {256, end, end},
		"<|end|>! x":         {endBang, ' ', 'x'},
		"c<|end|":            {'c', '<', '|', 'e', 'n', 'd', '|'},
		"abc<|end|>abc<|end": {257, end, 257, '<', '|', 'e', 'n', 'd'},
	}
	for text, want := range cases {
		got := tok.EncodeWithSpecial(text)
		if !slices.Equal(got, want) {
			t.Errorf("EncodeWithSpecial(%q) = %v, want %v", text, got, want)
		}
		if decoded := tok.Decode(got); decoded != text {
			t.Errorf("Decode gives %q, want %q", decoded, text)
		}
	}
}

// TestNewRejectsBadVocab checks the validation in New.
func TestNewRejectsBadVocab(t *testing.T) {
	cases := map[string]struct {
		merges  [][2]int32
		special []string
	}{
		"unknown token":    {[][2]int32{{'a', 256}}, nil},
		"negative token":   {[][2]int32{{-1, 'a'}}, nil},
		"repeated merge":   {[][2]int32{{'a', 'b'}, {'a', 'b'}}, nil},
		"empty special":    {nil, []string{""}},
		"repeated special": {nil, []string{"<s>", "<s>"}},
	}
	for name, tc := range cases {
		if _, err := New(tc.merges, tc.special); err == nil {
			t.Errorf("%s: New accepted it", name)
		}
	}
}

// TestTokenIDs checks the ID ranges.
func TestTokenIDs(t *testing.T) {
	tok := newTestTokenizer(t)
	if got := tok.VocabSize(); got != 256+2+2 {
		t.Errorf("VocabSize() = %d, want 260", got)
	}
	if got := tok.SpecialID("<|end|>"); got != 258 {
		t.Errorf("SpecialID = %d, want 258", got)
	}
	if got := tok.SpecialID("<|nope|>"); got != -1 {
		t.Errorf("SpecialID of an unknown token = %d, want -1", got)
	}
	for id, want := range map[int32]bool{-1: false, 'a': false, 257: false, 258: true, 259: true, 260: false} {
		if got := tok.IsSpecial(id); got != want {
			t.Errorf("IsSpecial(%d) = %v, want %v", id, got, want)
		}
	}
	if got := string(tok.TokenBytes(257)); got != "abc" {
		t.Errorf("TokenBytes(257) = %q, want %q", got, "abc")
	}
	if tok.TokenBytes(260) != nil {
		t.Error("TokenBytes of an unknown ID is not nil")
	}
}

// TestStreamDecoder checks that streaming byte by byte gives the same text as Decode and never
// splits a character.
func TestStreamDecoder(t *testing.T) {
	tok := newTestTokenizer(t)
	text := "héllo 🙂 abc"
	d := tok.NewStreamDecoder()
	var out strings.Builder
	for _, id := range tok.Encode(text) {
		piece := d.Push(id)
		if strings.ContainsRune(piece, '\uFFFD') {
			t.Fatalf("Push returned a broken character in %q", piece)
		}
		out.WriteString(piece)
	}
	out.WriteString(d.Flush())
	if out.String() != text {
		t.Errorf("streamed %q, want %q", out.String(), text)
	}

	// An incomplete character at the end comes out of Flush as U+FFFD.
	if got := d.Push(0xE2); got != "" {
		t.Errorf("Push of a lead byte returned %q", got)
	}
	if got := d.Flush(); got != "\uFFFD" {
		t.Errorf("Flush() = %q, want U+FFFD", got)
	}
	// An invalid byte does not hold back the text after it.
	d.Push(0xE2)
	if got := d.Push('x'); got != "\uFFFDx" {
		t.Errorf("Push after an invalid byte = %q, want %q", got, "\uFFFDx")
	}
}

// TestSaveLoad checks the file round trip and that the hash follows the vocabulary.
func TestSaveLoad(t *testing.T) {
	tok := newTestTokenizer(t)
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := tok.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Hash() != tok.Hash() || !slices.Equal(loaded.Merges(), tok.Merges()) ||
		!slices.Equal(loaded.SpecialTokens(), tok.SpecialTokens()) {
		t.Error("the loaded tokenizer differs from the saved one")
	}
	other, err := New(testMerges[:1], testSpecial)
	if err != nil {
		t.Fatal(err)
	}
	if other.Hash() == tok.Hash() {
		t.Error("different vocabularies have the same hash")
	}
	if _, err := FromJSON([]byte(`{"merges":[[1,300]]}`)); err == nil {
		t.Error("FromJSON accepted a merge of an unknown token")
	}
}

// TestConcurrentEncode checks that goroutines sharing the cache get the same tokens.
func TestConcurrentEncode(t *testing.T) {
	tok := newTestTokenizer(t)
	text := strings.Repeat("abc ab ca bca ", 50)
	want := tok.Encode(text)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if got := tok.Encode(text); !slices.Equal(got, want) {
				t.Error("a concurrent Encode gave different tokens")
			}
		})
	}
	wg.Wait()
}
