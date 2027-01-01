package train

import (
	"math"
	"strings"
	"testing"

	"notgpt/model/chatfmt"
	"notgpt/model/gpt"
	"notgpt/model/tokenizer"
)

// constantModel returns a model that always predicts token next.
func constantModel(t *testing.T, vocabSize, maxSeqLen int, next int32) *gpt.Model {
	t.Helper()
	const channels = 8
	m, err := gpt.New(gpt.Config{VocabSize: vocabSize, MaxSeqLen: maxSeqLen, NumLayers: 1, NumHeads: 2, Channels: channels}, 1)
	if err != nil {
		t.Fatal(err)
	}
	// With no gain the final layer norm outputs its bias, whatever the input. That bias matches
	// only the embedding of next.
	clear(m.Params.LNFGain)
	clear(m.Params.LNFBias)
	clear(m.Params.TokenEmb)
	m.Params.LNFBias[0] = 1
	m.Params.TokenEmb[int(next)*channels] = 1
	return m
}

func TestGenerate(t *testing.T) {
	tok, err := tokenizer.New(nil, chatfmt.SpecialTokens())
	if err != nil {
		t.Fatal(err)
	}
	end, endOfText := tok.SpecialID(chatfmt.End), tok.SpecialID(chatfmt.EndOfText)
	cases := map[string]struct {
		maxSeqLen, promptLen, n int
		next                    int32
		want                    int // the number of tokens generated
	}{
		"short prompt":            {8, 1, 3, 'a', 3},
		"no tokens":               {8, 1, 0, 'a', 0},
		"negative n":              {8, 1, -1, 'a', 0},
		"prompt fills the window": {8, 8, 4, 'a', 4},
		"prompt over the window":  {8, 20, 4, 'a', 4},
		"prompt nearly fills it":  {8, 7, 4, 'a', 4},
		"n over the window":       {8, 20, 100, 'a', 5}, // 4 positions, and one token not fed
		"window of one":           {1, 3, 5, 'a', 1},
		"end":                     {8, 1, 3, end, 0},
		"end of text":             {8, 1, 3, endOfText, 0},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			m := constantModel(t, tok.VocabSize(), c.maxSeqLen, c.next)
			got, err := Generate(m, tok, make([]int32, c.promptLen), c.n, gpt.NewGreedySampler())
			if err != nil {
				t.Fatal(err)
			}
			if want := strings.Repeat("a", c.want); got != want {
				t.Errorf("got %q, want %q", got, want)
			}
		})
	}

	m := constantModel(t, tok.VocabSize(), 8, 'a')
	for name, prompt := range map[string][]int32{"empty": nil, "unknown token": {int32(tok.VocabSize())}} {
		if _, err := Generate(m, tok, prompt, 3, gpt.NewGreedySampler()); err == nil {
			t.Errorf("%s prompt: want an error", name)
		}
	}
}

func TestFormatDuration(t *testing.T) {
	cases := map[float64]string{
		0: "-", -5: "-", math.Inf(1): "-", math.Inf(-1): "-",
		0.5: "0s", 12.9: "12s", 60: "1m00s", 250: "4m10s",
		3600: "1h00m", 7500: "2h05m", 47 * 3600: "47h00m", 76 * 3600: "3d4h",
		1e10: "115740d17h", // more than a time.Duration holds
	}
	for sec, want := range cases {
		if got := FormatDuration(sec); got != want {
			t.Errorf("FormatDuration(%v) = %q, want %q", sec, got, want)
		}
	}
	if got := FormatDuration(math.NaN()); got != "-" {
		t.Errorf("FormatDuration(NaN) = %q, want -", got)
	}
}
