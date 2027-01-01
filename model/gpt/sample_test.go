package gpt

import (
	"math"
	"slices"
	"testing"
)

// sampleCounts draws n tokens and returns how often each one came up.
func sampleCounts(s *Sampler, logits []float32, history []int32, n int) []int {
	counts := make([]int, len(logits))
	for range n {
		counts[s.Sample(logits, history)]++
	}
	return counts
}

// TestSampleDistribution checks that samples follow softmax(logits / temperature).
func TestSampleDistribution(t *testing.T) {
	logits := []float32{0, 2, -1, 1}
	const n = 100_000
	for _, temperature := range []float32{0.5, 1, 2} {
		s := &Sampler{Temperature: temperature}
		s.Reseed(1)
		counts := sampleCounts(s, logits, nil, n)
		want := make([]float32, len(logits))
		for i, v := range logits {
			want[i] = v / temperature
		}
		softmaxInPlace(want)
		for i, count := range counts {
			if got := float64(count) / n; math.Abs(got-float64(want[i])) > 0.01 {
				t.Errorf("temperature %g: token %d has frequency %.3f, want %.3f", temperature, i, got, want[i])
			}
		}
	}
}

// TestSampleFilters checks which tokens each filter lets through.
func TestSampleFilters(t *testing.T) {
	negInf, nan := float32(math.Inf(-1)), float32(math.NaN())
	ln := func(p float64) float32 { return float32(math.Log(p)) }
	probs := []float32{ln(0.15), ln(0.5), ln(0.05), ln(0.3)}
	cases := map[string]struct {
		sampler Sampler
		logits  []float32
		want    []int32 // the tokens that should come up
	}{
		"no filter":       {Sampler{Temperature: 1}, probs, []int32{0, 1, 2, 3}},
		"greedy":          {Sampler{}, probs, []int32{1}},
		"top-k":           {Sampler{Temperature: 1, TopK: 2}, probs, []int32{1, 3}},
		"top-k too large": {Sampler{Temperature: 1, TopK: 9}, probs, []int32{0, 1, 2, 3}},
		"top-p":           {Sampler{Temperature: 1, TopP: 0.7}, probs, []int32{1, 3}},
		"tiny top-p":      {Sampler{Temperature: 1, TopP: 1e-6}, probs, []int32{1}},
		"ruled out":       {Sampler{Temperature: 1}, []float32{negInf, 1, nan, 1}, []int32{1, 3}},
		"greedy with NaN": {Sampler{}, []float32{nan, 1, 2, 0}, []int32{2}},
		"infinite logit":  {Sampler{Temperature: 1}, []float32{0, float32(math.Inf(1)), 0, 0}, []int32{1}},
		"infinite temp":   {Sampler{Temperature: float32(math.Inf(1))}, []float32{0, negInf, 1, 0}, []int32{0, 2, 3}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			s := tc.sampler
			s.Reseed(1)
			var got []int32
			for id, count := range sampleCounts(&s, tc.logits, nil, 2000) {
				if count > 0 {
					got = append(got, int32(id))
				}
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("sampled tokens %v, want %v", got, tc.want)
			}
		})
	}
}

// TestRepetitionPenalty checks the penalty through the greedy choice.
func TestRepetitionPenalty(t *testing.T) {
	cases := map[string]struct {
		logits  []float32
		history []int32
		window  int
		want    int32
	}{
		"positive logit":         {[]float32{3, 2}, []int32{0}, 8, 1},
		"negative logit":         {[]float32{-2, -3}, []int32{0}, 8, 1},
		"applied once per token": {[]float32{5, 2}, []int32{0, 0, 0}, 8, 0},
		"outside the window":     {[]float32{3, 2}, []int32{0, 1}, 1, 0},
		"negative window":        {[]float32{3, 2}, []int32{0}, -1, 0},
		"unknown tokens":         {[]float32{3, 2}, []int32{-1, 99}, 8, 0},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			s := &Sampler{RepetitionPenalty: 2, RepetitionWindow: tc.window}
			before := slices.Clone(tc.logits)
			if got := s.Sample(tc.logits, tc.history); got != tc.want {
				t.Errorf("Sample() = %d, want %d", got, tc.want)
			}
			if !slices.Equal(tc.logits, before) {
				t.Error("Sample changed the logits")
			}
		})
	}
}

// TestSamplerSeed checks that reseeding repeats the same choices, and that a sampler without
// its own generator works.
func TestSamplerSeed(t *testing.T) {
	logits := make([]float32, 50)
	draw := func(s *Sampler) []int32 {
		out := make([]int32, 20)
		for i := range out {
			out[i] = s.Sample(logits, nil)
		}
		return out
	}
	s := NewSampler(5)
	first := draw(s)
	s.Reseed(5)
	if again := draw(s); !slices.Equal(first, again) {
		t.Errorf("the same seed gave %v, then %v", first, again)
	}
	draw(&Sampler{Temperature: 1})
}

// TestSamplerValidate checks the accepted range of each setting.
func TestSamplerValidate(t *testing.T) {
	for _, s := range []*Sampler{NewSampler(1), NewGreedySampler()} {
		if err := s.Validate(); err != nil {
			t.Errorf("a default sampler was rejected: %v", err)
		}
	}
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, s := range []Sampler{
		{Temperature: -1}, {Temperature: nan}, {Temperature: inf},
		{TopK: -1},
		{TopP: -0.1}, {TopP: 1.1}, {TopP: nan},
		{RepetitionPenalty: 0.5}, {RepetitionPenalty: nan}, {RepetitionPenalty: inf},
		{RepetitionWindow: -1},
	} {
		if s.Validate() == nil {
			t.Errorf("Validate accepted %+v", s)
		}
	}
}
