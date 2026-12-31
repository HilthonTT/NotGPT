package gpt

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// newTestSession returns a session on a tiny model with weights large enough that the layers
// visibly change the output.
func newTestSession(t *testing.T) *Session {
	t.Helper()
	m, err := New(tinyCfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	for i := range m.weights {
		// The offset also makes the biases, which start at 0, take part.
		m.weights[i] = m.weights[i]*3 + 0.01*float32(i%7)
	}
	return m.NewSession()
}

// checkLogits compares the softmax of logits with Forward's probabilities after tokens.
func checkLogits(t *testing.T, m *Model, tokens []int32, logits []float32) {
	t.Helper()
	if _, err := m.Forward(tokens, nil, 1, len(tokens)); err != nil {
		t.Fatal(err)
	}
	got := slices.Clone(logits)
	softmaxInPlace(got)
	for i, want := range m.Probs(0, len(tokens)-1) {
		if math.Abs(float64(got[i]-want)) > 1e-5 {
			t.Fatalf("after %v: prob[%d] = %g, Forward gives %g", tokens, i, got[i], want)
		}
	}
}

// TestSessionMatchesForward checks cached inference against the full forward pass at every
// length up to a full context window.
func TestSessionMatchesForward(t *testing.T) {
	s := newTestSession(t)
	tokens := []int32{3, 1, 4, 1, 5, 9, 2, 6}
	for i, token := range tokens {
		logits, err := s.Feed(token)
		if err != nil {
			t.Fatal(err)
		}
		checkLogits(t, s.model, tokens[:i+1], logits)
	}
	if s.Remaining() != 0 {
		t.Errorf("Remaining() = %d, want 0", s.Remaining())
	}
	// Feeding everything in one call gives the same result.
	s.Reset()
	logits, err := s.Feed(tokens...)
	if err != nil {
		t.Fatal(err)
	}
	checkLogits(t, s.model, tokens, logits)
}

// TestSessionSetTokens checks that reusing a cached prefix does not change the logits.
func TestSessionSetTokens(t *testing.T) {
	s := newTestSession(t)
	for _, tokens := range [][]int32{
		{3, 1, 4, 1},    // empty cache
		{3, 1, 4, 1, 5}, // extends the cache
		{3, 1, 4, 1, 5}, // fully cached
		{3, 1, 7, 2},    // diverges
		{3, 1},          // a prefix of the cache
		{8, 8},          // nothing shared
	} {
		logits, err := s.SetTokens(tokens)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s.Tokens(), tokens) {
			t.Fatalf("Tokens() = %v, want %v", s.Tokens(), tokens)
		}
		checkLogits(t, s.model, tokens, logits)
	}
}

// TestSessionRejectsBadInput checks that rejected calls leave the cache as it was.
func TestSessionRejectsBadInput(t *testing.T) {
	s := newTestSession(t)
	cached := []int32{1, 2, 3}
	if _, err := s.Feed(cached...); err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		tokens []int32
		want   error // nil accepts any error
	}{
		"no tokens":      {nil, ErrNoTokens},
		"too many":       {make([]int32, 9), ErrContextFull},
		"negative token": {[]int32{4, -1}, nil},
		"token too big":  {[]int32{4, 23}, nil},
	}
	for name, tc := range cases {
		_, feedErr := s.Feed(tc.tokens...)
		_, setErr := s.SetTokens(tc.tokens)
		for _, err := range []error{feedErr, setErr} {
			if err == nil || (tc.want != nil && !errors.Is(err, tc.want)) {
				t.Errorf("%s: got error %v, want %v", name, err, tc.want)
			}
		}
		if !slices.Equal(s.Tokens(), cached) {
			t.Fatalf("%s: a rejected call changed the cache to %v", name, s.Tokens())
		}
	}
}

// TestSessionTruncate checks the edge cases of Truncate.
func TestSessionTruncate(t *testing.T) {
	s := newTestSession(t)
	if _, err := s.Feed(1, 2, 3); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ n, want int }{{5, 3}, {2, 2}, {-1, 0}} {
		if s.Truncate(tc.n); s.Len() != tc.want {
			t.Errorf("Truncate(%d): Len() = %d, want %d", tc.n, s.Len(), tc.want)
		}
	}
}
