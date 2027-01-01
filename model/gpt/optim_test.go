package gpt

import (
	"math"
	"testing"

	"notgpt/model/tensor"
)

// TestClipGradNorm checks that clipping leaves the gradients with a norm of maxNorm, including
// when the norm before clipping is too large for a float32.
func TestClipGradNorm(t *testing.T) {
	m, err := New(tinyCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward([]int32{1, 2}, []int32{2, 3}, 1, 2); err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(1); err != nil {
		t.Fatal(err)
	}
	for _, grad := range []float32{1e-3, 1, 3e38} {
		for i := range m.gradMem {
			m.gradMem[i] = grad
		}
		const maxNorm = 1
		before := math.Sqrt(float64(len(m.gradMem))) * float64(grad)
		// The returned norm is a float32, so for the largest gradients it is +Inf.
		if got, want := m.ClipGradNorm(maxNorm), float32(before); got != want && math.Abs(float64(got-want)) > 1e-5*float64(want) {
			t.Errorf("gradients of %g: ClipGradNorm returned %g, want %g", grad, got, want)
		}
		after := math.Sqrt(tensor.SumSquares(m.gradMem))
		if want := min(before, maxNorm); math.Abs(after-want) > 1e-5*want {
			t.Errorf("gradients of %g: norm after clipping is %g, want %g", grad, after, want)
		}
	}
}
