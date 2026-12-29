package gpt

import (
	"math"
	"testing"
)

// TestCrossEntropyExtremeLogits checks that the loss stays exact when the target's probability
// is too small for a float32.
func TestCrossEntropyExtremeLogits(t *testing.T) {
	probs, losses := make([]float32, 2), make([]float32, 1)
	softmaxCrossEntropy(probs, losses, []float32{200, 0}, []int32{1}, 1, 2)
	if math.Abs(float64(losses[0])-200) > 1e-3 {
		t.Errorf("loss = %v, want 200", losses[0])
	}
}
