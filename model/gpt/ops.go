package gpt

import (
	"math"
	"notgpt/model/tensor"
)

// softmaxCrossEntropy turns each row of logits into probabilities and computes its
// cross-entropy loss against the target token:
//
//	probs = softmax(logits), loss = -log(probs[target])
//
// Shapes:
//   - logits, probs: (N, V), one row per token position over a vocabulary of V tokens
//   - losses: (N), one unreduced loss per row; averaging is left to the caller
//   - targets: (N), the correct token IDs; a negative target marks a row to ignore, and its
//     loss is set to 0. Pass nil to compute only the probabilities.
func softmaxCrossEntropy(probs, losses, logits []float32, targets []int32, N, V int) {
	tensor.For(N, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			l, p := logits[i*V:(i+1)*V], probs[i*V:(i+1)*V]
			// Subtracting the max logit keeps exp from overflowing.
			maxv := l[0]
			for _, v := range l {
				maxv = max(maxv, v)
			}
			// Sum in float64 to limit rounding error over a large vocabulary.
			var sum float64
			for j, v := range l {
				e := math.Exp(float64(v - maxv))
				p[j] = float32(e)
				sum += e
			}
			inv := float32(1 / sum)
			for j := range p {
				p[j] *= inv
			}

			// No target for this row, so it adds nothing to the loss.
			if targets == nil || targets[i] < 0 {
				losses[i] = 0
				continue
			}
			// The floor avoids log(0) when the target's probability underflows to zero.
			losses[i] = -float32(math.Log(math.Max(float64(p[targets[i]]), 1e-30)))
		}
	})
}
