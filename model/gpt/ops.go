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
//   - logits, probs: (numRows, vocabSize), one row per token position
//   - losses: (numRows), one unreduced loss per row; averaging is left to the caller
//   - targets: (numRows), the correct token IDs; a negative target marks a row to ignore, and
//     its loss is set to 0. Pass nil to compute only the probabilities.
func softmaxCrossEntropy(probs, losses, logits []float32, targets []int32, numRows, vocabSize int) {
	tensor.For(numRows, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			rowLogits := logits[i*vocabSize : (i+1)*vocabSize]
			rowProbs := probs[i*vocabSize : (i+1)*vocabSize]
			// Subtracting the max logit keeps exp from overflowing.
			maxLogit := rowLogits[0]
			for _, logit := range rowLogits {
				maxLogit = max(maxLogit, logit)
			}
			// Sum in float64 to limit rounding error over a large vocabulary.
			var sumExp float64
			for j, logit := range rowLogits {
				e := math.Exp(float64(logit - maxLogit))
				rowProbs[j] = float32(e)
				sumExp += e
			}
			invSum := float32(1 / sumExp)
			for j := range rowProbs {
				rowProbs[j] *= invSum
			}

			// No target for this row, so it adds nothing to the loss.
			if targets == nil || targets[i] < 0 {
				losses[i] = 0
				continue
			}
			// -log(softmax) = log(sumExp) - (logit - maxLogit). Working from the logits rather
			// than the float32 probability keeps the loss exact when that probability
			// underflows to zero.
			target := targets[i]
			losses[i] = float32(math.Log(sumExp) - float64(rowLogits[target]-maxLogit))
		}
	})
}
