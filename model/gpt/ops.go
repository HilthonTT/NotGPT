package gpt

import (
	"math"
	"slices"

	"notgpt/model/tensor"
)

// softmaxInPlace replaces scores, which must not be empty, with their softmax.
func softmaxInPlace(scores []float32) {
	// Subtracting the max score keeps exp from overflowing.
	maxScore := slices.Max(scores)
	var sum float32
	for i, score := range scores {
		e := float32(math.Exp(float64(score - maxScore)))
		scores[i] = e
		sum += e
	}
	invSum := 1 / sum
	for i := range scores {
		scores[i] *= invSum
	}
}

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
			logSumExp := softmaxRow(probs[i*vocabSize:(i+1)*vocabSize], rowLogits)
			// No target for this row, so it adds nothing to the loss.
			if targets == nil || targets[i] < 0 {
				losses[i] = 0
				continue
			}
			// -log(softmax) = logSumExp - logit. Working from the logits rather than the float32
			// probability keeps the loss exact when that probability underflows to zero.
			losses[i] = float32(logSumExp - float64(rowLogits[targets[i]]))
		}
	})
}

// softmaxRow writes softmax(logits) to probs and returns log(Σ exp(logit)), from which
// softmaxCrossEntropy gets the loss. It is softmaxInPlace with a float64 sum, since a row of
// logits spans the whole vocabulary.
func softmaxRow(probs, logits []float32) (logSumExp float64) {
	// Subtracting the max logit keeps exp from overflowing.
	maxLogit := slices.Max(logits)
	// Sum in float64 to limit rounding error over a large vocabulary.
	var sumExp float64
	for j, logit := range logits {
		e := math.Exp(float64(logit - maxLogit))
		probs[j] = float32(e)
		sumExp += e
	}
	invSum := float32(1 / sumExp)
	for j := range probs {
		probs[j] *= invSum
	}
	return float64(maxLogit) + math.Log(sumExp)
}

// softmaxCrossEntropyBackward adds the gradient of dLoss · Σ losses with respect to the logits
// to dLogits. probs must come from softmaxCrossEntropy; rows with a negative target are skipped.
// For softmax followed by cross-entropy the gradient is simply probs - onehot(target).
func softmaxCrossEntropyBackward(dLogits, probs []float32, targets []int32, dLoss float32, numRows, vocabSize int) {
	tensor.For(numRows, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			target := targets[i]
			if target < 0 {
				continue
			}
			dRow := dLogits[i*vocabSize : (i+1)*vocabSize]
			tensor.Axpy(dLoss, probs[i*vocabSize:(i+1)*vocabSize], dRow)
			dRow[target] -= dLoss
		}
	})
}

// embeddingForward turns token IDs into vectors: each position's output is the embedding of
// its token plus the embedding of its position in the sequence.
//
// Shapes:
//   - tokens: (batchSize, seqLen)
//   - tokenEmb: (vocabSize, channels); posEmb: (maxSeqLen, channels)
//   - output: (batchSize, seqLen, channels)
func embeddingForward(output []float32, tokens []int32, tokenEmb, posEmb []float32, batchSize, seqLen, channels int) {
	tensor.For(batchSize*seqLen, 64, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			pos := i % seqLen
			out := output[i*channels : (i+1)*channels]
			tok := tokenEmb[int(tokens[i])*channels:][:channels]
			posVec := posEmb[pos*channels:][:channels]
			for c := range out {
				out[c] = tok[c] + posVec[c]
			}
		}
	})
}

// embeddingBackward adds each position's output gradient to the rows of dTokenEmb and dPosEmb
// that embeddingForward read.
func embeddingBackward(dTokenEmb, dPosEmb, dOutput []float32, tokens []int32, batchSize, seqLen, channels int) {
	// Several positions can hold the same token and so write the same row of dTokenEmb.
	// Splitting the work by channel ranges instead of positions keeps goroutines apart.
	tensor.For(channels, 16, func(lo, hi int) {
		for i := range batchSize * seqLen {
			pos := i % seqLen
			dOut := dOutput[i*channels+lo : i*channels+hi]
			tensor.Axpy(1, dOut, dTokenEmb[int(tokens[i])*channels+lo:])
			tensor.Axpy(1, dOut, dPosEmb[pos*channels+lo:])
		}
	})
}

// The GELU activation, in the tanh approximation GPT-2 uses:
//
//	gelu(x) = 0.5·x·(1 + tanh(sqrt(2/π)·(x + 0.044715·x³)))
const geluCubic = 0.044715

var geluScale = math.Sqrt(2 / math.Pi)

// geluForward applies GELU element by element.
func geluForward(output, input []float32) {
	tensor.For(len(input), 4096, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(input[i])
			output[i] = float32(0.5 * x * (1 + math.Tanh(geluScale*(x+geluCubic*x*x*x))))
		}
	})
}

// geluBackward adds dOutput · gelu'(input) to dInput.
func geluBackward(dInput, dOutput, input []float32) {
	tensor.For(len(input), 4096, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(input[i])
			th := math.Tanh(geluScale * (x + geluCubic*x*x*x))
			sech2 := 1 - th*th // the derivative of tanh
			grad := 0.5*(1+th) + 0.5*x*sech2*geluScale*(1+3*geluCubic*x*x)
			dInput[i] += float32(grad) * dOutput[i]
		}
	})
}

// residualForward computes output = a + b, the skip connection around each sublayer.
func residualForward(output, a, b []float32) {
	tensor.For(len(output), 1<<14, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			output[i] = a[i] + b[i]
		}
	})
}

// residualBackward passes dOutput through to both inputs of the addition.
func residualBackward(dA, dB, dOutput []float32) {
	tensor.For(len(dOutput), 1<<14, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dA[i] += dOutput[i]
			dB[i] += dOutput[i]
		}
	})
}
