package gpt

import (
	"math"
	"notgpt/model/tensor"
)

// attentionForward runs causal multi-head self-attention: each position t takes a
// weighted average of the values at positions 0..t. For each head:
//
//	output = softmax(q·kᵀ / sqrt(hs)) · v, where hs = channels/numHeads
//
// Shapes:
//   - qkv: (batchSize, seqLen, 3*channels), holding q, k, v side by side for each position
//   - attnWeights: (batchSize, numHeads, seqLen, seqLen), the softmax weights, kept for
//     the backward pass
//   - output: (batchSize, seqLen, channels), with the heads concatenated along channels;
//     the output projection is left to the caller
//
// channels must be divisible by numHeads.
func attentionForward(output, attnWeights, qkv []float32, batchSize, seqLen, channels, numHeads int) {
	// Scaling by 1/sqrt(hs) keeps the scores from growing with head size and
	// saturating the softmax.
	hs := channels / numHeads
	scale := float32(1 / math.Sqrt(float64(hs)))
	C3 := 3 * channels
	// Each (batch, head) pair writes to its own parts of attnWeights and output, so they can run
	// in parallel.
	tensor.For(batchSize*numHeads, 1, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			b, h := bh/numHeads, bh%numHeads
			for t := range seqLen {
				q := qkv[(b*seqLen+t)*C3+h*hs:][:hs]
				row := attnWeights[(bh*seqLen+t)*seqLen:][:seqLen]
				// Score the query against the keys up to t. Later positions are skipped, which
				// is what makes the attention causal.
				maxv := float32(math.Inf(-1))
				for t2 := 0; t2 <= t; t2++ {
					k := qkv[(b*seqLen+t2)*C3+channels+h*hs:][:hs]
					v := tensor.Dot(q, k) * scale
					row[t2] = v
					if v > maxv {
						maxv = v
					}
				}
				// Softmax. Subtracting the max score keeps exp from overflowing.
				var sum float32
				for t2 := 0; t2 <= t; t2++ {
					e := float32(math.Exp(float64(row[t2] - maxv)))
					row[t2] = e
					sum += e
				}
				inv := 1 / sum
				for t2 := 0; t2 <= t; t2++ {
					row[t2] *= inv
				}
				// Future positions get zero weight.
				clear(row[t+1:])
				// Sum the values, weighted by attention, into this head's slice of output.
				o := output[(b*seqLen+t)*channels+h*hs:][:hs]
				clear(o)
				for t2 := 0; t2 <= t; t2++ {
					tensor.Axpy(row[t2], qkv[(b*seqLen+t2)*C3+2*channels+h*hs:][:hs], o)
				}
			}
		}
	})
}
