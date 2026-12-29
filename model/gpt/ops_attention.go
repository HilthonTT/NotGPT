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
	// Each (batch, head) pair writes to its own parts of attnWeights and output, so they can run
	// in parallel.
	tensor.For(batchSize*numHeads, 1, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			b, h := bh/numHeads, bh%numHeads
			lay := qkvLayout{qkv, b, h, seqLen, channels, hs}
			for t := range seqLen {
				q := lay.query(t)
				row := attnWeights[(bh*seqLen+t)*seqLen:][:seqLen]
				// Score the query against the keys up to t. Later positions are skipped, which
				// is what makes the attention causal.
				maxScore := float32(math.Inf(-1))
				for t2 := 0; t2 <= t; t2++ {
					score := tensor.Dot(q, lay.key(t2)) * scale
					row[t2] = score
					maxScore = max(maxScore, score)
				}
				// Softmax. Subtracting the max score keeps exp from overflowing.
				var sum float32
				for t2 := 0; t2 <= t; t2++ {
					e := float32(math.Exp(float64(row[t2] - maxScore)))
					row[t2] = e
					sum += e
				}
				invSum := 1 / sum
				for t2 := 0; t2 <= t; t2++ {
					row[t2] *= invSum
				}
				// Future positions get zero weight.
				clear(row[t+1:])
				// Sum the values, weighted by attention, into this head's slice of output.
				out := output[(b*seqLen+t)*channels+h*hs:][:hs]
				clear(out)
				for t2 := 0; t2 <= t; t2++ {
					tensor.Axpy(row[t2], lay.value(t2), out)
				}
			}
		}
	})
}

// attentionBackward backpropagates through attentionForward, adding the gradients of q, k and v
// to dQKV. dOutput is shaped like output, and qkv and attnWeights must be the forward pass's.
func attentionBackward(dQKV, dOutput, qkv, attnWeights []float32, batchSize, seqLen, channels, numHeads int) {
	hs := channels / numHeads
	scale := float32(1 / math.Sqrt(float64(hs)))
	// As in the forward pass, each (batch, head) pair only touches its own slices, here of dQKV.
	tensor.For(batchSize*numHeads, 1, func(lo, hi int) {
		dWeights := make([]float32, seqLen) // the gradient of one row of attnWeights
		for bh := lo; bh < hi; bh++ {
			b, h := bh/numHeads, bh%numHeads
			lay := qkvLayout{qkv, b, h, seqLen, channels, hs}
			dLay := qkvLayout{dQKV, b, h, seqLen, channels, hs}
			for t := range seqLen {
				row := attnWeights[(bh*seqLen+t)*seqLen:][:seqLen]
				dOut := dOutput[(b*seqLen+t)*channels+h*hs:][:hs]
				// Through output = Σ weight[t2] · v[t2]: each weight's gradient is dOut·v[t2], and
				// each value gets weight[t2] · dOut.
				var weightedSum float32 // Σ weight[t2] · dWeights[t2], needed by the softmax
				for t2 := 0; t2 <= t; t2++ {
					dWeights[t2] = tensor.Dot(dOut, lay.value(t2))
					tensor.Axpy(row[t2], dOut, dLay.value(t2))
					weightedSum += row[t2] * dWeights[t2]
				}
				// Through the softmax, whose Jacobian gives dScore = weight · (dWeight - weightedSum),
				// then through score = q·k · scale.
				q, dq := lay.query(t), dLay.query(t)
				for t2 := 0; t2 <= t; t2++ {
					dScore := row[t2] * (dWeights[t2] - weightedSum) * scale
					tensor.Axpy(dScore, lay.key(t2), dq)
					tensor.Axpy(dScore, q, dLay.key(t2))
				}
			}
		}
	})
}

// qkvLayout locates one head's q, k and v vectors in a (batchSize, seqLen, 3*channels) tensor
// for a fixed batch entry b and head h.
type qkvLayout struct {
	data                       []float32
	b, h, seqLen, channels, hs int
}

func (l qkvLayout) vec(t, part int) []float32 {
	off := (l.b*l.seqLen+t)*3*l.channels + part*l.channels + l.h*l.hs
	return l.data[off : off+l.hs]
}

func (l qkvLayout) query(t int) []float32 { return l.vec(t, 0) }
func (l qkvLayout) key(t int) []float32   { return l.vec(t, 1) }
func (l qkvLayout) value(t int) []float32 { return l.vec(t, 2) }
