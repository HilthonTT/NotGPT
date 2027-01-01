package gpt

import (
	"math"

	"notgpt/model/tensor"
)

// ClipGradNorm scales the gradients down so that their global L2 norm, taken over all
// parameters together, is at most maxNorm. It returns the norm from before clipping. A maxNorm
// of 0 or less only measures. Call it between Backward and AdamW.
func (m *Model) ClipGradNorm(maxNorm float32) float32 {
	// No Backward has run yet, so there are no gradients.
	if m.gradMem == nil {
		return 0
	}

	// The norm stays in float64 until the end: finite float32 gradients can have a norm too
	// large for a float32, and dividing by that infinite norm would zero every gradient.
	norm := math.Sqrt(tensor.SumSquares(m.gradMem))
	if maxNorm > 0 && norm > float64(maxNorm) {
		// The small constant keeps rounding from leaving the norm just above maxNorm.
		tensor.Scale(m.gradMem, float32(float64(maxNorm)/(norm+1e-6)))
	}
	return float32(norm)
}

// AdamWConfig holds the optimizer hyperparameters.
type AdamWConfig struct {
	LR           float32 // learning rate
	Beta1, Beta2 float32 // decay rates of the first and second moment averages
	Eps          float32 // keeps the update finite when the second moment is near 0
	WeightDecay  float32 // applied only to the tensors marked in weightDecayed
}

// DefaultAdamW returns the usual GPT training settings.
func DefaultAdamW(lr float32) AdamWConfig {
	return AdamWConfig{LR: lr, Beta1: 0.9, Beta2: 0.95, Eps: 1e-8, WeightDecay: 0.1}
}

// AdamW applies one optimizer step using the accumulated gradients. It does nothing before the
// first Backward, and it leaves the gradients in place; clear them with ZeroGrad. For each
// weight w with gradient g:
//
//	m = beta1·m + (1-beta1)·g
//	v = beta2·v + (1-beta2)·g²
//	w -= lr·(mHat/(sqrt(vHat)+eps) + weightDecay·w)
//
// where mHat = m/(1-beta1^step) and vHat = v/(1-beta2^step).
func (m *Model) AdamW(cfg AdamWConfig) {
	if m.gradMem == nil {
		return
	}

	// The moments are only needed for training, so they are allocated on the first step.
	if m.firstMoment == nil {
		m.firstMoment = make([]float32, len(m.weights))
		m.secondMoment = make([]float32, len(m.weights))
	}

	m.Step++
	// The moments start at 0, which biases early averages towards 0. Dividing by these
	// corrections undoes that.
	biasCorrection1 := float32(1 - math.Pow(float64(cfg.Beta1), float64(m.Step)))
	biasCorrection2 := float32(1 - math.Pow(float64(cfg.Beta2), float64(m.Step)))

	// Go tensor by tensor, because weight decay applies to only some of them.
	offset := 0 // where the current tensor starts in the flat slices
	for tensorIdx, size := range m.Config.paramSizes() {
		var weightDecay float32
		if weightDecayed[tensorIdx] {
			weightDecay = cfg.WeightDecay
		}
		weights := m.weights[offset:][:size]
		grads := m.gradMem[offset:][:size]
		firstMoment := m.firstMoment[offset:][:size]
		secondMoment := m.secondMoment[offset:][:size]

		tensor.For(size, 1<<14, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				grad := grads[i]
				firstMoment[i] = cfg.Beta1*firstMoment[i] + (1-cfg.Beta1)*grad
				secondMoment[i] = cfg.Beta2*secondMoment[i] + (1-cfg.Beta2)*grad*grad

				firstUnbiased := firstMoment[i] / biasCorrection1
				secondUnbiased := secondMoment[i] / biasCorrection2
				adamUpdate := firstUnbiased / (float32(math.Sqrt(float64(secondUnbiased))) + cfg.Eps)
				// Decay is decoupled (the W in AdamW): it shrinks the weight directly rather
				// than going through the gradient and its moments.
				weights[i] -= cfg.LR * (adamUpdate + weightDecay*weights[i])
			}
		})
		offset += size
	}
}
