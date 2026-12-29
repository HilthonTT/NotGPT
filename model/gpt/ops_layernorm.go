package gpt

import (
	"math"
	"notgpt/model/tensor"
)

// layerNormForward applies layer normalization to each row of input:
//
//	output = (x - mean(x)) / sqrt(var(x) + eps) * gain + bias
//
// Shapes:
//   - input, output: (numRows, channels), one row per token position
//   - gain, bias: (channels), learned and shared by all rows
//   - mean, invStd: (numRows), each row's mean and reciprocal standard deviation, saved
//     for the backward pass; pass nil for both when they are not needed
func layerNormForward(output, mean, invStd, input, gain, bias []float32, numRows, channels int) {
	tensor.For(numRows, 32, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := input[i*channels : (i+1)*channels]
			var m float32
			for _, v := range x {
				m += v
			}
			m /= float32(channels)
			// Biased variance (divide by channels, not channels-1), matching PyTorch's LayerNorm.
			var v float32
			for _, xi := range x {
				d := xi - m
				v += d * d
			}
			v /= float32(channels)
			// The epsilon avoids dividing by zero when the row is constant.
			s := float32(1 / math.Sqrt(float64(v)+1e-5))
			o := output[i*channels : (i+1)*channels]
			for j, xi := range x {
				o[j] = (xi-m)*s*gain[j] + bias[j]
			}
			if mean != nil {
				mean[i], invStd[i] = m, s
			}
		}
	})
}

// layerNormBackward backpropagates through layerNormForward. Gradients are added to dinp, dw
// and db rather than overwriting them, so the caller must zero them between steps.
//
// Shapes:
//   - dout, dinp: (N, C), the loss gradients with respect to the output and input
//   - dw, db: (C), the gradients of the gain and bias
//   - inp, w: the input and gain that were passed to the forward pass
//   - mean, rstd: (N), the per-row statistics saved by the forward pass (required here)
func layerNormBackward(dinp, dw, db, dout, inp, w, mean, rstd []float32, N, C int) {
	tensor.For(N, 32, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x, d, di := inp[i*C:(i+1)*C], dout[i*C:(i+1)*C], dinp[i*C:(i+1)*C]
			m, s := mean[i], rstd[i]
			// The mean and standard deviation depend on every element of the row, so each input's
			// gradient needs two row-wide averages: mean(dnorm) and mean(dnorm * norm).
			var dnormMean, dnormNormMean float32
			for j := range x {
				norm := (x[j] - m) * s
				dnorm := w[j] * d[j]
				dnormMean += dnorm
				dnormNormMean += dnorm * norm
			}
			dnormMean /= float32(C)
			dnormNormMean /= float32(C)
			for j := range x {
				norm := (x[j] - m) * s
				dnorm := w[j] * d[j]
				// dnormMean is the contribution through the mean, norm*dnormNormMean the one
				// through the standard deviation.
				di[j] += (dnorm - dnormMean - norm*dnormNormMean) * s
			}
		}
	})
	// Parameter gradients: split by channel blocks so no two goroutines write the same element.
	const blk = 32
	tensor.For((C+blk-1)/blk, 1, func(lo, hi int) {
		for cb := lo; cb < hi; cb++ {
			c0, c1 := cb*blk, min(cb*blk+blk, C)
			for i := range N {
				m, s := mean[i], rstd[i]
				x, d := inp[i*C:], dout[i*C:]
				for j := c0; j < c1; j++ {
					db[j] += d[j]
					dw[j] += (x[j] - m) * s * d[j]
				}
			}
		}
	})
}
