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

// layerNormBackward backpropagates through layerNormForward. Gradients are added to dInput,
// dGain and dBias rather than overwriting them, so the caller must zero them between steps.
//
// Shapes:
//   - dOutput, dInput: (numRows, channels), the loss gradients with respect to the output and
//     input
//   - dGain, dBias: (channels), the gradients of the gain and bias
//   - input, gain: the input and gain that were passed to the forward pass
//   - mean, invStd: (numRows), the per-row statistics saved by the forward pass (required here)
func layerNormBackward(dInput, dGain, dBias, dOutput, input, gain, mean, invStd []float32, numRows, channels int) {
	tensor.For(numRows, 32, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := input[i*channels : (i+1)*channels]
			dy := dOutput[i*channels : (i+1)*channels]
			dx := dInput[i*channels : (i+1)*channels]
			m, s := mean[i], invStd[i]
			// The mean and standard deviation depend on every element of the row, so each input's
			// gradient needs two row-wide averages: mean(dNorm) and mean(dNorm * norm), where
			// norm is the normalized input and dNorm its gradient.
			var dNormMean, dNormNormMean float32
			for j, xj := range x {
				norm := (xj - m) * s
				dNorm := gain[j] * dy[j]
				dNormMean += dNorm
				dNormNormMean += dNorm * norm
			}
			dNormMean /= float32(channels)
			dNormNormMean /= float32(channels)
			for j, xj := range x {
				norm := (xj - m) * s
				dNorm := gain[j] * dy[j]
				// dNormMean is the contribution through the mean, norm*dNormNormMean the one
				// through the standard deviation.
				dx[j] += (dNorm - dNormMean - norm*dNormNormMean) * s
			}
		}
	})
	// Parameter gradients sum over every row. Splitting the work by channel blocks instead of
	// rows means no two goroutines write the same element.
	const blockSize = 32
	numBlocks := (channels + blockSize - 1) / blockSize
	tensor.For(numBlocks, 1, func(lo, hi int) {
		for blk := lo; blk < hi; blk++ {
			c0, c1 := blk*blockSize, min((blk+1)*blockSize, channels)
			for i := range numRows {
				m, s := mean[i], invStd[i]
				x, dy := input[i*channels:], dOutput[i*channels:]
				for j := c0; j < c1; j++ {
					dBias[j] += dy[j]
					dGain[j] += (x[j] - m) * s * dy[j]
				}
			}
		}
	})
}
