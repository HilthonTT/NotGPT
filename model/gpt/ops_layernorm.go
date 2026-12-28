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
