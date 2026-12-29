package gpt

import (
	"notgpt/model/tensor"
)

// matmulForward applies a linear layer to each row of input:
//
//	output = input · weightᵀ + bias
//
// Shapes:
//   - input: (numRows, inChannels)
//   - weight: (outChannels, inChannels), one row per output channel, so both operands of each
//     dot product are contiguous
//   - bias: (outChannels), or nil for no bias
//   - output: (numRows, outChannels)
func matmulForward(output, input, weight, bias []float32, numRows, inChannels, outChannels int) {
	// Rows are processed four at a time so each weight row is loaded once per four dot
	// products, and output channels in tiles so those weight rows stay in cache.
	const tileSize = 64
	numRowGroups := (numRows + 3) / 4
	tensor.For(numRowGroups, 1, func(lo, hi int) {
		for o0 := 0; o0 < outChannels; o0 += tileSize {
			o1 := min(o0+tileSize, outChannels)
			for group := lo; group < hi; group++ {
				r := group * 4
				if r+4 <= numRows {
					in0 := input[r*inChannels : (r+1)*inChannels]
					in1 := input[(r+1)*inChannels : (r+2)*inChannels]
					in2 := input[(r+2)*inChannels : (r+3)*inChannels]
					in3 := input[(r+3)*inChannels : (r+4)*inChannels]
					for o := o0; o < o1; o++ {
						s0, s1, s2, s3 := tensor.Dot4(in0, in1, in2, in3, weight[o*inChannels:(o+1)*inChannels])
						if bias != nil {
							b := bias[o]
							s0, s1, s2, s3 = s0+b, s1+b, s2+b, s3+b
						}
						output[r*outChannels+o] = s0
						output[(r+1)*outChannels+o] = s1
						output[(r+2)*outChannels+o] = s2
						output[(r+3)*outChannels+o] = s3
					}
					continue
				}
				// The last group has fewer than four rows when numRows is not a multiple of 4.
				for ; r < numRows; r++ {
					in := input[r*inChannels : (r+1)*inChannels]
					for o := o0; o < o1; o++ {
						s := tensor.Dot(in, weight[o*inChannels:(o+1)*inChannels])
						if bias != nil {
							s += bias[o]
						}
						output[r*outChannels+o] = s
					}
				}
			}
		}
	})
}

// matmulBackward backpropagates through matmulForward. Gradients are added rather than
// overwritten:
//
//	dInput  += dOutput · weight
//	dWeight += dOutputᵀ · input
//	dBias   += column sums of dOutput (skipped when dBias is nil)
//
// Shapes match matmulForward, with each gradient shaped like its tensor.
func matmulBackward(dInput, dWeight, dBias, dOutput, input, weight []float32, numRows, inChannels, outChannels int) {
	// dInput: parallel over rows, so each goroutine writes its own rows.
	tensor.For(numRows, 4, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			dOut := dOutput[r*outChannels : (r+1)*outChannels]
			dIn := dInput[r*inChannels : (r+1)*inChannels]
			wRow := func(o int) []float32 { return weight[o*inChannels : (o+1)*inChannels] }
			o := 0
			for ; o+4 <= outChannels; o += 4 {
				tensor.Axpy4(dOut[o], dOut[o+1], dOut[o+2], dOut[o+3], wRow(o), wRow(o+1), wRow(o+2), wRow(o+3), dIn)
			}
			for ; o < outChannels; o++ {
				tensor.Axpy(dOut[o], wRow(o), dIn)
			}
		}
	})
	// dWeight and dBias: parallel over output channels, so each goroutine writes its own
	// weight rows and bias entries.
	tensor.For(outChannels, 4, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			dW := dWeight[o*inChannels : (o+1)*inChannels]
			inRow := func(r int) []float32 { return input[r*inChannels : (r+1)*inChannels] }
			var dBiasSum float32
			r := 0
			for ; r+4 <= numRows; r += 4 {
				d0, d1 := dOutput[r*outChannels+o], dOutput[(r+1)*outChannels+o]
				d2, d3 := dOutput[(r+2)*outChannels+o], dOutput[(r+3)*outChannels+o]
				dBiasSum += d0 + d1 + d2 + d3
				tensor.Axpy4(d0, d1, d2, d3, inRow(r), inRow(r+1), inRow(r+2), inRow(r+3), dW)
			}
			for ; r < numRows; r++ {
				d := dOutput[r*outChannels+o]
				dBiasSum += d
				tensor.Axpy(d, inRow(r), dW)
			}
			if dBias != nil {
				dBias[o] += dBiasSum
			}
		}
	})
}
