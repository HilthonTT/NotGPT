package gpt

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// tinyCfg is small enough for finite differences over many parameters to run quickly.
var tinyCfg = Config{VocabSize: 23, MaxSeqLen: 8, NumLayers: 2, NumHeads: 2, Channels: 8}

// randomBatch returns random inputs and targets for batchSize sequences of seqLen tokens, with
// one ignored target.
func randomBatch(rng *rand.Rand, batchSize, seqLen, vocabSize int) (inputs, targets []int32) {
	inputs, targets = make([]int32, batchSize*seqLen), make([]int32, batchSize*seqLen)
	for i := range inputs {
		inputs[i] = int32(rng.IntN(vocabSize))
		targets[i] = int32(rng.IntN(vocabSize))
	}
	targets[1] = -1
	return inputs, targets
}

// TestGradientCheck compares the analytic gradients with central finite differences on a tiny
// model. This is what makes the hand-written backward pass trustworthy.
func TestGradientCheck(t *testing.T) {
	m, err := New(tinyCfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	// Non-trivial biases and norms so every gradient path carries signal.
	rng := rand.New(rand.NewPCG(3, 4))
	p := &m.Params
	for _, s := range [][]float32{p.QKVBias, p.FCBias, p.LN1Gain, p.LN2Bias, p.LNFGain, p.AttnProjBias} {
		for i := range s {
			s[i] += float32(rng.NormFloat64() * 0.1)
		}
	}
	for i := range m.weights {
		m.weights[i] *= 3 // larger weights => larger, better conditioned gradients
	}
	const batchSize, seqLen = 2, 5
	inputs, targets := randomBatch(rng, batchSize, seqLen, tinyCfg.VocabSize)
	if _, err := m.Forward(inputs, targets, batchSize, seqLen); err != nil {
		t.Fatal(err)
	}
	m.ZeroGrad()
	if err := m.Backward(1); err != nil {
		t.Fatal(err)
	}
	analytic := slices.Clone(m.gradMem)

	lossAt := func() float64 {
		loss, err := m.Forward(inputs, targets, batchSize, seqLen)
		if err != nil {
			t.Fatal(err)
		}
		return float64(loss)
	}
	const eps = 2e-3
	checked, bad := 0, 0
	// Check a random sample of about one parameter in four.
	for i := 0; i < len(m.weights); i += 1 + rng.IntN(7) {
		orig := m.weights[i]
		m.weights[i] = orig + eps
		lossPlus := lossAt()
		m.weights[i] = orig - eps
		lossMinus := lossAt()
		m.weights[i] = orig
		numeric := (lossPlus - lossMinus) / (2 * eps)
		got := float64(analytic[i])
		// Fail only when both the absolute and the relative error are large: float32 rounding
		// makes tiny gradients noisy.
		if diff := math.Abs(numeric - got); diff > 2e-3 && diff/math.Max(math.Abs(numeric)+math.Abs(got), 1e-8) > 5e-2 {
			bad++
			if bad < 10 {
				t.Errorf("param %d: analytic %.6f numeric %.6f", i, got, numeric)
			}
		}
		checked++
	}
	t.Logf("checked %d params, %d mismatches", checked, bad)
}
