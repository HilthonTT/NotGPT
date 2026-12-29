package gpt

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"notgpt/model/tensor"
)

// Model is a GPT-2 style transformer. It owns the parameters and, once training starts, the
// gradients, optimizer state and activation buffers.
type Model struct {
	Config  Config
	Params  Params    // views into weights
	Grads   Params    // views into gradMem; nil slices until the first Backward
	Step    int       // optimizer steps taken
	weights []float32 // every parameter, in one slice
	gradMem []float32 // every gradient, laid out like weights

	// AdamW's running averages of the gradient and the squared gradient, laid out like weights.
	firstMoment, secondMoment []float32

	// State of the last Forward, which Backward reads.
	batchSize, seqLen int
	acts              *activations
	gradActs          *activations // allocated on the first Backward for this shape
	inputs, targets   []int32
	numTargets        int // targets that are not ignored; 0 when Forward had no targets
}

// New allocates a model with GPT-2 style random initialization. The same seed gives the same
// weights.
func New(c Config, seed uint64) (*Model, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	m := &Model{Config: c, weights: make([]float32, c.NumParams())}
	m.Params = viewParams(m.weights, c)
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	fillNormal := func(s []float32, std float64) {
		for i := range s {
			s[i] = float32(rng.NormFloat64() * std)
		}
	}
	// The projections that write into the residual stream get a smaller std, so the stream's
	// variance stays about the same however many layers add to it.
	residualStd := 0.02 / math.Sqrt(2*float64(c.NumLayers))
	p := &m.Params
	fillNormal(p.TokenEmb, 0.02)
	fillNormal(p.PosEmb, 0.01)
	fillNormal(p.QKVWeight, 0.02)
	fillNormal(p.AttnProjWeight, residualStd)
	fillNormal(p.FCWeight, 0.02)
	fillNormal(p.FCProjWeight, residualStd)
	// Layer norms start as the identity: gain 1 and bias 0. Biases stay 0.
	for _, gain := range [][]float32{p.LN1Gain, p.LN2Gain, p.LNFGain} {
		for i := range gain {
			gain[i] = 1
		}
	}
	return m, nil
}

// Weights exposes the flat parameter slice (for checkpoints).
func (m *Model) Weights() []float32 { return m.weights }

// checkBatch reports whether Forward can run on inputs and targets, without changing the
// model, so a rejected call leaves the previous pass intact.
func (m *Model) checkBatch(inputs, targets []int32, batchSize, seqLen int) error {
	c := m.Config
	switch {
	case batchSize <= 0 || seqLen <= 0:
		return fmt.Errorf("batch size (%d) and sequence length (%d) must be positive", batchSize, seqLen)
	case seqLen > c.MaxSeqLen:
		return fmt.Errorf("sequence length %d exceeds max_seq_len %d", seqLen, c.MaxSeqLen)
	case len(inputs) != batchSize*seqLen:
		return fmt.Errorf("got %d inputs, want batch size * sequence length = %d", len(inputs), batchSize*seqLen)
	case targets != nil && len(targets) != len(inputs):
		return errors.New("targets must have the same length as inputs")
	}
	for _, tok := range inputs {
		if tok < 0 || int(tok) >= c.VocabSize {
			return fmt.Errorf("token id %d out of range", tok)
		}
	}
	for _, tok := range targets {
		if int(tok) >= c.VocabSize {
			return fmt.Errorf("target id %d out of range", tok)
		}
	}
	return nil
}

// ensureBuffers allocates the activation buffers for a (batchSize, seqLen) batch, reusing
// them when the shape has not changed.
func (m *Model) ensureBuffers(batchSize, seqLen int) {
	if m.acts != nil && m.batchSize == batchSize && m.seqLen == seqLen {
		return
	}
	m.batchSize, m.seqLen = batchSize, seqLen
	m.acts = newActivations(m.Config, batchSize, seqLen, false)
	m.gradActs = nil
	m.inputs = make([]int32, batchSize*seqLen)
	m.targets = make([]int32, batchSize*seqLen)
}

// ensureGrads allocates the gradients and gradient activations on first use.
func (m *Model) ensureGrads() {
	if m.gradMem == nil {
		m.gradMem = make([]float32, len(m.weights))
		m.Grads = viewParams(m.gradMem, m.Config)
	}
	if m.gradActs == nil {
		m.gradActs = newActivations(m.Config, m.batchSize, m.seqLen, true)
	}
}

// Probs returns the next-token distribution at batch entry b, position t of the last Forward.
// The slice is overwritten by the next Forward.
func (m *Model) Probs(b, t int) []float32 {
	V := m.Config.VocabSize
	row := b*m.seqLen + t
	return m.acts.probs[row*V : (row+1)*V]
}

// ZeroGrad clears the parameter gradients. Call it once per optimizer step; Backward accumulates.
func (m *Model) ZeroGrad() {
	if m.gradMem != nil {
		tensor.Zero(m.gradMem)
	}
}
