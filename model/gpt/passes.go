package gpt

import (
	"errors"
)

// Forward runs the model on inputs, batchSize sequences of seqLen token IDs each, laid out
// back to back. With targets (same shape, the next token at each position, -1 to ignore a
// position) it returns the mean cross-entropy loss over the positions that are not ignored.
// Without targets it returns 0 and only the probabilities are valid.
//
// Each layer is pre-norm: x = x + attention(layerNorm(x)), then x = x + mlp(layerNorm(x)).
func (m *Model) Forward(inputs, targets []int32, batchSize, seqLen int) (float32, error) {
	if err := m.checkBatch(inputs, targets, batchSize, seqLen); err != nil {
		return 0, err
	}
	m.ensureBuffers(batchSize, seqLen)
	m.recordBatch(inputs, targets)

	c := m.Config
	V, C := c.VocabSize, c.Channels
	N := batchSize * seqLen // rows: one per token position
	p, a := &m.Params, m.acts

	embeddingForward(a.embedded, m.inputs, p.TokenEmb, p.PosEmb, batchSize, seqLen, C)
	for l := range c.NumLayers {
		m.layerForward(p.layer(l, c.NumLayers), a.layer(l))
	}
	finalOut := a.layer(c.NumLayers - 1).output
	layerNormForward(a.lnf, a.lnfMean, a.lnfInvStd, finalOut, p.LNFGain, p.LNFBias, N, C)
	// The output projection reuses the token embeddings (tied weights), with no bias.
	matmulForward(a.logits, a.lnf, p.TokenEmb, nil, N, C, V)

	var lossTargets []int32
	if targets != nil {
		lossTargets = m.targets
	}
	softmaxCrossEntropy(a.probs, a.losses, a.logits, lossTargets, N, V)
	return m.meanLoss(), nil
}

// recordBatch copies the inputs and targets for Backward, which needs them after the caller
// may have reused its slices, and counts the targets that are not ignored.
func (m *Model) recordBatch(inputs, targets []int32) {
	copy(m.inputs, inputs)
	m.numTargets = 0
	if targets != nil {
		copy(m.targets, targets)
		for _, tok := range targets {
			if tok >= 0 {
				m.numTargets++
			}
		}
	}
}

// layerForward runs one transformer layer of the current batch, from x.input to x.output.
func (m *Model) layerForward(w layerParams, x layerActivations) {
	C, NH := m.Config.Channels, m.Config.NumHeads
	N := m.batchSize * m.seqLen
	// Attention block.
	layerNormForward(x.ln1, x.ln1Mean, x.ln1InvStd, x.input, w.ln1Gain, w.ln1Bias, N, C)
	matmulForward(x.qkv, x.ln1, w.qkvWeight, w.qkvBias, N, C, 3*C)
	attentionForward(x.attnOut, x.attnWeights, x.qkv, m.batchSize, m.seqLen, C, NH)
	matmulForward(x.attnProj, x.attnOut, w.attnProjWeight, w.attnProjBias, N, C, C)
	residualForward(x.attnResidual, x.input, x.attnProj)
	// MLP block.
	layerNormForward(x.ln2, x.ln2Mean, x.ln2InvStd, x.attnResidual, w.ln2Gain, w.ln2Bias, N, C)
	matmulForward(x.fc, x.ln2, w.fcWeight, w.fcBias, N, C, 4*C)
	geluForward(x.fcGelu, x.fc)
	matmulForward(x.fcProj, x.fcGelu, w.fcProjWeight, w.fcProjBias, N, 4*C, C)
	residualForward(x.output, x.attnResidual, x.fcProj)
}

// meanLoss averages the last Forward's losses over the positions that have a target, or
// returns 0 when there are none.
func (m *Model) meanLoss() float32 {
	if m.numTargets == 0 {
		return 0
	}
	// Ignored positions have a loss of 0, so summing all of them is safe.
	var sum float64
	for _, loss := range m.acts.losses {
		sum += float64(loss)
	}
	return float32(sum / float64(m.numTargets))
}

// Backward adds the gradients of lossScale * (mean loss of the last Forward) to Grads. The
// last Forward must have had targets. Gradients accumulate across calls until ZeroGrad.
func (m *Model) Backward(lossScale float32) error {
	if m.acts == nil || m.numTargets == 0 {
		return errors.New("backward needs a forward pass with targets first")
	}
	m.ensureGrads()
	c := m.Config
	V, C := c.VocabSize, c.Channels
	N := m.batchSize * m.seqLen
	p, g, a, da := &m.Params, &m.Grads, m.acts, m.gradActs
	// The activation gradients are rebuilt from scratch on every pass.
	da.zero()

	// Run Forward's steps in reverse. Each backward op adds into its input gradients, which is
	// how the residual connections sum the gradients of their two branches.
	dLoss := lossScale / float32(m.numTargets) // the gradient of each row's loss
	softmaxCrossEntropyBackward(da.logits, a.probs, m.targets, dLoss, N, V)
	matmulBackward(da.lnf, g.TokenEmb, nil, da.logits, a.lnf, p.TokenEmb, N, C, V)
	lastLayer := c.NumLayers - 1
	layerNormBackward(da.layer(lastLayer).output, g.LNFGain, g.LNFBias, da.lnf, a.layer(lastLayer).output, p.LNFGain, a.lnfMean, a.lnfInvStd, N, C)

	for l := lastLayer; l >= 0; l-- {
		m.layerBackward(p.layer(l, c.NumLayers), g.layer(l, c.NumLayers), a.layer(l), da.layer(l))
	}
	embeddingBackward(g.TokenEmb, g.PosEmb, da.embedded, m.inputs, m.batchSize, m.seqLen, C)
	return nil
}

// layerBackward backpropagates through layerForward: from the gradient of the layer's output,
// dx.output, it adds the gradients of the layer's weights to dw and of its input to dx.input.
// w and x are the weights and activations the forward pass used.
func (m *Model) layerBackward(w, dw layerParams, x, dx layerActivations) {
	C, NH := m.Config.Channels, m.Config.NumHeads
	N := m.batchSize * m.seqLen
	// MLP block.
	residualBackward(dx.attnResidual, dx.fcProj, dx.output)
	matmulBackward(dx.fcGelu, dw.fcProjWeight, dw.fcProjBias, dx.fcProj, x.fcGelu, w.fcProjWeight, N, 4*C, C)
	geluBackward(dx.fc, dx.fcGelu, x.fc)
	matmulBackward(dx.ln2, dw.fcWeight, dw.fcBias, dx.fc, x.ln2, w.fcWeight, N, C, 4*C)
	layerNormBackward(dx.attnResidual, dw.ln2Gain, dw.ln2Bias, dx.ln2, x.attnResidual, w.ln2Gain, x.ln2Mean, x.ln2InvStd, N, C)
	// Attention block.
	residualBackward(dx.input, dx.attnProj, dx.attnResidual)
	matmulBackward(dx.attnOut, dw.attnProjWeight, dw.attnProjBias, dx.attnProj, x.attnOut, w.attnProjWeight, N, C, C)
	attentionBackward(dx.qkv, dx.attnOut, x.qkv, x.attnWeights, m.batchSize, m.seqLen, C, NH)
	matmulBackward(dx.ln1, dw.qkvWeight, dw.qkvBias, dx.qkv, x.ln1, w.qkvWeight, N, C, 3*C)
	layerNormBackward(dx.input, dw.ln1Gain, dw.ln1Bias, dx.ln1, x.input, w.ln1Gain, x.ln1Mean, x.ln1InvStd, N, C)
}
