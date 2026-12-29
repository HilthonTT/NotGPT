package gpt

// Indices of the parameter tensors, in the order they are laid out in memory.
const (
	paramTokenEmb = iota
	paramPosEmb
	paramLN1Gain
	paramLN1Bias
	paramQKVWeight
	paramQKVBias
	paramAttnProjWeight
	paramAttnProjBias
	paramLN2Gain
	paramLN2Bias
	paramFCWeight
	paramFCBias
	paramFCProjWeight
	paramFCProjBias
	paramLNFGain
	paramLNFBias
	numParamTensors
)

// Params are views into one flat parameter slice, so the optimizer and checkpoints can treat
// all parameters as a single array. Per-layer tensors hold all layers back to back; use layer
// to get one layer's slices. The gradients use the same type.
//
// Weight matrices are stored as (outChannels, inChannels), as matmulForward expects.
type Params struct {
	TokenEmb []float32 // (VocabSize, C), also the output projection (tied embeddings)
	PosEmb   []float32 // (MaxSeqLen, C)

	LN1Gain, LN1Bias []float32 // (L, C), the layer norm before attention
	QKVWeight        []float32 // (L, 3C, C), projects to q, k and v
	QKVBias          []float32 // (L, 3C)
	AttnProjWeight   []float32 // (L, C, C), the attention output projection
	AttnProjBias     []float32 // (L, C)
	LN2Gain, LN2Bias []float32 // (L, C), the layer norm before the MLP
	FCWeight         []float32 // (L, 4C, C), the MLP's expansion
	FCBias           []float32 // (L, 4C)
	FCProjWeight     []float32 // (L, C, 4C), the MLP's projection back to C
	FCProjBias       []float32 // (L, C)
	LNFGain, LNFBias []float32 // (C), the final layer norm
}

// tensors returns pointers to every field, indexed by the param* constants.
func (p *Params) tensors() [numParamTensors]*[]float32 {
	return [numParamTensors]*[]float32{
		paramTokenEmb:       &p.TokenEmb,
		paramPosEmb:         &p.PosEmb,
		paramLN1Gain:        &p.LN1Gain,
		paramLN1Bias:        &p.LN1Bias,
		paramQKVWeight:      &p.QKVWeight,
		paramQKVBias:        &p.QKVBias,
		paramAttnProjWeight: &p.AttnProjWeight,
		paramAttnProjBias:   &p.AttnProjBias,
		paramLN2Gain:        &p.LN2Gain,
		paramLN2Bias:        &p.LN2Bias,
		paramFCWeight:       &p.FCWeight,
		paramFCBias:         &p.FCBias,
		paramFCProjWeight:   &p.FCProjWeight,
		paramFCProjBias:     &p.FCProjBias,
		paramLNFGain:        &p.LNFGain,
		paramLNFBias:        &p.LNFBias,
	}
}

// weightDecayed marks the tensors AdamW applies weight decay to: the matrices, not the biases
// or norm gains.
var weightDecayed = [numParamTensors]bool{
	paramTokenEmb:       true,
	paramPosEmb:         true,
	paramQKVWeight:      true,
	paramAttnProjWeight: true,
	paramFCWeight:       true,
	paramFCProjWeight:   true,
}

// viewParams slices flat into the parameter tensors of c. flat must hold c.NumParams() values.
func viewParams(flat []float32, c Config) Params {
	var p Params
	sizes := c.paramSizes()
	offset := 0
	for i, tensor := range p.tensors() {
		// The capacity limit stops an append to one tensor from overwriting the next.
		*tensor = flat[offset : offset+sizes[i] : offset+sizes[i]]
		offset += sizes[i]
	}
	return p
}

// layerParams holds one transformer layer's slices of the per-layer tensors.
type layerParams struct {
	ln1Gain, ln1Bias             []float32
	qkvWeight, qkvBias           []float32
	attnProjWeight, attnProjBias []float32
	ln2Gain, ln2Bias             []float32
	fcWeight, fcBias             []float32
	fcProjWeight, fcProjBias     []float32
}

// layer returns layer l's slices; channels is the model's channel count.
func (p *Params) layer(l, channels int) layerParams {
	C := channels
	return layerParams{
		ln1Gain:        layerSlice(p.LN1Gain, l, C),
		ln1Bias:        layerSlice(p.LN1Bias, l, C),
		qkvWeight:      layerSlice(p.QKVWeight, l, 3*C*C),
		qkvBias:        layerSlice(p.QKVBias, l, 3*C),
		attnProjWeight: layerSlice(p.AttnProjWeight, l, C*C),
		attnProjBias:   layerSlice(p.AttnProjBias, l, C),
		ln2Gain:        layerSlice(p.LN2Gain, l, C),
		ln2Bias:        layerSlice(p.LN2Bias, l, C),
		fcWeight:       layerSlice(p.FCWeight, l, 4*C*C),
		fcBias:         layerSlice(p.FCBias, l, 4*C),
		fcProjWeight:   layerSlice(p.FCProjWeight, l, 4*C*C),
		fcProjBias:     layerSlice(p.FCProjBias, l, C),
	}
}

// layerSlice returns the l-th block of size elements of s, or nil when s is nil (a buffer that
// is not allocated).
func layerSlice(s []float32, l, size int) []float32 {
	if s == nil {
		return nil
	}
	return s[l*size : (l+1)*size]
}
