package gpt

// activations holds every intermediate tensor of one forward pass for a fixed (batchSize,
// seqLen), so the backward pass can reuse them. The backward pass keeps a second set for the
// gradients, which skips the buffers marked forward-only. Per-layer buffers hold all layers
// back to back; use layer to get one layer's slices.
//
// Shapes below use B = batch size, T = sequence length, C = channels, L = layers, NH = heads,
// V = vocabulary size.
type activations struct {
	channels, numHeads, seqLen, numRows int // numRows = B*T

	embedded                []float32 // (B, T, C), the token plus position embeddings
	ln1, ln1Mean, ln1InvStd []float32 // (L, B, T, C), (L, B, T), (L, B, T)
	qkv                     []float32 // (L, B, T, 3C)
	attnOut                 []float32 // (L, B, T, C), attention output before the projection
	attnWeights             []float32 // (L, B, NH, T, T), forward only
	attnProj                []float32 // (L, B, T, C)
	attnResidual            []float32 // (L, B, T, C), the layer input plus attnProj
	ln2, ln2Mean, ln2InvStd []float32 // (L, B, T, C), (L, B, T), (L, B, T)
	fc, fcGelu              []float32 // (L, B, T, 4C), the MLP's hidden layer before and after GELU
	fcProj                  []float32 // (L, B, T, C)
	layerOut                []float32 // (L, B, T, C), attnResidual plus fcProj
	lnf, lnfMean, lnfInvStd []float32 // (B, T, C), (B, T), (B, T)
	logits                  []float32 // (B, T, V)
	probs                   []float32 // (B, T, V), forward only
	losses                  []float32 // (B, T), forward only
}

// newActivations allocates the buffers. With forGrads, the forward-only buffers (layer norm
// statistics, attention weights, probabilities and losses) are left nil.
func newActivations(c Config, batchSize, seqLen int, forGrads bool) *activations {
	C, L, NH, V := c.Channels, c.NumLayers, c.NumHeads, c.VocabSize
	N := batchSize * seqLen
	alloc := func(n int) []float32 { return make([]float32, n) }
	a := &activations{
		channels: C, numHeads: NH, seqLen: seqLen, numRows: N,
		embedded:     alloc(N * C),
		ln1:          alloc(L * N * C),
		qkv:          alloc(L * N * 3 * C),
		attnOut:      alloc(L * N * C),
		attnProj:     alloc(L * N * C),
		attnResidual: alloc(L * N * C),
		ln2:          alloc(L * N * C),
		fc:           alloc(L * N * 4 * C),
		fcGelu:       alloc(L * N * 4 * C),
		fcProj:       alloc(L * N * C),
		layerOut:     alloc(L * N * C),
		lnf:          alloc(N * C),
		logits:       alloc(N * V),
	}
	if !forGrads {
		a.ln1Mean, a.ln1InvStd = alloc(L*N), alloc(L*N)
		a.ln2Mean, a.ln2InvStd = alloc(L*N), alloc(L*N)
		a.lnfMean, a.lnfInvStd = alloc(N), alloc(N)
		a.attnWeights = alloc(L * batchSize * NH * seqLen * seqLen)
		a.probs = alloc(N * V)
		a.losses = alloc(N)
	}
	return a
}

// zero clears the buffers the backward pass accumulates into.
func (a *activations) zero() {
	for _, s := range [][]float32{a.embedded, a.ln1, a.qkv, a.attnOut, a.attnProj, a.attnResidual,
		a.ln2, a.fc, a.fcGelu, a.fcProj, a.layerOut, a.lnf, a.logits} {
		clear(s)
	}
}

// layerActivations holds one transformer layer's slices of the per-layer buffers.
type layerActivations struct {
	input                   []float32 // the previous layer's output, or the embeddings
	ln1, ln1Mean, ln1InvStd []float32
	qkv                     []float32
	attnOut, attnWeights    []float32
	attnProj, attnResidual  []float32
	ln2, ln2Mean, ln2InvStd []float32
	fc, fcGelu              []float32
	fcProj, output          []float32
}

// layer returns layer l's slices. Buffers that are not allocated come back nil.
func (a *activations) layer(l int) layerActivations {
	N, C := a.numRows, a.channels
	input := a.embedded
	if l > 0 {
		input = layerSlice(a.layerOut, l-1, N*C)
	}
	return layerActivations{
		input:        input,
		ln1:          layerSlice(a.ln1, l, N*C),
		ln1Mean:      layerSlice(a.ln1Mean, l, N),
		ln1InvStd:    layerSlice(a.ln1InvStd, l, N),
		qkv:          layerSlice(a.qkv, l, N*3*C),
		attnOut:      layerSlice(a.attnOut, l, N*C),
		attnWeights:  layerSlice(a.attnWeights, l, N*a.numHeads*a.seqLen),
		attnProj:     layerSlice(a.attnProj, l, N*C),
		attnResidual: layerSlice(a.attnResidual, l, N*C),
		ln2:          layerSlice(a.ln2, l, N*C),
		ln2Mean:      layerSlice(a.ln2Mean, l, N),
		ln2InvStd:    layerSlice(a.ln2InvStd, l, N),
		fc:           layerSlice(a.fc, l, N*4*C),
		fcGelu:       layerSlice(a.fcGelu, l, N*4*C),
		fcProj:       layerSlice(a.fcProj, l, N*C),
		output:       layerSlice(a.layerOut, l, N*C),
	}
}
