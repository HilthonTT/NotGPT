package gpt

import (
	"errors"
	"fmt"
)

// Config holds the model's dimensions.
type Config struct {
	VocabSize int `json:"vocab_size"`
	MaxSeqLen int `json:"max_seq_len"`
	NumLayers int `json:"num_layers"`
	NumHeads  int `json:"num_heads"`
	Channels  int `json:"channels"`
}

// Presets are sized for CPU training. VocabSize is filled in from the tokenizer
var Presets = map[string]Config{
	// ~1M params: smoke tests, trains in minutes.
	"nano": {MaxSeqLen: 256, NumLayers: 4, NumHeads: 4, Channels: 128},
	// ~7M params: first real model, trains in hours.
	"micro": {MaxSeqLen: 256, NumLayers: 6, NumHeads: 8, Channels: 256},
	// ~18M params: the target chat/coding model, a day or more on 8 cores.
	"small": {MaxSeqLen: 512, NumLayers: 8, NumHeads: 6, Channels: 384},
	// ~45M params: only if you are patient.
	"base": {MaxSeqLen: 512, NumLayers: 12, NumHeads: 8, Channels: 512},
}

// maxVocabSize is the most tokens a uint16 token ID can address (IDs 0..65535).
const maxVocabSize = 1 << 16

// Validate reports whether the configuration is usable.
func (c Config) Validate() error {
	switch {
	case c.VocabSize <= 0 || c.VocabSize > maxVocabSize:
		return fmt.Errorf("vocab_size must be in 1..%d (token IDs are stored as uint16)", maxVocabSize)
	case c.MaxSeqLen <= 0, c.NumLayers <= 0, c.NumHeads <= 0, c.Channels <= 0:
		return errors.New("all dimensions must be positive")
	case c.Channels%c.NumHeads != 0:
		return fmt.Errorf("channels (%d) must be divisible by num_heads (%d)", c.Channels, c.NumHeads)
	}
	return nil
}

// checkTokens reports whether every token ID is in the vocabulary.
func (c Config) checkTokens(tokens []int32) error {
	for _, token := range tokens {
		if token < 0 || int(token) >= c.VocabSize {
			return fmt.Errorf("token id %d out of range", token)
		}
	}
	return nil
}

// NumParams is the total parameter count.
func (c Config) NumParams() int {
	total := 0
	for _, size := range c.paramSizes() {
		total += size
	}
	return total
}

// paramSizes returns the length of each parameter tensor, indexed by the param* constants.
// Per-layer tensors hold all NumLayers layers back to back.
func (c Config) paramSizes() [numParamTensors]int {
	V, T, L, C := c.VocabSize, c.MaxSeqLen, c.NumLayers, c.Channels
	return [numParamTensors]int{
		paramTokenEmb:       V * C,
		paramPosEmb:         T * C,
		paramLN1Gain:        L * C,
		paramLN1Bias:        L * C,
		paramQKVWeight:      L * 3 * C * C,
		paramQKVBias:        L * 3 * C,
		paramAttnProjWeight: L * C * C,
		paramAttnProjBias:   L * C,
		paramLN2Gain:        L * C,
		paramLN2Bias:        L * C,
		paramFCWeight:       L * 4 * C * C,
		paramFCBias:         L * 4 * C,
		paramFCProjWeight:   L * C * 4 * C,
		paramFCProjBias:     L * C,
		paramLNFGain:        C,
		paramLNFBias:        C,
	}
}
