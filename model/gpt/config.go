package gpt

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
