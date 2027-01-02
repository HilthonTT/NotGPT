package api

// ModelInfo describes a model the server can run.
type ModelInfo struct {
	ID        string  `json:"id"`
	Params    int     `json:"params"`
	Layers    int     `json:"layers"`
	Channels  int     `json:"channels"`
	Context   int     `json:"context"`
	Vocab     int     `json:"vocab"`
	Step      int     `json:"step"`
	Stage     string  `json:"stage"`
	ValLoss   float32 `json:"val_loss"`
	IsDefault bool    `json:"is_default"`
}
