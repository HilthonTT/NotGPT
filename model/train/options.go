package train

import "math"

// Options configure a training run. They are saved to runs/<run>/options.json so --resume can
// reuse them. Steps count optimizer steps, starting from 0.
type Options struct {
	Run    string `json:"run"`    // the run's name, which is also its folder under runs/
	Stage  string `json:"stage"`  // "pretrain" or "sft" (supervised chat fine-tuning)
	Preset string `json:"preset"` // the model size, a key of gpt.Presets
	SeqLen int    `json:"seq_len"`

	// Each optimizer step accumulates gradients over AccumSteps batches of BatchSize
	// sequences, so it sees BatchSize*AccumSteps sequences.
	BatchSize  int `json:"batch"`
	AccumSteps int `json:"accum"`
	Steps      int `json:"steps"` // total optimizer steps

	// The learning rate rises linearly to LR over WarmupSteps steps, then follows a cosine
	// down to MinLRFraction*LR at the last step. See LRAt.
	LR            float32 `json:"lr"`
	MinLRFraction float32 `json:"min_lr_frac"`
	WarmupSteps   int     `json:"warmup"`
	WeightDecay   float32 `json:"weight_decay"`
	GradClip      float32 `json:"grad_clip"` // the most the global gradient norm may be

	DataMix        string `json:"mix"`            // which training data to draw from
	InitCheckpoint string `json:"init,omitempty"` // the checkpoint to start from (sft)

	EvalEvery   int `json:"eval_every"`   // steps between evaluations
	EvalBatches int `json:"eval_batches"` // batches each evaluation averages over
	SaveEvery   int `json:"save_every"`   // steps between checkpoints
	SampleEvery int `json:"sample_every"` // steps between printed text samples

	Seed    uint64 `json:"seed"`
	Threads int    `json:"threads"` // worker goroutines
}

// Defaults fills every option left at its zero value with the default. Stage and Steps are
// filled first because the defaults of LR and WarmupSteps depend on them.
func (o *Options) Defaults() {
	if o.Stage == "" {
		o.Stage = "pretrain"
	}
	if o.Preset == "" {
		o.Preset = "micro"
	}
	if o.BatchSize == 0 {
		o.BatchSize = 8
	}
	if o.AccumSteps == 0 {
		o.AccumSteps = 4
	}
	if o.Steps == 0 {
		o.Steps = 5000
	}
	if o.LR == 0 {
		o.LR = 6e-4
		// Fine-tuning starts from trained weights, so it takes smaller steps.
		if o.Stage == "sft" {
			o.LR = 2e-4
		}
	}
	if o.MinLRFraction == 0 {
		o.MinLRFraction = 0.1
	}
	if o.WarmupSteps == 0 {
		// About a tenth of a short run, at most 200 steps; never 0, which LRAt divides by.
		o.WarmupSteps = min(200, o.Steps/10+1)
	}
	if o.WeightDecay == 0 {
		o.WeightDecay = 0.1
	}
	if o.GradClip == 0 {
		o.GradClip = 1
	}
	if o.EvalEvery == 0 {
		o.EvalEvery = 250
	}
	if o.EvalBatches == 0 {
		o.EvalBatches = 20
	}
	if o.SaveEvery == 0 {
		o.SaveEvery = 250
	}
	if o.SampleEvery == 0 {
		o.SampleEvery = 500
	}
	if o.Seed == 0 {
		o.Seed = 1337
	}
}

// LRAt returns the learning rate for step: a linear warmup from LR/WarmupSteps to LR over the
// first WarmupSteps steps, then a cosine decay from LR to MinLRFraction*LR at the last step,
// Steps-1. Steps past the end keep the minimum.
func (o Options) LRAt(step int) float32 {
	if step < o.WarmupSteps {
		return o.LR * float32(step+1) / float32(o.WarmupSteps)
	}

	// How far through the decay this step is, from 0 to 1.
	decaySteps := max(1, o.Steps-1-o.WarmupSteps)
	progress := math.Min(float64(step-o.WarmupSteps)/float64(decaySteps), 1)
	maxLR := float64(o.LR)
	minLR := maxLR * float64(o.MinLRFraction)
	// The cosine term falls from 1 to 0 as progress goes from 0 to 1.
	return float32(minLR + (maxLR-minLR)*0.5*(1+math.Cos(math.Pi*progress)))
}
