package train

import "testing"

// TestDefaults checks the filled-in values, the ones that depend on other options, and that
// options already set are kept.
func TestDefaults(t *testing.T) {
	pretrain := Options{
		Stage: "pretrain", Preset: "micro", BatchSize: 8, AccumSteps: 4, Steps: 5000,
		LR: 6e-4, MinLRFraction: 0.1, WarmupSteps: 200, WeightDecay: 0.1, GradClip: 1,
		EvalEvery: 250, EvalBatches: 20, SaveEvery: 250, SampleEvery: 500, Seed: 1337,
	}
	shortSFT := pretrain
	shortSFT.Stage, shortSFT.Steps, shortSFT.LR, shortSFT.WarmupSteps = "sft", 50, 2e-4, 6
	custom := Options{
		Run: "r", Stage: "sft", Preset: "nano", SeqLen: 64, BatchSize: 1, AccumSteps: 2, Steps: 3,
		LR: 0.5, MinLRFraction: 0.6, WarmupSteps: 7, WeightDecay: 0.8, GradClip: 9, DataMix: "m",
		InitCheckpoint: "c", EvalEvery: 10, EvalBatches: 11, SaveEvery: 12, SampleEvery: 13,
		Seed: 14, Threads: 15,
	}
	cases := map[string]struct{ in, want Options }{
		"all defaults":       {Options{}, pretrain},
		"short fine-tuning":  {Options{Stage: "sft", Steps: 50}, shortSFT},
		"everything already": {custom, custom},
	}
	for name, tc := range cases {
		got := tc.in
		got.Defaults()
		if got != tc.want {
			t.Errorf("%s:\ngot  %+v\nwant %+v", name, got, tc.want)
		}
	}
}
