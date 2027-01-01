package gpt

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// trainedModel returns a tiny model after one AdamW step, so it has optimizer state.
func trainedModel(t *testing.T, seed uint64) *Model {
	t.Helper()
	m, err := New(tinyCfg, seed)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward([]int32{1, 2, 3}, []int32{2, 3, 4}, 1, 3); err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(1); err != nil {
		t.Fatal(err)
	}
	m.AdamW(DefaultAdamW(1e-3))
	return m
}

func TestCheckpointRoundTrip(t *testing.T) {
	m := trainedModel(t, 1)
	path := filepath.Join(t.TempDir(), "sub", "model.ngpt")
	tok := json.RawMessage(`{"merges":[],"special":[]}`)
	if err := m.Save(path, CheckpointHeader{Run: "r", Stage: "pretrain", Step: 99, Tokenizer: tok}); err != nil {
		t.Fatal(err)
	}

	h, err := ReadHeader(path)
	if err != nil {
		t.Fatal(err)
	}
	if h.Step != m.Step || h.Config != m.Config || h.Run != "r" || string(h.Tokenizer) != string(tok) {
		t.Errorf("header = %+v: want the model's step %d and config, and the fields given", h, m.Step)
	}

	got, _, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Step != m.Step || got.Config != m.Config || !slices.Equal(got.weights, m.weights) {
		t.Fatal("the loaded model differs from the saved one")
	}
	if !slices.Equal(got.Params.LNFBias, m.Params.LNFBias) {
		t.Fatal("the loaded params do not view the weights")
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Errorf("want only the checkpoint in its folder, got %d entries", len(entries))
	}
}

func TestLoadRejectsBadFiles(t *testing.T) {
	m := trainedModel(t, 1)
	dir := t.TempDir()
	good := filepath.Join(dir, "good.ngpt")
	if err := m.Save(good, CheckpointHeader{}); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(good)
	if err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string][]byte{
		"not a checkpoint": []byte("hello, world, this is text"),
		"truncated":        data[:len(data)-3],
		"trailing data":    append(slices.Clone(data), 0, 0, 0, 0),
		"empty":            nil,
	} {
		path := filepath.Join(dir, strings.ReplaceAll(name, " ", "-"))
		if err := os.WriteFile(path, bad, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := Load(path); err == nil {
			t.Errorf("%s: Load accepted it", name)
		}
	}
}

func TestOptimizerRoundTrip(t *testing.T) {
	m := trainedModel(t, 1)
	path := filepath.Join(t.TempDir(), "model.opt")
	if err := m.SaveOptimizer(path); err != nil {
		t.Fatal(err)
	}
	got, err := New(tinyCfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	got.Step = m.Step
	if err := got.LoadOptimizer(path); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.firstMoment, m.firstMoment) || !slices.Equal(got.secondMoment, m.secondMoment) {
		t.Fatal("the loaded moments differ from the saved ones")
	}
}

func TestLoadOptimizerRejectsMismatch(t *testing.T) {
	m := trainedModel(t, 1)
	path := filepath.Join(t.TempDir(), "model.opt")
	if err := m.SaveOptimizer(path); err != nil {
		t.Fatal(err)
	}

	otherStep, err := New(tinyCfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := otherStep.LoadOptimizer(path); err == nil {
		t.Error("accepted state from another step")
	}
	if otherStep.firstMoment != nil || otherStep.Step != 0 {
		t.Error("a rejected load changed the model")
	}

	bigger := tinyCfg
	bigger.NumLayers++
	otherSize, err := New(bigger, 2)
	if err != nil {
		t.Fatal(err)
	}
	otherSize.Step = m.Step
	if err := otherSize.LoadOptimizer(path); err == nil {
		t.Error("accepted state for a model of another size")
	}
}

func TestSaveOptimizerRemovesStaleState(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.opt")
	if err := trainedModel(t, 1).SaveOptimizer(path); err != nil {
		t.Fatal(err)
	}
	fresh, err := New(tinyCfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := fresh.SaveOptimizer(path); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("a model without optimizer state left the old file in place")
	}
	if err := fresh.SaveOptimizer(path); err != nil {
		t.Fatalf("with no file to remove: %v", err)
	}
}

func TestFloatsRoundTrip(t *testing.T) {
	want := make([]float32, 2*floatChunk+5) // more than one chunk, and a partial one
	for i := range want {
		want[i] = float32(i) * -0.5
	}
	var b strings.Builder
	if err := writeFloats(&b, want); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(want))
	if err := readFloats(strings.NewReader(b.String()), got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("round trip changed the values")
	}
	if err := readFloats(strings.NewReader(b.String()[:10]), got); err == nil {
		t.Fatal("a short read was accepted")
	}
}
