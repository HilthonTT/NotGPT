package train

import (
	"context"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"notgpt/model/chatfmt"
	"notgpt/model/data"
	"notgpt/model/gpt"
	"notgpt/model/tokenizer"
)

// tinyWorkspace makes a workspace with pretraining shards and a tiny checkpoint to start from,
// and returns the workspace and the checkpoint's path.
func tinyWorkspace(t *testing.T) (data.Workspace, string) {
	t.Helper()
	ws := data.Workspace{Root: t.TempDir()}
	tok, err := tokenizer.New(nil, []string{chatfmt.EndOfText, chatfmt.Pad})
	if err != nil {
		t.Fatal(err)
	}
	tokJSON, err := tok.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	m, err := gpt.New(gpt.Config{VocabSize: tok.VocabSize(), MaxSeqLen: 8, NumLayers: 1, NumHeads: 2, Channels: 8}, 1)
	if err != nil {
		t.Fatal(err)
	}
	init := filepath.Join(ws.Root, "init.ngpt")
	if err := m.Save(init, gpt.CheckpointHeader{Tokenizer: tokJSON}); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, split := range []string{"train", "val"} {
		tokens := make([]uint16, 200)
		for i := range tokens {
			tokens[i] = uint16('a' + rng.IntN(4))
		}
		writeShardFiles(t, filepath.Join(ws.Shards("pretrain"), "text."+split), tokens)
	}
	return ws, init
}

// writeShardFiles writes tokens as one document in <prefix>.bin and .idx.
func writeShardFiles(t *testing.T, prefix string, tokens []uint16) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(prefix), 0o755); err != nil {
		t.Fatal(err)
	}
	var bin, idx []byte
	for _, tok := range tokens {
		bin = binary.LittleEndian.AppendUint16(bin, tok)
	}
	idx = binary.LittleEndian.AppendUint64(idx, 0)
	idx = binary.LittleEndian.AppendUint64(idx, uint64(len(tokens)))
	if err := os.WriteFile(prefix+".bin", bin, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(prefix+".idx", idx, 0o644); err != nil {
		t.Fatal(err)
	}
}

func tinyOptions(init string, steps int) Options {
	return Options{
		Run: "test", InitCheckpoint: init, Steps: steps, BatchSize: 2, AccumSteps: 2,
		EvalEvery: 2, EvalBatches: 2, SaveEvery: 2, SampleEvery: 2, Threads: 1,
	}
}

func TestRunAndResume(t *testing.T) {
	ws, init := tinyWorkspace(t)
	tr := &Trainer{WS: ws, Opt: tinyOptions(init, 4), Logf: t.Logf}
	if err := tr.Run(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	dir := ws.Run("test")
	checkRun(t, dir, "finished", 4, 4)
	if _, err := os.Stat(filepath.Join(dir, "best.ngpt")); err != nil {
		t.Errorf("no best checkpoint: %v", err)
	}
	st, err := ReadStatus(dir)
	if err != nil {
		t.Fatal(err)
	}
	if st.ValLoss <= 0 || st.TokensSeen != 4*2*8*2 || st.Preset != "custom" {
		t.Errorf("status %+v: want a validation loss, %d tokens seen and the custom preset", st, 4*2*8*2)
	}

	// A new run may not overwrite it.
	again := &Trainer{WS: ws, Opt: tinyOptions(init, 4)}
	if err := again.Run(context.Background(), false); err == nil {
		t.Error("a new run overwrote an existing one")
	}

	// Resuming with more steps continues from the checkpoint and its optimizer state.
	resumed := &Trainer{WS: ws, Opt: Options{Run: "test", Steps: 6}, Logf: t.Logf}
	if err := resumed.Run(context.Background(), true); err != nil {
		t.Fatal(err)
	}
	checkRun(t, dir, "finished", 6, 6)
	if st, _ := ReadStatus(dir); st.TokensSeen != 6*2*8*2 {
		t.Errorf("tokens seen %d after resuming, want %d", st.TokensSeen, 6*2*8*2)
	}
}

func TestRunStopsAndSaves(t *testing.T) {
	ws, init := tinyWorkspace(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	tr := &Trainer{WS: ws, Opt: tinyOptions(init, 4)}
	if err := tr.Run(ctx, false); err == nil {
		t.Fatal("want the context's error")
	}
	checkRun(t, ws.Run("test"), "stopped", 0, 0)
}

// checkRun checks the run's state, the step of its latest checkpoint and its metric count.
func checkRun(t *testing.T, dir, state string, step, metrics int) {
	t.Helper()
	st, err := ReadStatus(dir)
	if err != nil {
		t.Fatal(err)
	}
	if st.State != state || st.Step != step {
		t.Errorf("status is %s at step %d (%s), want %s at step %d", st.State, st.Step, st.Error, state, step)
	}
	h, err := gpt.ReadHeader(filepath.Join(dir, "latest.ngpt"))
	if err != nil {
		t.Fatal(err)
	}
	if h.Step != step {
		t.Errorf("latest checkpoint is at step %d, want %d", h.Step, step)
	}
	m, err := ReadMetrics(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(m) != metrics {
		t.Errorf("%d metric lines, want %d", len(m), metrics)
	}
}
