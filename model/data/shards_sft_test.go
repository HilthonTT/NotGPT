package data

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"notgpt/model/chatfmt"
	"notgpt/model/tokenizer"
)

// writeSFT writes a conversation file and returns its workspace.
func writeSFT(t *testing.T, content string) Workspace {
	t.Helper()
	ws := Workspace{Root: filepath.Join(t.TempDir(), "ws[1]")} // glob characters must not matter
	if err := os.MkdirAll(ws.Raw("sft"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws.Raw("sft"), "a.jsonl"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return ws
}

// TestBuildSFT checks the train/val split, the length limit, the metadata and the errors.
func TestBuildSFT(t *testing.T) {
	// A byte-level tokenizer: "hi" renders to 4 tokens, with <|user|> and <|end|>.
	tok, err := tokenizer.New(nil, chatfmt.SpecialTokens())
	if err != nil {
		t.Fatal(err)
	}
	const short = `{"messages":[{"role":"user","content":"hi"}]}` + "\n"
	long := fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, strings.Repeat("x", 50)) + "\n"
	ws := writeSFT(t, long+strings.Repeat(short, ValEvery+1))
	got, err := BuildSFT(ws, tok, 10, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := ShardMeta{Source: "sft", Stage: "sft", TrainTokens: 4 * (ValEvery - 1), ValTokens: 8,
		Docs: ValEvery + 1, TokenizerHash: tok.Hash(), HasMask: true}
	if got != want {
		t.Errorf("BuildSFT = %+v, want %+v", got, want)
	}
	if listed, err := ListShards(ws, "sft"); err != nil || !slices.Equal(listed, []ShardMeta{want}) {
		t.Errorf("ListShards = %+v, %v", listed, err)
	}
	checkFile(t, filepath.Join(ws.Shards("sft"), "sft.val.idx"), []uint64{0, 4, 8})

	for name, content := range map[string]string{
		"broken JSON":  short + "{",
		"unknown role": `{"messages":[{"role":"robot"}]}`,
	} {
		if _, err := BuildSFT(writeSFT(t, content), tok, 10, nil); err == nil {
			t.Errorf("%s: BuildSFT accepted it", name)
		}
	}
	if _, err := BuildSFT(Workspace{Root: t.TempDir()}, tok, 10, nil); err == nil {
		t.Error("BuildSFT accepted a workspace without conversations")
	}

	// A failed rebuild replaces the shards, so neither the old metadata nor the half-written
	// shards may stay behind: the loader would train on them.
	if err := os.WriteFile(filepath.Join(ws.Raw("sft"), "a.jsonl"), []byte(short+"{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := BuildSFT(ws, tok, 10, nil); err == nil {
		t.Fatal("BuildSFT accepted broken JSON")
	}
	if listed, err := ListShards(ws, "sft"); err != nil || len(listed) != 0 {
		t.Errorf("after a failed build, ListShards = %+v, %v", listed, err)
	}
	if files, _ := os.ReadDir(ws.Shards("sft")); len(files) != 0 {
		t.Errorf("after a failed build, %v are left", files)
	}
}

// TestSampleSFT checks which text is sampled and where it stops.
func TestSampleSFT(t *testing.T) {
	ws := writeSFT(t, `{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","tool_calls":[{"name":"ls","arguments":{}}]}]}
{"messages":[{"role":"user","content":"bye"}]}
{`)
	sample := func(maxBytes int64) ([]string, error) {
		var got []string
		err := SampleSFT(ws, maxBytes, func(text string) { got = append(got, text) })
		return got, err
	}
	if got, err := sample(1); err != nil || !slices.Equal(got, []string{"hi", "ok", chatfmt.CallJSON("ls", nil)}) {
		t.Errorf("got %q, %v", got, err)
	}
	if got, err := sample(0); err != nil || len(got) != 0 {
		t.Errorf("a limit of 0 gave %q, %v", got, err)
	}
	if _, err := sample(1000); err == nil {
		t.Error("SampleSFT accepted broken JSON")
	}
}

// TestBuildSFTFew checks that a handful of conversations still gets a validation set, and that
// skipping every conversation is an error rather than an empty shard set.
func TestBuildSFTFew(t *testing.T) {
	tok, err := tokenizer.New(nil, chatfmt.SpecialTokens())
	if err != nil {
		t.Fatal(err)
	}
	const short = `{"messages":[{"role":"user","content":"hi"}]}` + "\n"
	got, err := BuildSFT(writeSFT(t, strings.Repeat(short, 3)), tok, 10, nil)
	if err != nil || got.Docs != 3 || got.TrainTokens != 8 || got.ValTokens != 4 {
		t.Errorf("BuildSFT = %+v, %v, want 2 conversations for training and 1 for validation", got, err)
	}
	if _, err := BuildSFT(writeSFT(t, short), tok, 3, nil); err == nil {
		t.Error("BuildSFT accepted a build where every conversation was too long")
	}
}
