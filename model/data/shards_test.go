package data

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestListShards checks that written metadata is found again.
func TestListShards(t *testing.T) {
	ws := Workspace{Root: filepath.Join(t.TempDir(), "ws[1]")} // glob characters must not matter
	dir := ws.Shards("pretrain")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	want := []ShardMeta{
		{Source: "a", Stage: "pretrain", TrainTokens: 10, ValTokens: 2, Docs: 3, TokenizerHash: "h"},
		{Source: "b", Stage: "pretrain", HasMask: true},
	}
	for _, m := range want {
		if err := writeMeta(filepath.Join(dir, m.Source+".json"), m); err != nil {
			t.Fatal(err)
		}
	}
	got, err := ListShards(ws, "pretrain")
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("ListShards = %+v, %v, want %+v", got, err, want)
	}
	if err := os.WriteFile(filepath.Join(dir, "c.json"), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ListShards(ws, "pretrain"); err == nil {
		t.Error("ListShards accepted broken metadata")
	}
}

// TestSampleText checks that the limit applies to each source separately.
func TestSampleText(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	writeDocs(t, ws.Raw("a"), "1234", "5678", "never")
	writeDocs(t, ws.Raw("b"), "xy")
	var got []string
	err := SampleText(ws, []string{"a", "b"}, 5, func(source, text string) {
		got = append(got, source+":"+text)
	})
	if want := []string{"a:1234", "a:5678", "b:xy"}; err != nil || !slices.Equal(got, want) {
		t.Errorf("got %q, %v, want %q", got, err, want)
	}
	got = nil
	err = SampleText(ws, []string{"a", "b"}, 0, func(source, text string) {
		got = append(got, source+":"+text)
	})
	if err != nil || len(got) != 0 {
		t.Errorf("a limit of 0 gave %q, %v", got, err)
	}
}
