package data

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// writeShard writes shards/<stage>/<name>.<split>.* holding docs, with masks when masks is not nil.
func writeShard(t *testing.T, ws Workspace, stage, name, split string, docs [][]int32, masks [][]uint8) {
	t.Helper()
	w, err := newShardWriter(filepath.Join(ws.Shards(stage), name+"."+split), masks != nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, doc := range docs {
		var mask []uint8
		if masks != nil {
			mask = masks[i]
		}
		if err := w.add(doc, mask); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.close(); err != nil {
		t.Fatal(err)
	}
}

func TestParseMix(t *testing.T) {
	got, err := ParseMix(" a = 0.5 ,b=2")
	if err != nil || len(got) != 2 || got["a"] != 0.5 || got["b"] != 2 {
		t.Fatalf("got %v, %v", got, err)
	}
	for _, bad := range []string{"a", "=1", "a=-1", "a=NaN", "a=Inf", "a=x", "a=1,a=2"} {
		if _, err := ParseMix(bad); err == nil {
			t.Errorf("ParseMix(%q) accepted it", bad)
		}
	}
}

func TestLoaderMix(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	writeShard(t, ws, "pretrain", "a", "train", [][]int32{{1, 1, 1, 1, 1, 1}}, nil)
	writeShard(t, ws, "pretrain", "b", "train", [][]int32{{2, 2, 2, 2, 2, 2}}, nil)

	if _, err := OpenLoader(ws, "pretrain", "train", LoaderOptions{Mix: map[string]float64{"typo": 1}}); err == nil {
		t.Error("a mix naming no shard was accepted")
	}
	if _, err := OpenLoader(ws, "pretrain", "val", LoaderOptions{}); !errors.Is(err, ErrNoShards) {
		t.Errorf("missing split: got %v, want ErrNoShards", err)
	}

	// A weight of 0 leaves the shard out, so only b is ever drawn.
	l, err := OpenLoader(ws, "pretrain", "train", LoaderOptions{Mix: map[string]float64{"a": 0, "b": 1}})
	if err != nil {
		t.Fatal(err)
	}
	in, tg := make([]int32, 4*3), make([]int32, 4*3)
	for range 20 {
		l.Next(4, 3, in, tg)
		for i := range in {
			if in[i] != 2 || tg[i] != 2 {
				t.Fatalf("drew from a shard with weight 0: inputs %v targets %v", in, tg)
			}
		}
	}
}

// TestLoaderWindowsReachTheEnd checks that unaligned windows cover the last token as a target and
// never run past the data.
func TestLoaderWindowsReachTheEnd(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	writeShard(t, ws, "pretrain", "a", "train", [][]int32{{0, 1, 2, 3, 4}}, nil)
	l, err := OpenLoader(ws, "pretrain", "train", LoaderOptions{Pad: 9})
	if err != nil {
		t.Fatal(err)
	}
	in, tg := make([]int32, 3), make([]int32, 3)
	sawLast := false
	for range 200 {
		l.Next(1, 3, in, tg)
		for i := range in {
			if tg[i] != in[i]+1 {
				t.Fatalf("window ran past the data: inputs %v targets %v", in, tg)
			}
		}
		sawLast = sawLast || tg[2] == 4
	}
	if !sawLast {
		t.Error("no window ever had the last token as a target")
	}
}

// TestLoaderAligned checks that aligned windows start at documents, never at the end of the data,
// and follow the mask.
func TestLoaderAligned(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	docs := [][]int32{{1, 2, 3}, {4, 5, 6}}
	masks := [][]uint8{{0, 0, 1}, {0, 1, 1}}
	writeShard(t, ws, "sft", "sft", "train", docs, masks)
	l, err := OpenLoader(ws, "sft", "train", LoaderOptions{Aligned: true, Pad: 0})
	if err != nil {
		t.Fatal(err)
	}
	in, tg := make([]int32, 4), make([]int32, 4)
	for range 50 {
		l.Next(1, 4, in, tg)
		switch in[0] {
		case 1: // tokens 1 2 3 4: 3 is a target, and 5, the start of the next answer
			if want := []int32{-1, 3, -1, 5}; !slices.Equal(tg, want) {
				t.Fatalf("targets %v, want %v", tg, want)
			}
		case 4: // tokens 4 5 6 then padding: 5 and 6 are targets
			if want := []int32{5, 6, -1, -1}; !slices.Equal(tg, want) || in[3] != 0 {
				t.Fatalf("inputs %v targets %v, want targets %v and padding", in, tg, want)
			}
		default:
			t.Fatalf("window does not start at a document: %v", in)
		}
	}
}

func TestLoaderRejectsMismatchedFiles(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	writeShard(t, ws, "sft", "sft", "train", [][]int32{{1, 2, 3}}, [][]uint8{{0, 1, 1}})
	prefix := filepath.Join(ws.Shards("sft"), "sft.train")
	if err := os.WriteFile(prefix+".mask", []byte{1}, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenLoader(ws, "sft", "train", LoaderOptions{}); err == nil {
		t.Error("a mask shorter than the tokens was accepted")
	}
	if err := os.WriteFile(prefix+".mask", []byte{0, 1, 1}, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(prefix+".bin", []byte{1, 0, 2}, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenLoader(ws, "sft", "train", LoaderOptions{}); err == nil {
		t.Error("an odd-sized token file was accepted")
	}
}
