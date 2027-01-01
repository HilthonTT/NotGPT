package data

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func localTree(t *testing.T, root string) string {
	t.Helper()
	for name, body := range map[string]string{
		"a.md": "alpha", "b.TXT": "bravo", "c.bin": "charlie", ".hidden/d.md": "delta",
	} {
		path := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestFetchLocal(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	// The root is itself hidden: it is read all the same, but the hidden folder inside it is not.
	root := localTree(t, filepath.Join(t.TempDir(), ".notes"))
	if err := fetchLocal(context.Background(), ws, FetchOptions{Dirs: []string{root}, Exts: []string{"MD", "txt"}}); err != nil {
		t.Fatal(err)
	}
	want := []string{"// file: a.md\nalpha", "// file: b.TXT\nbravo"}
	if got := readDocs(t, ws.Raw("local"), 10); !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestFetchLocalMaxBytes(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	root := localTree(t, t.TempDir())
	opt := FetchOptions{Dirs: []string{root, root}, MaxBytes: 1}
	if err := fetchLocal(context.Background(), ws, opt); err != nil {
		t.Fatal(err)
	}
	if got := readDocs(t, ws.Raw("local"), 10); len(got) != 1 {
		t.Fatalf("got %d docs, want 1: %q", len(got), got)
	}
}

func TestFetchLocalMissingDir(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	opt := FetchOptions{Dirs: []string{filepath.Join(t.TempDir(), "nope")}}
	if err := fetchLocal(context.Background(), ws, opt); err == nil {
		t.Fatal("want an error for a --dir that does not exist")
	}
}
