package data

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"notgpt/model/chatfmt"
)

func TestCopyDocs(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stories.txt")
	text := "one\n" + chatfmt.EndOfText + "\ntwo\n" + chatfmt.EndOfText + "\nthree\n"
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "raw")
	w, err := NewRawWriter(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := copyDocs(context.Background(), path, w, FetchOptions{MaxBytes: 6}); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if got, want := readDocs(t, dir, 10), []string{"one", "two"}; !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestCopyDocsCancelled(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stories.txt")
	if err := os.WriteFile(path, []byte("one\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	w, err := NewRawWriter(filepath.Join(t.TempDir(), "raw"))
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := copyDocs(ctx, path, w, FetchOptions{}); err == nil {
		t.Fatal("want the context's error")
	}
}
