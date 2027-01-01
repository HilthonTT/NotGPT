package data

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// writeDocs appends docs to dir with a new RawWriter.
func writeDocs(t *testing.T, dir string, docs ...string) {
	t.Helper()
	w, err := NewRawWriter(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, doc := range docs {
		if err := w.Write(doc); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
}

// readDocs returns the documents under dir, stopping after limit of them.
func readDocs(t *testing.T, dir string, limit int) []string {
	t.Helper()
	var docs []string
	err := ReadDocs(dir, func(doc string) bool {
		docs = append(docs, doc)
		return len(docs) < limit
	})
	if err != nil {
		t.Fatal(err)
	}
	return docs
}

// TestRawRoundTrip checks that documents come back cleaned and in order, across several writers
// and parts.
func TestRawRoundTrip(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "src")
	w, err := NewRawWriter(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, doc := range []string{" one\nline two\n", "  ", "t<|endoftext|>wo"} {
		if err := w.Write(doc); err != nil {
			t.Fatal(err)
		}
	}
	if w.Docs != 2 || w.Bytes != int64(len("one\nline two")+len("two")) {
		t.Errorf("Docs = %d, Bytes = %d", w.Docs, w.Bytes)
	}
	w.size = partSize + 1 // as if the part were full
	if err := w.Write("three"); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	writeDocs(t, dir, "four")

	if got, want := readDocs(t, dir, 10), []string{"one\nline two", "two", "three", "four"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := readDocs(t, dir, 3); len(got) != 3 {
		t.Errorf("ReadDocs went on after false: %q", got)
	}
	for _, name := range []string{"part-000.txt", "part-001.txt", "part-002.txt"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Error(err)
		}
	}
}

// TestReadDocsPatternInPath checks that a folder whose name holds glob characters is read like
// any other.
func TestReadDocsPatternInPath(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "src[1]")
	writeDocs(t, dir, "one")
	if err := os.Mkdir(filepath.Join(dir, "dir.txt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, want := readDocs(t, dir, 10), []string{"one"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := readDocs(t, filepath.Join(dir, "missing"), 10); len(got) != 0 {
		t.Errorf("a missing folder gave %q", got)
	}
}

// TestRawWriterNestedSeparator checks that removing a separator cannot leave another one that
// splits the document when it is read back.
func TestRawWriterNestedSeparator(t *testing.T) {
	dir := t.TempDir()
	writeDocs(t, dir, "a\n<|endof<|endoftext|>text|>\nb")
	if got, want := readDocs(t, dir, 10), []string{"a\n\nb"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestRawWriterKeepsParts checks that a gap in the numbering does not make a writer overwrite an
// existing part.
func TestRawWriterKeepsParts(t *testing.T) {
	dir := t.TempDir()
	writeDocs(t, dir, "first")
	writeDocs(t, dir, "second")
	if err := os.Remove(filepath.Join(dir, "part-000.txt")); err != nil {
		t.Fatal(err)
	}
	writeDocs(t, dir, "third")
	if got, want := readDocs(t, dir, 10), []string{"second", "third"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestRawWriterPartSize checks that a document that would take a part past partSize starts a new
// part instead.
func TestRawWriterPartSize(t *testing.T) {
	dir := t.TempDir()
	w, err := NewRawWriter(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write("one"); err != nil {
		t.Fatal(err)
	}
	w.size = partSize - int64(len("two"+DocSeparator)) + 1
	if err := w.Write("two"); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "part-001.txt")); err != nil {
		t.Errorf("the part grew past partSize: %v", err)
	}
}

// TestRawSources checks that only pretraining folders are listed.
func TestRawSources(t *testing.T) {
	ws := Workspace{Root: t.TempDir()}
	if got := ws.RawSources(); len(got) != 0 {
		t.Errorf("an empty workspace has sources %q", got)
	}
	for _, source := range []string{"tinystories", "sft", "gocode"} {
		writeDocs(t, ws.Raw(source), "x")
	}
	if got, want := ws.RawSources(), []string{"gocode", "tinystories"}; !slices.Equal(got, want) {
		t.Errorf("RawSources() = %q, want %q", got, want)
	}
}

// TestSplitDocs checks line endings, separators with spaces around them, and lines longer than
// any fixed buffer.
func TestSplitDocs(t *testing.T) {
	long := strings.Repeat("x", 65<<20)
	in := "a\r\nb\r\n <|endoftext|>  \r\n\r\n<|endoftext|>\n" + long + "\n<|endoftext|>\nc"
	var got []string
	stop, err := splitDocs(strings.NewReader(in), func(doc string) bool {
		got = append(got, doc)
		return true
	})
	if err != nil || stop {
		t.Fatalf("stop = %v, err = %v", stop, err)
	}
	if want := []string{"a\nb", long, "c"}; !slices.Equal(got, want) {
		t.Errorf("got %d documents starting %.20q, want %d", len(got), got, len(want))
	}
}
