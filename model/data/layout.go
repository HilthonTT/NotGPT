// Package data gets text onto disk and turns it into token shards the trainer can sample from.
//
// Workspace layout (default ./workspace):
//
//	raw/<source>/*.txt          documents separated by DocSeparator
//	raw/sft/*.jsonl             chat conversations for supervised fine-tuning
//	downloads/                  original archives (kept so re-runs don't re-download)
//	tokenizer.json              the trained BPE tokenizer
//	shards/<stage>/<source>.{train,val}.{bin,idx[,mask]}
//	shards/<stage>/<source>.json metadata of the shard set (ShardMeta)
//	runs/<run>/                 training runs (checkpoints, status.json, metrics.jsonl)
//	models/                     exported .ngpt models the server loads
package data

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"notgpt/model/chatfmt"
)

// DocSeparator separates documents inside raw text files.
const DocSeparator = "\n" + chatfmt.EndOfText + "\n"

// Workspace resolves paths inside a workspace directory.
type Workspace struct{ Root string }

func (w Workspace) Raw(source string) string { return filepath.Join(w.Root, "raw", source) }
func (w Workspace) Downloads() string        { return filepath.Join(w.Root, "downloads") }
func (w Workspace) Tokenizer() string        { return filepath.Join(w.Root, "tokenizer.json") }
func (w Workspace) Shards(stage string) string {
	return filepath.Join(w.Root, "shards", stage)
}
func (w Workspace) Runs() string           { return filepath.Join(w.Root, "runs") }
func (w Workspace) Run(name string) string { return filepath.Join(w.Root, "runs", name) }
func (w Workspace) Models() string         { return filepath.Join(w.Root, "models") }

// RawSources lists the pretraining sources that have raw text (every raw/ subfolder but sft).
func (w Workspace) RawSources() []string {
	entries, _ := os.ReadDir(filepath.Join(w.Root, "raw"))
	var out []string
	for _, e := range entries {
		if e.IsDir() && e.Name() != "sft" {
			out = append(out, e.Name())
		}
	}
	return out // ReadDir sorts by name
}

// listFiles returns the files in dir whose names end in suffix, sorted by name. A missing dir has
// none. It reads the folder rather than calling filepath.Glob, which would take glob characters in
// dir, as in "data[1]", for a pattern and quietly find nothing.
func listFiles(dir, suffix string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), suffix) {
			out = append(out, filepath.Join(dir, e.Name()))
		}
	}
	return out, nil // ReadDir sorts by name
}

// RawWriter appends documents to raw/<source>/part-NNN.txt, starting a new part every 256 MB.
type RawWriter struct {
	Docs  int   // documents written
	Bytes int64 // their total size, without separators

	dir  string
	part int      // the number to try for the next part
	f    *os.File // the current part, nil when none is open
	w    *bufio.Writer
	size int64 // bytes written to the current part
}

// partSize is the size no part grows past, unless a single document is bigger.
const partSize = 256 << 20

// NewRawWriter starts writing after any parts already present (so sources can be appended to).
func NewRawWriter(dir string) (*RawWriter, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	parts, _ := filepath.Glob(filepath.Join(dir, "part-*.txt"))
	return &RawWriter{dir: dir, part: len(parts)}, nil
}

// Write adds one document, without surrounding whitespace or separators. Empty ones are skipped.
func (r *RawWriter) Write(doc string) error {
	// Removing one separator can join the text around it into another, as in
	// "<|endof<|endoftext|>text|>", so repeat until none is left.
	for strings.Contains(doc, chatfmt.EndOfText) {
		doc = strings.ReplaceAll(doc, chatfmt.EndOfText, "")
	}
	doc = strings.TrimSpace(doc)
	if doc == "" {
		return nil
	}
	// Start a new part when this document would take the current one past partSize. A document
	// bigger than that still goes in, alone in its part, since documents are never split.
	if r.f == nil || r.size > 0 && r.size+int64(len(doc)+len(DocSeparator)) > partSize {
		if err := r.rotate(); err != nil {
			return err
		}
	}
	n, err := r.w.WriteString(doc + DocSeparator)
	r.size += int64(n)
	if err != nil {
		return err
	}
	r.Bytes += int64(len(doc))
	r.Docs++
	return nil
}

// rotate closes the current part and opens the next one.
func (r *RawWriter) rotate() error {
	if err := r.Close(); err != nil {
		return err
	}
	for {
		path := filepath.Join(r.dir, fmt.Sprintf("part-%03d.txt", r.part))
		r.part++
		// O_EXCL never overwrites a part: when some were deleted, the numbering has gaps and the
		// next number can be taken.
		f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if errors.Is(err, fs.ErrExist) {
			continue
		}
		if err != nil {
			return err
		}
		r.f, r.w, r.size = f, bufio.NewWriterSize(f, 1<<20), 0
		return nil
	}
}

// Close flushes and closes the current part. A later Write starts a new one.
func (r *RawWriter) Close() error {
	if r.f == nil {
		return nil
	}
	err := errors.Join(r.w.Flush(), r.f.Close())
	r.f = nil
	return err
}

// ReadDocs streams every document under dir (all *.txt files, sorted) to fn. Returning false stops.
func ReadDocs(dir string, fn func(doc string) bool) error {
	files, err := listFiles(dir, ".txt")
	if err != nil {
		return err
	}
	for _, path := range files {
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		stop, err := splitDocs(f, fn)
		f.Close()
		if err != nil || stop {
			return err
		}
	}
	return nil
}

// splitDocs streams the documents in r to fn. stop reports whether fn returned false.
func splitDocs(r io.Reader, fn func(string) bool) (stop bool, err error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var doc strings.Builder
	flush := func() bool {
		s := strings.TrimSpace(doc.String())
		doc.Reset()
		if s == "" {
			return true
		}
		return fn(s)
	}
	for {
		// Unlike bufio.Scanner, ReadString has no line length limit: a document that is one huge
		// line must not make the whole source unreadable.
		line, err := br.ReadString('\n')
		if err != nil && err != io.EOF {
			return false, err
		}
		line = strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r")
		if strings.TrimSpace(line) == chatfmt.EndOfText {
			if !flush() {
				return true, nil
			}
		} else {
			doc.WriteString(line) // a last, empty line adds a newline that flush trims
			doc.WriteByte('\n')
		}
		if err == io.EOF {
			return !flush(), nil
		}
	}
}
