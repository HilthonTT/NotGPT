package data

import (
	"context"
	"os"
	"time"
)

// Source describes a pretraining corpus.
type Source struct {
	Name        string
	Description string
	License     string
	Approx      string
	Fetch       func(ctx context.Context, ws Workspace, opt FetchOptions) error
}

// FetchOptions tune a fetch.
type FetchOptions struct {
	MaxBytes int64    // stop after this much text (0 = no limit)
	Dirs     []string // folders to read (local), or to read as well (gocode)
	Exts     []string // file extensions to read (local), such as ".md"
	Log      func(format string, args ...any)
}

func (o FetchOptions) logf(format string, args ...any) {
	if o.Log != nil {
		o.Log(format, args...)
	}
}

// full reports whether w holds MaxBytes of text.
func (o FetchOptions) full(w *RawWriter) bool {
	return o.MaxBytes > 0 && w.Bytes >= o.MaxBytes
}

// download fetches url into path, logging its progress every few seconds.
func (o FetchOptions) download(ctx context.Context, url, path string) error {
	o.logf("downloading %s", url)
	var last time.Time
	return Download(ctx, url, path, func(done, total int64) {
		if time.Since(last) >= 5*time.Second || done == total {
			o.logf("  %s / %s", humanBytes(done), humanBytes(total))
			last = time.Now()
		}
	})
}

// Sources are the corpora the CLI knows. All of them are fetched or read with the standard library.
var Sources = []Source{
	{
		Name:        "gocode",
		Description: "Go source code from this machine: GOROOT/src (the standard library), plus any --dir such as the module cache.",
		License:     "BSD-3-Clause (Go) / per-module licenses",
		Approx:      "~150 MB of Go",
		Fetch:       fetchGoCode,
	},
	{
		Name:        "tinystories",
		Description: "TinyStories v2: short simple-English stories designed for training tiny language models.",
		License:     "CDLA-Sharing-1.0",
		Approx:      "2.2 GB download",
		Fetch:       fetchTinyStories,
	},
	{
		Name:        "gutenberg",
		Description: "A curated list of public-domain books from Project Gutenberg (polite, rate-limited).",
		License:     "Public domain (US)",
		Approx:      "~40 MB",
		Fetch:       fetchGutenberg,
	},
	{
		Name:        "simplewiki",
		Description: "Simple English Wikipedia, parsed from the official XML dump with crude wikitext cleanup.",
		License:     "CC BY-SA 4.0",
		Approx:      "~330 MB download, ~200 MB text",
		Fetch:       fetchSimpleWiki,
	},
	{
		Name:        "local",
		Description: "Any folders you point at with --dir (notes, docs, your own code), added to what is there.",
		License:     "yours",
		Approx:      "varies",
		Fetch:       fetchLocal,
	},
}

// FindSource returns a source by name.
func FindSource(name string) (Source, bool) {
	for _, s := range Sources {
		if s.Name == name {
			return s, true
		}
	}
	return Source{}, false
}

// writeSource passes fill a writer for raw/<name>, emptied first when replace is set, then closes
// it and logs how many docs (counted in unit) it holds. A failed close is an error too: it is the
// last flush.
func writeSource(ws Workspace, opt FetchOptions, name, unit string, replace bool, fill func(w *RawWriter) error) error {
	dir := ws.Raw(name)
	if replace {
		if err := os.RemoveAll(dir); err != nil {
			return err
		}
	}
	w, err := NewRawWriter(dir)
	if err != nil {
		return err
	}
	err = fill(w)
	if cerr := w.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	opt.logf("%s: %d %s, %s", name, w.Docs, unit, humanBytes(w.Bytes))
	return nil
}
