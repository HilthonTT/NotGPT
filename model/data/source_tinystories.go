package data

import (
	"context"
	"os"
	"path/filepath"
)

var tinyStoriesFiles = []string{"TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"}

const tinyStoriesBase = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"

func fetchTinyStories(ctx context.Context, ws Workspace, opt FetchOptions) error {
	// Download everything before touching raw/tinystories, so a failed download keeps the old text.
	var paths []string
	for _, name := range tinyStoriesFiles {
		dst := filepath.Join(ws.Downloads(), name)
		if err := opt.download(ctx, tinyStoriesBase+name, dst); err != nil {
			return err
		}
		paths = append(paths, dst)
	}
	return writeSource(ws, opt, "tinystories", "stories", true, func(w *RawWriter) error {
		for _, path := range paths {
			if opt.full(w) {
				break
			}
			if err := copyDocs(ctx, path, w, opt); err != nil {
				return err
			}
		}
		return nil
	})
}

// copyDocs writes the documents of a file split by DocSeparator lines to w, until opt.full.
func copyDocs(ctx context.Context, path string, w *RawWriter, opt FetchOptions) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var werr error
	_, err = splitDocs(f, func(doc string) bool {
		if werr = ctx.Err(); werr != nil {
			return false
		}
		if werr = w.Write(doc); werr != nil {
			return false
		}
		return !opt.full(w)
	})
	if werr != nil {
		return werr
	}
	return err
}
