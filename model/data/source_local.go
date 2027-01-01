package data

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

var defaultLocalExts = []string{
	".md", ".txt", ".go", ".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml", ".sh", ".rs", ".c", ".h", ".java",
}

// fetchLocal adds the files under opt.Dirs to what raw/local already holds, so folders can be
// added one run at a time.
func fetchLocal(ctx context.Context, ws Workspace, opt FetchOptions) error {
	if len(opt.Dirs) == 0 {
		return errors.New("local needs at least one --dir")
	}
	exts := normalizeExts(opt.Exts)
	if len(exts) == 0 {
		exts = defaultLocalExts
	}
	return writeSource(ws, opt, "local", "files", false, func(w *RawWriter) error {
		for _, root := range opt.Dirs {
			if opt.full(w) {
				break
			}
			err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				if err != nil {
					if path == root {
						return err // a --dir that does not exist is a mistake worth reporting
					}
					return nil
				}
				if d.IsDir() {
					// Skip hidden folders inside the tree, but never the root itself: it may be
					// "..", or a hidden folder the user asked for.
					if n := d.Name(); path != root && (strings.HasPrefix(n, ".") || n == "node_modules" || n == "vendor") {
						return filepath.SkipDir
					}
					return nil
				}
				if !slices.Contains(exts, strings.ToLower(filepath.Ext(path))) {
					return nil
				}
				b, err := os.ReadFile(path)
				if err != nil || len(b) > 500<<10 {
					return nil
				}
				rel, _ := filepath.Rel(root, path)
				if err := w.Write("// file: " + filepath.ToSlash(rel) + "\n" + string(b)); err != nil {
					return err
				}
				if opt.full(w) {
					return fs.SkipAll
				}
				return nil
			})
			if err != nil {
				return err
			}
		}
		return nil
	})
}

// normalizeExts lowercases extensions and gives them a leading dot, so "MD" matches like ".md".
func normalizeExts(exts []string) []string {
	var out []string
	for _, e := range exts {
		e = strings.ToLower(strings.TrimSpace(e))
		if e == "" {
			continue
		}
		if !strings.HasPrefix(e, ".") {
			e = "." + e
		}
		out = append(out, e)
	}
	return out
}
