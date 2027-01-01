package data

import (
	"context"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
)

func fetchGoCode(ctx context.Context, ws Workspace, opt FetchOptions) error {
	roots := append([]string{filepath.Join(goroot(ctx), "src")}, opt.Dirs...)
	return writeSource(ws, opt, "gocode", "files", true, func(w *RawWriter) error {
		tests := 0
		for _, root := range roots {
			if opt.full(w) {
				break
			}
			opt.logf("collecting Go files under %s", root)
			err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				if err != nil {
					if path == root {
						return err
					}
					return nil // skip what cannot be read
				}
				if d.IsDir() {
					switch d.Name() {
					case "testdata", "vendor", ".git", "node_modules":
						return filepath.SkipDir
					}
					return nil
				}
				if !strings.HasSuffix(path, ".go") {
					return nil
				}
				if strings.HasSuffix(path, "_test.go") {
					tests++
					if tests%3 != 0 {
						return nil // keep a third of the tests: useful, but they are repetitive
					}
				}
				b, err := os.ReadFile(path)
				if err != nil || len(b) > 200<<10 || isGenerated(b) {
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

// goroot asks the go command where the toolchain lives, falling back to the build-time root.
func goroot(ctx context.Context) string {
	if out, err := exec.CommandContext(ctx, "go", "env", "GOROOT").Output(); err == nil {
		if s := strings.TrimSpace(string(out)); s != "" {
			return s
		}
	}
	return runtime.GOROOT() //nolint:staticcheck // fallback only
}

var (
	reGenerated = regexp.MustCompile(`(?m)^// Code generated .* DO NOT EDIT\.$`)
	rePackage   = regexp.MustCompile(`(?m)^package `)
)

// isGenerated reports whether b carries the standard "Code generated ... DO NOT EDIT." line before
// its package clause, however long the license header above it is.
func isGenerated(b []byte) bool {
	if m := rePackage.FindIndex(b); m != nil {
		b = b[:m[0]]
	}
	return reGenerated.Match(b)
}
