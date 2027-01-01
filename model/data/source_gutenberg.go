package data

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// gutenbergIDs is a small, varied list of well-known public-domain books.
var gutenbergIDs = []int{
	1342, 11, 84, 1661, 2701, 98, 1952, 74, 76, 345, 1080, 2542, 5200, 174, 43, 1400, 219, 120,
	16, 55, 35, 36, 41, 46, 1260, 768, 158, 161, 205, 1232, 2591, 3207, 4300, 6130, 996, 2600,
	244, 863, 1184, 21, 730, 1998, 30254, 12, 160, 113, 514, 271, 236, 1727,
}

var (
	gutStart = regexp.MustCompile(`(?im)^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*$`)
	gutEnd   = regexp.MustCompile(`(?im)^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*$`)
)

// gutenbergDelay is the pause after each request: Gutenberg asks automated clients to go slowly.
const gutenbergDelay = 2 * time.Second

func fetchGutenberg(ctx context.Context, ws Workspace, opt FetchOptions) error {
	return writeSource(ws, opt, "gutenberg", "chunks", true, func(w *RawWriter) error {
		for i, id := range gutenbergIDs {
			if opt.full(w) {
				break
			}
			dst := filepath.Join(ws.Downloads(), "gutenberg", fmt.Sprintf("pg%d.txt", id))
			if _, err := os.Stat(dst); err != nil {
				url := fmt.Sprintf("https://www.gutenberg.org/cache/epub/%d/pg%d.txt", id, id)
				opt.logf("[%d/%d] %s", i+1, len(gutenbergIDs), url)
				err := Download(ctx, url, dst, nil)
				// Wait after failures too, or a string of them would hammer the server.
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-time.After(gutenbergDelay):
				}
				if err != nil {
					opt.logf("  skipped: %v", err)
					continue
				}
			}
			b, err := os.ReadFile(dst)
			if err != nil {
				opt.logf("  skipped: %v", err)
				continue
			}
			// Books are long: split into ~8 KB documents on paragraph boundaries.
			for _, chunk := range chunkParagraphs(gutenbergBody(string(b)), 8000) {
				if err := w.Write(chunk); err != nil {
					return err
				}
				if opt.full(w) {
					break
				}
			}
		}
		return nil
	})
}

// gutenbergBody returns the book between the Project Gutenberg header and footer, with Unix line
// endings.
func gutenbergBody(text string) string {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	if m := gutStart.FindStringIndex(text); m != nil {
		text = text[m[1]:]
	}
	if m := gutEnd.FindStringIndex(text); m != nil {
		text = text[:m[0]]
	}
	return text
}

// chunkParagraphs joins the paragraphs of text into chunks of about size bytes. A paragraph is
// never split, so one longer than size makes a chunk of its own. Each paragraph is unwrapped onto
// one line, since Gutenberg hard-wraps at ~70 columns.
func chunkParagraphs(text string, size int) []string {
	var out []string
	var cur strings.Builder
	for p := range strings.SplitSeq(text, "\n\n") {
		p = strings.Join(strings.Fields(p), " ")
		if p == "" {
			continue
		}
		if cur.Len() > 0 && cur.Len()+len(p) > size {
			out = append(out, cur.String())
			cur.Reset()
		}
		cur.WriteString(p)
		cur.WriteString("\n\n")
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}
