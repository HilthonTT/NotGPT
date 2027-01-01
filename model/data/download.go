package data

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// UserAgent identifies the fetcher to the sites it downloads from.
const UserAgent = "NotGPT-data/0.1 (hobby language model trained from scratch)"

// httpClient has no overall timeout, since downloads take minutes, but gives up on a server that
// never answers. The context cancels a stalled body.
var httpClient = &http.Client{Transport: &http.Transport{
	Proxy:                 http.ProxyFromEnvironment,
	TLSHandshakeTimeout:   30 * time.Second,
	ResponseHeaderTimeout: 60 * time.Second,
}}

// Download fetches url into path, resuming a partial download (path + ".part") when the server
// supports ranges. A path that already exists is taken as complete. progress, if not nil, is
// called now and then with the bytes done and the total, or -1 when it is unknown.
func Download(ctx context.Context, url, path string, progress func(done, total int64)) error {
	if fi, err := os.Stat(path); err == nil && fi.Size() > 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}

	part := path + ".part"
	var have int64
	if fi, err := os.Stat(part); err == nil {
		have = fi.Size()
	}

	resp, err := get(ctx, url, have)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	flags := os.O_CREATE | os.O_WRONLY
	switch resp.StatusCode {
	case http.StatusOK: // no range support, or nothing to resume: start over
		have = 0
		flags |= os.O_TRUNC
	case http.StatusPartialContent:
		if start := rangeStart(resp.Header.Get("Content-Range")); start != have {
			return fmt.Errorf("GET %s: asked for bytes from %d, got them from %d", url, have, start)
		}
		flags |= os.O_APPEND
	case http.StatusRequestedRangeNotSatisfiable:
		// The part is complete only when it is exactly as long as the file. Otherwise it is bad:
		// remove it so the next try starts over.
		if rangeTotal(resp.Header.Get("Content-Range")) == have {
			return os.Rename(part, path)
		}
		os.Remove(part)
		return fmt.Errorf("GET %s: %s for a partial download of %d bytes, removed it", url, resp.Status, have)
	default:
		return fmt.Errorf("GET %s: %s", url, resp.Status)
	}

	total := int64(-1)
	if resp.ContentLength >= 0 {
		total = have + resp.ContentLength
	}

	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}
	pw := &progressWriter{w: f, done: have, total: total, fn: progress}
	_, err = io.CopyBuffer(pw, resp.Body, make([]byte, 1<<20))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return fmt.Errorf("GET %s: %w", url, err)
	}
	if progress != nil {
		progress(pw.done, total)
	}
	return os.Rename(part, path)
}

// get sends a GET request, asking for the bytes from offset on when it is not 0.
func get(ctx context.Context, url string, offset int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", UserAgent)
	if offset > 0 {
		req.Header.Set("Range", "bytes="+strconv.FormatInt(offset, 10)+"-")
	}
	return httpClient.Do(req)
}

// rangeStart returns the first byte of a "bytes first-last/total" Content-Range, or -1.
func rangeStart(cr string) int64 {
	spec, ok := strings.CutPrefix(cr, "bytes ")
	if !ok {
		return -1
	}
	first, _, ok := strings.Cut(spec, "-")
	if !ok {
		return -1
	}
	n, err := strconv.ParseInt(first, 10, 64)
	if err != nil {
		return -1
	}
	return n
}

// rangeTotal returns the total of a "bytes .../total" Content-Range, or -1.
func rangeTotal(cr string) int64 {
	_, total, ok := strings.Cut(cr, "/")
	if !ok || !strings.HasPrefix(cr, "bytes ") {
		return -1
	}
	n, err := strconv.ParseInt(total, 10, 64)
	if err != nil {
		return -1
	}
	return n
}

// progressWriter counts the bytes written through it and reports them at most twice a second.
type progressWriter struct {
	w           io.Writer
	done, total int64
	fn          func(done, total int64)
	last        time.Time
}

func (p *progressWriter) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.done += int64(n)
	if p.fn != nil && time.Since(p.last) > 500*time.Millisecond {
		p.fn(p.done, p.total)
		p.last = time.Now()
	}
	return n, err
}

// FetchString GETs a small text resource, failing rather than cutting off one over 64 MB.
func FetchString(ctx context.Context, url string) (string, error) {
	resp, err := get(ctx, url, 0)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	const limit = 64 << 20
	b, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err == nil && len(b) > limit {
		err = fmt.Errorf("GET %s: larger than %s", url, humanBytes(limit))
	}
	return string(b), err
}

// humanBytes formats n with a binary unit, such as "1.5 MiB", or "?" when it is negative.
func humanBytes(n int64) string {
	if n < 0 {
		return "?"
	}

	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}

	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}

	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}
