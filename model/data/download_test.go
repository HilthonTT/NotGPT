package data

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func serveFile(t *testing.T, body []byte) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, "f.txt", time.Time{}, bytes.NewReader(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestDownloadResumes(t *testing.T) {
	body := bytes.Repeat([]byte("0123456789"), 1000)
	srv := serveFile(t, body)
	path := filepath.Join(t.TempDir(), "sub", "f.txt")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".part", body[:1234], 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Download(context.Background(), srv.URL, path, nil); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, body) {
		t.Fatalf("got %d bytes, want the %d of the file", len(got), len(body))
	}
}

func TestDownloadCompletePart(t *testing.T) {
	body := []byte("all of it")
	srv := serveFile(t, body)
	path := filepath.Join(t.TempDir(), "f.txt")
	if err := os.WriteFile(path+".part", body, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Download(context.Background(), srv.URL, path, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(path); !bytes.Equal(got, body) {
		t.Fatalf("got %q, want %q", got, body)
	}
}

func TestDownloadRemovesOversizedPart(t *testing.T) {
	srv := serveFile(t, []byte("short"))
	path := filepath.Join(t.TempDir(), "f.txt")
	if err := os.WriteFile(path+".part", []byte("longer than the file"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Download(context.Background(), srv.URL, path, nil); err == nil {
		t.Fatal("want an error for a part longer than the file")
	}
	if _, err := os.Stat(path); err == nil {
		t.Fatal("the bad part became the file")
	}
	if _, err := os.Stat(path + ".part"); err == nil {
		t.Fatal("the bad part was kept")
	}
}

func TestDownloadRejectsWrongRange(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 0-4/5")
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte("hello"))
	}))
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "f.txt")
	if err := os.WriteFile(path+".part", []byte("hel"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Download(context.Background(), srv.URL, path, nil); err == nil {
		t.Fatal("want an error for a range that does not start where the part ends")
	}
}
