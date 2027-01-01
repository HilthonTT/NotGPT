package data

import (
	"slices"
	"strings"
	"testing"
)

func TestChunkParagraphs(t *testing.T) {
	text := "one\nwrapped\n\n\n  two  \n\n" + strings.Repeat("x", 30) + "\n\nthree"
	got := chunkParagraphs(text, 20)
	want := []string{"one wrapped\n\ntwo\n\n", strings.Repeat("x", 30) + "\n\n", "three\n\n"}
	if !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestGutenbergBody(t *testing.T) {
	text := "header\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\nbody\r\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nlicense"
	if got := strings.TrimSpace(gutenbergBody(text)); got != "body" {
		t.Fatalf("got %q, want %q", got, "body")
	}
}
