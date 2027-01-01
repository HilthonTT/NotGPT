package data

import (
	"testing"
)

func TestCleanWikitext(t *testing.T) {
	in := "__NOTOC__\n{{Infobox|a={{b}}}}'''Go''' is a [[programming language|language]]&nbsp;&amp; more.<ref>cite</ref>\n" +
		"[[file:Go.png|thumb|A [[gopher]]]]\n== History ==\n* [[Rob Pike]]\n*{{cite}}\n[[Category:Languages]]"
	want := "Go is a language\u00a0& more.\n\nHistory\n\n- Rob Pike"
	if got := CleanWikitext(in); got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}
