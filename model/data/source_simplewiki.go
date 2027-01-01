package data

import (
	"bufio"
	"compress/bzip2"
	"context"
	"encoding/xml"
	"errors"
	"io"
	"os"
	"path/filepath"
)

const simpleWikiURL = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"

// wikiPage is the part of a <page> element of a MediaWiki dump that fetchSimpleWiki uses.
type wikiPage struct {
	Title    string    `xml:"title"`
	NS       int       `xml:"ns"`
	Redirect *struct{} `xml:"redirect"`
	Text     string    `xml:"revision>text"`
}

func fetchSimpleWiki(ctx context.Context, ws Workspace, opt FetchOptions) error {
	dst := filepath.Join(ws.Downloads(), "simplewiki-latest-pages-articles.xml.bz2")
	if err := opt.download(ctx, simpleWikiURL, dst); err != nil {
		return err
	}
	f, err := os.Open(dst)
	if err != nil {
		return err
	}
	defer f.Close()

	return writeSource(ws, opt, "simplewiki", "articles", true, func(w *RawWriter) error {
		opt.logf("parsing the dump (this takes a few minutes)")
		dec := xml.NewDecoder(bzip2.NewReader(bufio.NewReaderSize(f, 1<<20)))
		for !opt.full(w) {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			tok, err := dec.Token()
			if errors.Is(err, io.EOF) {
				return nil
			}
			if err != nil {
				return err
			}
			se, ok := tok.(xml.StartElement)
			if !ok || se.Name.Local != "page" {
				continue
			}
			var p wikiPage
			if err := dec.DecodeElement(&p, &se); err != nil {
				return err
			}
			if p.NS != 0 || p.Redirect != nil {
				continue // only articles, not talk pages, templates or redirects
			}
			text := CleanWikitext(p.Text)
			if len(text) < 200 {
				continue
			}
			before := w.Docs
			if err := w.Write(p.Title + "\n\n" + text); err != nil {
				return err
			}
			if w.Docs != before && w.Docs%10000 == 0 {
				opt.logf("  %d articles, %s", w.Docs, humanBytes(w.Bytes))
			}
		}
		return nil
	})
}
