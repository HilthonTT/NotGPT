package tokenizer

import (
	"strings"
	"unicode/utf8"
)

// replacement stands in for bytes that are not valid UTF-8 when decoding.
const replacement = string(utf8.RuneError)

// Decode turns token IDs back into text. Unknown IDs are skipped, and bytes that are not valid
// UTF-8 (such as a multi-byte character cut off at the end) become U+FFFD.
func (t *Tokenizer) Decode(ids []int32) string {
	var text []byte
	for _, id := range ids {
		text = append(text, t.TokenBytes(id)...)
	}
	return strings.ToValidUTF8(string(text), replacement)
}

// StreamDecoder turns token IDs into text one at a time, for streaming generated text. A
// character can span several tokens, so the bytes of an incomplete character are held back
// until the rest arrives.
type StreamDecoder struct {
	tok     *Tokenizer
	pending []byte // the bytes of an incomplete character
}

// NewStreamDecoder returns a stream decoder for t.
func (t *Tokenizer) NewStreamDecoder() *StreamDecoder { return &StreamDecoder{tok: t} }

// Push adds a token and returns the text that is now complete, which may be empty.
func (d *StreamDecoder) Push(id int32) string {
	d.pending = append(d.pending, d.tok.TokenBytes(id)...)
	complete := completeLen(d.pending)
	text := strings.ToValidUTF8(string(d.pending[:complete]), replacement)
	// Move the held-back bytes to the front, so the buffer does not keep growing.
	d.pending = d.pending[:copy(d.pending, d.pending[complete:])]
	return text
}

// completeLen returns how many bytes at the start of b can be decoded now: everything up to the
// end of the last valid character. The bytes after it are held back, either because they start
// a character that is not complete yet or because they are invalid. Invalid bytes wait for the
// next valid character so that a run of them becomes a single U+FFFD, as it does in Decode, even
// when it spans several tokens.
func completeLen(b []byte) int {
	complete := 0
	for i := 0; i < len(b) && utf8.FullRune(b[i:]); {
		r, size := utf8.DecodeRune(b[i:])
		i += size
		if r != utf8.RuneError || size > 1 {
			complete = i
		}
	}
	return complete
}

// Flush returns the bytes still held back, with an incomplete character or invalid bytes as
// U+FFFD, and leaves the decoder empty. Call it when the stream ends.
func (d *StreamDecoder) Flush() string {
	text := strings.ToValidUTF8(string(d.pending), replacement)
	d.Reset()
	return text
}

// Reset drops the held-back bytes, so the decoder can start a new stream.
func (d *StreamDecoder) Reset() { d.pending = d.pending[:0] }
