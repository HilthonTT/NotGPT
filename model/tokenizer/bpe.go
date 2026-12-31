// Package tokenizer is a byte-level BPE tokenizer, trained from scratch on the corpus.
//
// Token IDs come in three ranges: 0..255 are the raw bytes, then one ID per learned merge in
// the order they were learned, then the special tokens (such as <|endoftext|>).
package tokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

// numByteTokens is the number of single-byte tokens, which come first.
const numByteTokens = 256

// The chunk cache. Short chunks (mostly words) repeat often, so their tokens are kept. The cache
// is emptied when it holds too many, to bound its memory.
const (
	maxCachedChunkLen = 64 // bytes
	maxCacheEntries   = 2_000_000
)

// replacement stands in for bytes that are not valid UTF-8 when decoding.
const replacement = string(utf8.RuneError)

// Tokenizer encodes text to token IDs and back. It is safe for concurrent use.
type Tokenizer struct {
	merges     [][2]int32 // merge i joins two tokens into token numByteTokens+i
	special    []string   // the special tokens, in ID order
	tokenBytes [][]byte   // the bytes each token stands for, indexed by ID

	mergeRank  map[[2]int32]int32 // the index of each merge; lower ranks are applied first
	specialIDs map[string]int32

	cache        sync.Map // chunk (string) -> its tokens ([]int32), never modified once stored
	cacheEntries atomic.Int64
}

// New builds a tokenizer from its merges, in the order they were learned, and its special
// tokens. Each merge may only use tokens that exist before it: bytes and earlier merges.
func New(merges [][2]int32, special []string) (*Tokenizer, error) {
	t := &Tokenizer{
		merges:     slices.Clone(merges),
		special:    slices.Clone(special),
		tokenBytes: make([][]byte, 0, numByteTokens+len(merges)+len(special)),
		mergeRank:  make(map[[2]int32]int32, len(merges)),
		specialIDs: make(map[string]int32, len(special)),
	}
	for b := range numByteTokens {
		t.tokenBytes = append(t.tokenBytes, []byte{byte(b)})
	}
	for i, pair := range merges {
		for _, id := range pair {
			if id < 0 || int(id) >= len(t.tokenBytes) {
				return nil, fmt.Errorf("merge %d uses token %d, which does not exist yet", i, id)
			}
		}
		if _, ok := t.mergeRank[pair]; ok {
			return nil, fmt.Errorf("merge %d repeats an earlier merge", i)
		}
		t.mergeRank[pair] = int32(i)
		t.tokenBytes = append(t.tokenBytes, slices.Concat(t.tokenBytes[pair[0]], t.tokenBytes[pair[1]]))
	}
	for _, s := range special {
		if s == "" {
			return nil, errors.New("special tokens must not be empty")
		}
		if _, ok := t.specialIDs[s]; ok {
			return nil, fmt.Errorf("special token %q is listed twice", s)
		}
		t.specialIDs[s] = int32(len(t.tokenBytes))
		t.tokenBytes = append(t.tokenBytes, []byte(s))
	}
	return t, nil
}

// VocabSize is the number of distinct token IDs.
func (t *Tokenizer) VocabSize() int { return len(t.tokenBytes) }

// NumMerges is the number of learned merges.
func (t *Tokenizer) NumMerges() int { return len(t.merges) }

// Merges returns a copy of the merges, in the order they are applied.
func (t *Tokenizer) Merges() [][2]int32 { return slices.Clone(t.merges) }

// SpecialTokens returns a copy of the special tokens, in ID order.
func (t *Tokenizer) SpecialTokens() []string { return slices.Clone(t.special) }

// SpecialID returns the ID of a special token, or -1 if there is no such special token.
func (t *Tokenizer) SpecialID(s string) int32 {
	if id, ok := t.specialIDs[s]; ok {
		return id
	}
	return -1
}

// IsSpecial reports whether id is a special token.
func (t *Tokenizer) IsSpecial(id int32) bool {
	return int(id) >= numByteTokens+len(t.merges) && int(id) < len(t.tokenBytes)
}

// TokenBytes returns the bytes a token stands for, or nil for an unknown ID. The slice must not
// be modified.
func (t *Tokenizer) TokenBytes(id int32) []byte {
	if id < 0 || int(id) >= len(t.tokenBytes) {
		return nil
	}
	return t.tokenBytes[id]
}

// Encode turns plain text into token IDs. Special-token strings in the text are encoded as
// ordinary text, so user input can never inject control tokens.
func (t *Tokenizer) Encode(text string) []int32 { return t.appendEncoded(nil, text) }

// CountTokens returns len(Encode(text)) without building the result.
func (t *Tokenizer) CountTokens(text string) int {
	n := 0
	for chunk := range Split(text) {
		n += len(t.encodeChunk(chunk))
	}
	return n
}

// EncodeWithSpecial is Encode, but turns special-token strings into their special tokens. Use it
// only for trusted text, such as pretraining documents separated by <|endoftext|>. When two
// special tokens start at the same place, the longer one wins.
func (t *Tokenizer) EncodeWithSpecial(text string) []int32 {
	// next[i] is where special token i next occurs at or after pos, or -1 if it does not.
	// Searching again only once pos passes it keeps the work linear in the text length.
	next := make([]int, len(t.special))
	for i, s := range t.special {
		next[i] = indexFrom(text, s, 0)
	}
	var ids []int32
	pos := 0
	for {
		found := -1 // the special token that occurs first
		for i, at := range next {
			if at < 0 {
				continue
			}
			if found < 0 || at < next[found] || at == next[found] && len(t.special[i]) > len(t.special[found]) {
				found = i
			}
		}
		if found < 0 {
			return t.appendEncoded(ids, text[pos:])
		}
		start, special := next[found], t.special[found]
		ids = t.appendEncoded(ids, text[pos:start])
		ids = append(ids, t.specialIDs[special])
		pos = start + len(special)
		for i, at := range next {
			if at >= 0 && at < pos {
				next[i] = indexFrom(text, t.special[i], pos)
			}
		}
	}
}

// indexFrom returns the index of the first s in text at or after from, or -1.
func indexFrom(text, s string, from int) int {
	i := strings.Index(text[from:], s)
	if i < 0 {
		return -1
	}
	return from + i
}

// appendEncoded appends the tokens of plain text to ids.
func (t *Tokenizer) appendEncoded(ids []int32, text string) []int32 {
	for chunk := range Split(text) {
		ids = append(ids, t.encodeChunk(chunk)...)
	}
	return ids
}

// encodeChunk returns the tokens of one chunk from Split. The slice may be shared with the
// cache, so callers must not modify it.
func (t *Tokenizer) encodeChunk(chunk string) []int32 {
	if cached, ok := t.cache.Load(chunk); ok {
		return cached.([]int32)
	}
	ids := t.applyMerges(chunk)
	if len(chunk) <= maxCachedChunkLen {
		// Clone the key: chunk points into the caller's text, which the cache would otherwise
		// keep alive, however large it is.
		if _, loaded := t.cache.LoadOrStore(strings.Clone(chunk), ids); !loaded {
			if t.cacheEntries.Add(1) > maxCacheEntries {
				t.cache.Clear()
				t.cacheEntries.Store(0)
			}
		}
	}
	return ids
}

// applyMerges encodes a chunk: it starts from one token per byte, then repeatedly applies the
// earliest-learned merge that matches anywhere, until none does.
func (t *Tokenizer) applyMerges(chunk string) []int32 {
	ids := make([]int32, len(chunk))
	for i := range len(chunk) {
		ids[i] = int32(chunk[i])
	}
	for len(ids) > 1 {
		pos, rank := t.firstMerge(ids)
		if pos < 0 {
			break
		}
		pair := [2]int32{ids[pos], ids[pos+1]}
		ids = replacePair(ids, pair, numByteTokens+rank)
	}
	return ids
}

// firstMerge finds the adjacent pair in ids with the lowest merge rank. It returns the pair's
// position and rank, or -1 for the position when no pair can be merged.
func (t *Tokenizer) firstMerge(ids []int32) (pos int, rank int32) {
	pos, rank = -1, math.MaxInt32
	for i := range len(ids) - 1 {
		if r, ok := t.mergeRank[[2]int32{ids[i], ids[i+1]}]; ok && r < rank {
			pos, rank = i, r
		}
	}
	return pos, rank
}

// replacePair replaces every occurrence of pair in ids with merged, scanning left to right, and
// returns the shortened slice. It works in place.
func replacePair(ids []int32, pair [2]int32, merged int32) []int32 {
	out := ids[:0]
	for i := 0; i < len(ids); i++ {
		if i+1 < len(ids) && ids[i] == pair[0] && ids[i+1] == pair[1] {
			out = append(out, merged)
			i++ // the pair's second token is consumed too
		} else {
			out = append(out, ids[i])
		}
	}
	return out
}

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
	// Stop before a character that is not complete yet. An invalid byte counts as complete:
	// FullRune reports it as a one-byte character, which becomes U+FFFD.
	complete := 0
	for complete < len(d.pending) && utf8.FullRune(d.pending[complete:]) {
		_, size := utf8.DecodeRune(d.pending[complete:])
		complete += size
	}
	text := strings.ToValidUTF8(string(d.pending[:complete]), replacement)
	// Move the held-back bytes to the front, so the buffer does not keep growing.
	d.pending = d.pending[:copy(d.pending, d.pending[complete:])]
	return text
}

// Flush returns the bytes still held back, with any incomplete character as U+FFFD, and
// leaves the decoder empty. Call it when the stream ends.
func (d *StreamDecoder) Flush() string {
	text := strings.ToValidUTF8(string(d.pending), replacement)
	d.Reset()
	return text
}

// Reset drops the held-back bytes, so the decoder can start a new stream.
func (d *StreamDecoder) Reset() { d.pending = d.pending[:0] }

// Hash identifies the tokenizer by its merges and special tokens. Token shards record it, so
// data encoded with a different vocabulary is caught.
func (t *Tokenizer) Hash() string {
	data, err := t.MarshalJSON()
	if err != nil {
		panic(err) // the fields are slices of ints and strings, which always marshal
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:8])
}

// tokenizerJSON is the file format: everything else is rebuilt from these.
type tokenizerJSON struct {
	Merges  [][2]int32 `json:"merges"`
	Special []string   `json:"special"`
}

// MarshalJSON encodes the merges and special tokens.
func (t *Tokenizer) MarshalJSON() ([]byte, error) {
	return json.Marshal(tokenizerJSON{t.merges, t.special})
}

// FromJSON decodes a tokenizer written by MarshalJSON.
func FromJSON(data []byte) (*Tokenizer, error) {
	var raw tokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	return New(raw.Merges, raw.Special)
}

// Load reads a tokenizer file written by Save.
func Load(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := FromJSON(data)
	if err != nil {
		return nil, fmt.Errorf("tokenizer %s: %w", path, err)
	}
	return t, nil
}

// Save writes the tokenizer as JSON. It writes a temporary file first and renames it, so a crash
// never leaves a half-written file at path.
func (t *Tokenizer) Save(path string) error {
	data, err := t.MarshalJSON()
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}
