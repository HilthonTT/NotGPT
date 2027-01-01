package tokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
)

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

// MarshalJSON encodes the merges and special tokens. Empty lists are written as [] whether they
// are nil or not, so that Hash depends only on the vocabulary.
func (t *Tokenizer) MarshalJSON() ([]byte, error) {
	merges, special := t.merges, t.special
	if merges == nil {
		merges = [][2]int32{}
	}
	if special == nil {
		special = []string{}
	}
	return json.Marshal(tokenizerJSON{merges, special})
}

// FromJSON decodes a tokenizer written by MarshalJSON.
func FromJSON(data []byte) (*Tokenizer, error) {
	// Merges are decoded as plain slices first: decoding into [2]int32 would silently pad a
	// short merge with zeros and drop the extra tokens of a long one.
	var raw struct {
		Merges  [][]int32 `json:"merges"`
		Special []string  `json:"special"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	merges := make([][2]int32, len(raw.Merges))
	for i, pair := range raw.Merges {
		if len(pair) != 2 {
			return nil, fmt.Errorf("merge %d has %d tokens, want 2", i, len(pair))
		}
		merges[i] = [2]int32(pair)
	}
	return New(merges, raw.Special)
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

// Save writes the tokenizer as JSON. It writes a temporary file, syncs it to disk and renames it,
// so a crash never leaves a half-written or empty file at path.
func (t *Tokenizer) Save(path string) error {
	data, err := t.MarshalJSON()
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := writeSynced(tmp, data); err != nil {
		os.Remove(tmp) // it may have been created before the failure
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

// writeSynced writes data to path and waits until it is on disk. Without the sync, a power loss
// soon after the rename in Save can leave an empty file.
func writeSynced(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}
