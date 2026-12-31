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
