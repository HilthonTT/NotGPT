package data

import (
	"encoding/json"
	"fmt"
	"os"
)

// ShardMeta describes one built shard set (<source>.train / <source>.val).
type ShardMeta struct {
	Source        string `json:"source"`
	Stage         string `json:"stage"`
	TrainTokens   int64  `json:"train_tokens"`
	ValTokens     int64  `json:"val_tokens"`
	Docs          int64  `json:"docs"`
	TokenizerHash string `json:"tokenizer_hash"`
	HasMask       bool   `json:"has_mask"`
}

// writeMeta saves m as JSON, where ListShards finds it.
func writeMeta(path string, m ShardMeta) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// ListShards returns the metadata of every shard set of a stage.
func ListShards(ws Workspace, stage string) ([]ShardMeta, error) {
	files, err := listFiles(ws.Shards(stage), ".json")
	if err != nil {
		return nil, err
	}
	var out []ShardMeta
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		var m ShardMeta
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		out = append(out, m)
	}
	return out, nil
}

// SampleText passes documents from each raw source to fn, for tokenizer training. It moves on to
// the next source after the document that reaches maxBytesPer bytes. A limit of 0 or less samples
// nothing, as in SampleSFT.
func SampleText(ws Workspace, sources []string, maxBytesPer int64, fn func(source, text string)) error {
	if maxBytesPer <= 0 {
		return nil
	}
	for _, s := range sources {
		var got int64
		err := ReadDocs(ws.Raw(s), func(doc string) bool {
			fn(s, doc)
			got += int64(len(doc))
			return got < maxBytesPer
		})
		if err != nil {
			return err
		}
	}
	return nil
}
