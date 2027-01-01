package data

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"os"
	"path/filepath"

	"notgpt/model/chatfmt"
	"notgpt/model/tokenizer"
)

// SFTExample is one line of raw/sft/*.jsonl.
type SFTExample struct {
	Messages []chatfmt.Message `json:"messages"`
}

// sftFiles lists the conversation files.
func sftFiles(ws Workspace) ([]string, error) {
	return listFiles(ws.Raw("sft"), ".jsonl")
}

// sftExamples yields every conversation in files. It stops after the first error.
func sftExamples(files []string) iter.Seq2[SFTExample, error] {
	return func(yield func(SFTExample, error) bool) {
		for _, path := range files {
			if !yieldExamples(path, yield) {
				return
			}
		}
	}
}

// yieldExamples yields the conversations of one file and reports whether to go on to the next.
func yieldExamples(path string, yield func(SFTExample, error) bool) bool {
	f, err := os.Open(path)
	if err != nil {
		yield(SFTExample{}, err)
		return false
	}
	defer f.Close()
	dec := json.NewDecoder(bufio.NewReaderSize(f, 1<<20))
	for {
		var ex SFTExample
		if err := dec.Decode(&ex); err == io.EOF {
			return true
		} else if err != nil {
			yield(SFTExample{}, fmt.Errorf("%s: %w", path, err))
			return false
		}
		if !yield(ex, nil) {
			return false
		}
	}
}

// BuildSFT renders raw/sft/*.jsonl conversations into shards/sft/sft.{train,val}.* with loss masks.
func BuildSFT(ws Workspace, tok *tokenizer.Tokenizer, maxLen int, logf func(string, ...any)) (meta ShardMeta, err error) {
	meta = ShardMeta{Source: "sft", Stage: "sft", TokenizerHash: tok.Hash(), HasMask: true}
	enc, err := chatfmt.NewEncoder(tok)
	if err != nil {
		return meta, err
	}
	files, err := sftFiles(ws)
	if err != nil {
		return meta, err
	}
	if len(files) == 0 {
		return meta, fmt.Errorf("no conversations in %s (run: notgpt-train data synth)", ws.Raw("sft"))
	}
	prefix := filepath.Join(ws.Shards("sft"), "sft")
	// The writers replace the old shards, so the old metadata must go first: if this build
	// fails, ListShards must not describe the half-written files with the previous counts.
	if err := os.Remove(prefix + ".json"); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return meta, err
	}
	train, err := newShardWriter(prefix+".train", true)
	if err != nil {
		return meta, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, train.discard())
		}
	}()
	val, err := newShardWriter(prefix+".val", true)
	if err != nil {
		return meta, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, val.discard())
		}
	}()
	var n, skipped int64
	for ex, err := range sftExamples(files) {
		if err != nil {
			return meta, err
		}
		ids, mask, err := enc.Render(ex.Messages)
		if err != nil {
			return meta, fmt.Errorf("conversation %d: %w", n+skipped, err)
		}
		if maxLen > 0 && len(ids) > maxLen {
			skipped++ // would be cut mid-answer; the model would learn to stop early
			continue
		}
		// The first conversation of every ValEvery goes to validation, so that even a few
		// conversations get a validation set, which training needs.
		w := train
		if n%ValEvery == 0 {
			w = val
		}
		if err := w.add(ids, mask); err != nil {
			return meta, err
		}
		n++
	}
	if n == 0 {
		// Empty shards would only fail later, in the loader, with a vaguer message.
		return meta, fmt.Errorf("no conversations left to build from (%d longer than %d tokens)", skipped, maxLen)
	}
	if logf != nil && skipped > 0 {
		logf("  skipped %d conversations longer than %d tokens", skipped, maxLen)
	}
	if err := train.close(); err != nil {
		return meta, err
	}
	if err := val.close(); err != nil {
		return meta, err
	}
	meta.TrainTokens, meta.ValTokens, meta.Docs = train.n, val.n, n
	return meta, writeMeta(prefix+".json", meta)
}

// SampleSFT passes the text of chat conversations (contents and tool-call JSON) to fn, for
// tokenizer training. It stops after the conversation that reaches maxBytes bytes.
func SampleSFT(ws Workspace, maxBytes int64, fn func(text string)) error {
	var got int64
	sample := func(text string) {
		fn(text)
		got += int64(len(text))
	}
	if maxBytes <= 0 {
		return nil
	}
	files, err := sftFiles(ws)
	if err != nil {
		return err
	}
	for ex, err := range sftExamples(files) {
		if err != nil {
			return err
		}
		for _, m := range ex.Messages {
			sample(m.Content)
			for _, c := range m.ToolCalls {
				sample(chatfmt.CallJSON(c.Name, c.Arguments))
			}
		}
		if got >= maxBytes {
			break
		}
	}
	return nil
}
