package data

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// ValEvery sends one document in every ValEvery to the validation set.
const ValEvery = 100

// shardWriter writes one half (train or val) of a shard set. All numbers are little-endian:
//
//	<prefix>.bin   the token IDs of all documents back to back, uint16 each
//	<prefix>.idx   uint64 token offsets: 0, then the end of each document, so document i is
//	               tokens idx[i]..idx[i+1]
//	<prefix>.mask  one byte per token, 1 where it is a training target (only with hasMask)
type shardWriter struct {
	n              int64 // tokens written
	bin, idx, mask *shardFile
	buf            []byte // scratch for encoding token IDs
}

// newShardWriter creates the files, replacing existing ones, and their folder if needed.
func newShardWriter(prefix string, hasMask bool) (*shardWriter, error) {
	if err := os.MkdirAll(filepath.Dir(prefix), 0o755); err != nil {
		return nil, err
	}
	w := &shardWriter{}
	var binErr, idxErr, maskErr error
	w.bin, binErr = createShardFile(prefix + ".bin")
	w.idx, idxErr = createShardFile(prefix + ".idx")
	if hasMask {
		w.mask, maskErr = createShardFile(prefix + ".mask")
	}
	err := errors.Join(binErr, idxErr, maskErr)
	if err == nil {
		err = w.writeOffset()
	}
	if err != nil {
		return nil, errors.Join(err, w.discard())
	}
	return w, nil
}

// add appends one document. mask must have an entry per token, or be nil without hasMask.
func (w *shardWriter) add(ids []int32, mask []uint8) error {
	wantMask := 0
	if w.mask != nil {
		wantMask = len(ids)
	}
	if len(mask) != wantMask {
		return fmt.Errorf("got %d mask entries, want %d", len(mask), wantMask)
	}
	w.buf = w.buf[:0]
	for _, id := range ids {
		if id < 0 || id > math.MaxUint16 {
			return fmt.Errorf("token id %d does not fit in a uint16", id)
		}
		w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(id))
	}
	if _, err := w.bin.Write(w.buf); err != nil {
		return err
	}
	if w.mask != nil {
		if _, err := w.mask.Write(mask); err != nil {
			return err
		}
	}
	w.n += int64(len(ids))
	return w.writeOffset()
}

// writeOffset appends the current token count to the index.
func (w *shardWriter) writeOffset() error {
	_, err := w.idx.Write(binary.LittleEndian.AppendUint64(nil, uint64(w.n)))
	return err
}

// close flushes and closes the files. Calling it again does nothing.
func (w *shardWriter) close() error {
	return errors.Join(w.bin.close(), w.idx.close(), w.mask.close())
}

// discard closes and deletes the files, for a build that failed: the loader reads every shard
// file it finds, with or without metadata, so half-written ones must not stay behind.
func (w *shardWriter) discard() error {
	err := w.close()
	for _, s := range []*shardFile{w.bin, w.idx, w.mask} {
		if s != nil {
			err = errors.Join(err, os.Remove(s.path))
		}
	}
	return err
}

// shardFile is a buffered output file.
type shardFile struct {
	*bufio.Writer
	f    *os.File // nil once closed
	path string
}

func createShardFile(path string) (*shardFile, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &shardFile{bufio.NewWriterSize(f, 1<<20), f, path}, nil
}

// close does nothing for a file that was never opened or is already closed.
func (s *shardFile) close() error {
	if s == nil || s.f == nil {
		return nil
	}
	err := errors.Join(s.Flush(), s.f.Close())
	s.f = nil
	return err
}
