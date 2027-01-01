package gpt

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
)

// Checkpoint file layout (little endian):
//
//	magic   [8]byte  "NGPT0001"
//	hdrLen  uint32
//	header  JSON (CheckpointHeader)
//	weights float32 * NumParams
//
// The header embeds the tokenizer, so one .ngpt file is all the server needs to run a model.
// Optimizer state lives next to it in a ".opt" file:
//
//	magic   [8]byte  "NGPTOPT1"
//	step    uint64
//	m, v    float32 * NumParams each, AdamW's first and second moments

const (
	ckptMagic     = "NGPT0001"
	optMagic      = "NGPTOPT1"
	maxHeaderSize = 64 << 20
)

// CheckpointHeader is the JSON metadata stored at the front of a checkpoint.
type CheckpointHeader struct {
	Config    Config          `json:"config"`
	Step      int             `json:"step"`
	Stage     string          `json:"stage,omitempty"`
	Run       string          `json:"run,omitempty"`
	ValLoss   float32         `json:"val_loss,omitempty"`
	Tokenizer json.RawMessage `json:"tokenizer"`
	CreatedAt string          `json:"created_at,omitempty"`
}

// Save writes the weights and h to path atomically (temp file + rename). The model's Config and
// Step replace those in h.
func (m *Model) Save(path string, h CheckpointHeader) error {
	h.Config, h.Step = m.Config, m.Step
	hdr, err := json.Marshal(h)
	if err != nil {
		return err
	}
	if len(hdr) > maxHeaderSize {
		return fmt.Errorf("checkpoint header is %d bytes, more than the %d allowed", len(hdr), maxHeaderSize)
	}
	return atomicWrite(path, func(w io.Writer) error {
		if _, err := io.WriteString(w, ckptMagic); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, uint32(len(hdr))); err != nil {
			return err
		}
		if _, err := w.Write(hdr); err != nil {
			return err
		}
		return writeFloats(w, m.weights)
	})
}

// ReadHeader reads only the header of a checkpoint.
func ReadHeader(path string) (CheckpointHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return CheckpointHeader{}, err
	}
	defer f.Close()
	h, _, err := readHeader(bufio.NewReader(f))
	if err != nil {
		return h, fmt.Errorf("%s: %w", path, err)
	}
	return h, nil
}

// Load reads a checkpoint into a new model. The file must hold exactly the weights its header's
// config calls for.
func Load(path string) (*Model, CheckpointHeader, error) {
	f, size, err := openSized(path)
	if err != nil {
		return nil, CheckpointHeader{}, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)
	h, hdrLen, err := readHeader(r)
	if err != nil {
		return nil, h, fmt.Errorf("%s: %w", path, err)
	}
	if err := h.Config.Validate(); err != nil {
		return nil, h, fmt.Errorf("%s: %w", path, err)
	}
	if h.Step < 0 {
		return nil, h, fmt.Errorf("%s: negative step %d", path, h.Step)
	}
	// Check the size before allocating, so a corrupt header cannot ask for any amount of memory.
	n := h.Config.NumParams()
	if n <= 0 || int64(n) > size/4 || size-hdrLen != 4*int64(n) {
		return nil, h, fmt.Errorf("%s: %d bytes of weights, want %d for %d parameters", path, size-hdrLen, 4*int64(n), n)
	}
	weights := make([]float32, n)
	if err := readFloats(r, weights); err != nil {
		return nil, h, fmt.Errorf("%s: reading weights: %w", path, err)
	}
	m := &Model{Config: h.Config, Step: h.Step, weights: weights}
	m.Params = viewParams(weights, h.Config)
	return m, h, nil
}

// SaveOptimizer writes the AdamW state to path atomically. Before the first AdamW step there is
// none: it removes any file at path instead, so an older run's state is not loaded later.
func (m *Model) SaveOptimizer(path string) error {
	if m.firstMoment == nil {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	return atomicWrite(path, func(w io.Writer) error {
		if _, err := io.WriteString(w, optMagic); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, uint64(m.Step)); err != nil {
			return err
		}
		if err := writeFloats(w, m.firstMoment); err != nil {
			return err
		}
		return writeFloats(w, m.secondMoment)
	})
}

// LoadOptimizer restores AdamW state written by SaveOptimizer. The state must be for a model of
// this size and from the model's current step, as Save and SaveOptimizer write them together. On
// any error the model is left as it was.
func (m *Model) LoadOptimizer(path string) error {
	f, size, err := openSized(path)
	if err != nil {
		return err
	}
	defer f.Close()
	n := len(m.weights)
	if want := int64(len(optMagic)) + 8 + 8*int64(n); size != want {
		return fmt.Errorf("%s: %d bytes, want %d for %d parameters", path, size, want, n)
	}
	r := bufio.NewReaderSize(f, 1<<20)
	magic := make([]byte, len(optMagic))
	if _, err := io.ReadFull(r, magic); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if string(magic) != optMagic {
		return fmt.Errorf("%s: not an optimizer state file", path)
	}
	var step uint64
	if err := binary.Read(r, binary.LittleEndian, &step); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if step != uint64(m.Step) {
		return fmt.Errorf("%s: optimizer state is from step %d, the model from step %d", path, step, m.Step)
	}
	first, second := make([]float32, n), make([]float32, n)
	if err := readFloats(r, first); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := readFloats(r, second); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	m.firstMoment, m.secondMoment = first, second
	return nil
}

// readHeader reads the magic, length and JSON header, and returns how many bytes they took.
func readHeader(r io.Reader) (CheckpointHeader, int64, error) {
	var h CheckpointHeader
	magic := make([]byte, len(ckptMagic))
	if _, err := io.ReadFull(r, magic); err != nil || string(magic) != ckptMagic {
		return h, 0, errors.New("not a NotGPT checkpoint")
	}
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return h, 0, err
	}
	if n > maxHeaderSize {
		return h, 0, errors.New("checkpoint header too large")
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return h, 0, err
	}
	if err := json.Unmarshal(buf, &h); err != nil {
		return h, 0, fmt.Errorf("checkpoint header: %w", err)
	}
	return h, int64(len(ckptMagic)) + 4 + int64(n), nil
}

// openSized opens path and returns its size.
func openSized(path string) (*os.File, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	return f, fi.Size(), nil
}

// floatChunk is how many floats writeFloats and readFloats convert at a time, so they never need
// a byte copy of the whole slice.
const floatChunk = 1 << 16

// writeFloats writes s as little-endian float32s.
func writeFloats(w io.Writer, s []float32) error {
	buf := make([]byte, 0, 4*min(len(s), floatChunk))
	for len(s) > 0 {
		chunk := s[:min(len(s), floatChunk)]
		buf = buf[:0]
		for _, x := range chunk {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(x))
		}
		if _, err := w.Write(buf); err != nil {
			return err
		}
		s = s[len(chunk):]
	}
	return nil
}

// readFloats fills s with little-endian float32s from r.
func readFloats(r io.Reader, s []float32) error {
	buf := make([]byte, 4*min(len(s), floatChunk))
	for len(s) > 0 {
		chunk := s[:min(len(s), floatChunk)]
		b := buf[:4*len(chunk)]
		if _, err := io.ReadFull(r, b); err != nil {
			if errors.Is(err, io.EOF) {
				err = io.ErrUnexpectedEOF
			}
			return err
		}
		for i := range chunk {
			chunk[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		s = s[len(chunk):]
	}
	return nil
}

// atomicWrite writes path through fn so that a crash never leaves a half-written file there: it
// writes a temporary file in the same folder, syncs it to disk and renames it over path.
func atomicWrite(path string, fn func(io.Writer) error) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // fails harmlessly once renamed

	bw := bufio.NewWriterSize(tmp, 1<<20)
	err = fn(bw)
	if err == nil {
		err = bw.Flush()
	}
	if err == nil {
		err = tmp.Sync()
	}
	if err == nil {
		err = tmp.Chmod(0o644) // CreateTemp makes files only the owner can read
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}
