package data

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// ErrNoShards is returned by OpenLoader when a stage has no shards for the split.
var ErrNoShards = errors.New("no shards")

// Shard is one source's tokens held in memory.
type Shard struct {
	Name   string
	Tokens []uint16
	Mask   []uint8  // one entry per token, 1 where it is a target; nil when every token is
	Starts []uint64 // the token offset where each document starts
	Weight float64  // the share of windows drawn from this shard, relative to the others
}

// LoaderOptions choose what a Loader reads and how it draws windows.
type LoaderOptions struct {
	// Mix weights the sources by name, as ParseMix returns it. Empty weights each source by its
	// token count; otherwise only the sources it names are read.
	Mix map[string]float64
	// Aligned starts every window at a document start. Chat data uses it, so every window begins
	// with a whole conversation.
	Aligned bool
	// Pad is the input token used past the end of the data.
	Pad  int32
	Seed uint64
}

// Loader samples training windows from a weighted mix of shards.
type Loader struct {
	Shards  []*Shard
	cum     []float64 // cum[i] is the total weight of Shards[:i+1]
	rng     *rand.Rand
	aligned bool
	pad     int32
}

// maxRowTries is how often Next redraws a window that has nothing to learn before keeping it.
const maxRowTries = 10

// ParseMix parses "tinystories=0.5,gocode=0.3" into weights. An empty string gives an empty map,
// which means "weight by size".
func ParseMix(s string) (map[string]float64, error) {
	out := map[string]float64{}
	if strings.TrimSpace(s) == "" {
		return out, nil
	}
	for part := range strings.SplitSeq(s, ",") {
		name, value, ok := strings.Cut(part, "=")
		name, value = strings.TrimSpace(name), strings.TrimSpace(value)
		if !ok || name == "" {
			return nil, fmt.Errorf("bad mix entry %q (want name=weight)", part)
		}
		w, err := strconv.ParseFloat(value, 64)
		// Written so that NaN fails it too.
		if err != nil || !(w >= 0) || math.IsInf(w, 1) {
			return nil, fmt.Errorf("bad weight in %q (want a number >= 0)", part)
		}
		if _, dup := out[name]; dup {
			return nil, fmt.Errorf("%q appears twice in the mix", name)
		}
		out[name] = w
	}
	return out, nil
}

// OpenLoader loads the <source>.<split>.{bin,idx,mask} shards of a stage into memory. It returns
// an error wrapping ErrNoShards when the stage has none for split.
func OpenLoader(ws Workspace, stage, split string, opt LoaderOptions) (*Loader, error) {
	dir := ws.Shards(stage)
	files, err := listFiles(dir, "."+split+".bin")
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%w for %s in %s (run: notgpt-train data build --stage %s)", ErrNoShards, split, dir, stage)
	}
	if err := checkMixNames(opt.Mix, files, split); err != nil {
		return nil, err
	}

	l := &Loader{rng: newLoaderRand(opt.Seed), aligned: opt.Aligned, pad: opt.Pad}
	var total float64
	for _, f := range files {
		name := shardName(f, split)
		weight, inMix := opt.Mix[name]
		if len(opt.Mix) > 0 && (!inMix || weight == 0) {
			continue
		}
		s, err := readShard(strings.TrimSuffix(f, ".bin"), name)
		if err != nil {
			return nil, err
		}
		if len(s.Tokens) < 2 {
			continue // not even one input and target
		}
		if len(opt.Mix) == 0 {
			weight = float64(len(s.Tokens))
		}
		s.Weight = weight
		total += weight
		l.Shards = append(l.Shards, s)
		l.cum = append(l.cum, total)
	}
	if len(l.Shards) == 0 {
		return nil, fmt.Errorf("the mix selects no non-empty %s shards", split)
	}
	return l, nil
}

// shardName returns the source name of a "<source>.<split>.bin" path.
func shardName(path, split string) string {
	return strings.TrimSuffix(filepath.Base(path), "."+split+".bin")
}

// checkMixNames reports a mix entry that names no shard, which is most likely a typo.
func checkMixNames(mix map[string]float64, files []string, split string) error {
	for name := range mix {
		if !slices.ContainsFunc(files, func(f string) bool { return shardName(f, split) == name }) {
			return fmt.Errorf("the mix names %q, but there is no %s shard for it", name, split)
		}
	}
	return nil
}

// readShard loads the files of one shard and checks that they agree with each other.
func readShard(prefix, name string) (*Shard, error) {
	s := &Shard{Name: name}
	var err error
	if s.Tokens, err = readUint16s(prefix + ".bin"); err != nil {
		return nil, err
	}
	offsets, err := readUint64s(prefix + ".idx")
	if err != nil {
		return nil, err
	}
	// The index holds 0, then the end of every document, so the last entry is the token count.
	if len(offsets) == 0 || offsets[0] != 0 || offsets[len(offsets)-1] != uint64(len(s.Tokens)) ||
		!slices.IsSorted(offsets) {
		return nil, fmt.Errorf("%s.idx does not match %s.bin", prefix, prefix)
	}
	s.Starts = offsets[:len(offsets)-1]

	mask, err := os.ReadFile(prefix + ".mask")
	switch {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return nil, err
	case len(mask) != len(s.Tokens):
		return nil, fmt.Errorf("%s.mask has %d entries for %d tokens", prefix, len(mask), len(s.Tokens))
	default:
		s.Mask = mask
	}
	return s, nil
}

// Tokens reports the total token count across shards.
func (l *Loader) Tokens() int64 {
	var n int64
	for _, s := range l.Shards {
		n += int64(len(s.Tokens))
	}
	return n
}

// Reseed restarts the random windows, so the same windows can be drawn again (for evaluations
// that should compare like with like).
func (l *Loader) Reseed(seed uint64) { l.rng = newLoaderRand(seed) }

func newLoaderRand(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed*31+7)) }

// Next fills inputs and targets, B rows of T tokens each. Targets are -1 where there is nothing to
// learn: past the end of the data and, for masked (chat) data, everything that is not assistant
// output. A window with nothing to learn at all is redrawn a few times before it is kept.
func (l *Loader) Next(B, T int, inputs, targets []int32) {
	for b := range B {
		in, tg := inputs[b*T:(b+1)*T], targets[b*T:(b+1)*T]
		for range maxRowTries {
			s := l.pickShard()
			if l.fillRow(s, l.pickOffset(s, T), in, tg) {
				break
			}
		}
	}
}

// pickShard draws a shard with a chance proportional to its weight.
func (l *Loader) pickShard() *Shard {
	r := l.rng.Float64() * l.cum[len(l.cum)-1]
	i := sort.Search(len(l.cum), func(i int) bool { return l.cum[i] > r })
	return l.Shards[min(i, len(l.Shards)-1)] // the min guards against rounding at the very top
}

// pickOffset draws where a window of T inputs starts in s.
func (l *Loader) pickOffset(s *Shard, T int) int {
	switch {
	case l.aligned && len(s.Starts) > 0:
		return int(s.Starts[l.rng.IntN(len(s.Starts))])
	case len(s.Tokens) > T:
		// The last input is at off+T-1 and its target at off+T, which must be in the data.
		return l.rng.IntN(len(s.Tokens) - T)
	default:
		return 0 // the shard is shorter than a window: take all of it and pad
	}
}

// fillRow copies the window of s starting at off into in and tg, and reports whether any
// target is set.
func (l *Loader) fillRow(s *Shard, off int, in, tg []int32) bool {
	hasTarget := false
	for t := range in {
		i := off + t // the input position; its target is the next token
		in[t], tg[t] = l.pad, -1
		if i < len(s.Tokens) {
			in[t] = int32(s.Tokens[i])
		}
		if j := i + 1; j < len(s.Tokens) && (s.Mask == nil || s.Mask[j] != 0) {
			tg[t] = int32(s.Tokens[j])
			hasTarget = true
		}
	}
	return hasTarget
}

// readUint16s reads a file of little-endian uint16s. It streams the file, so the tokens, which can
// take gigabytes, are not held twice.
func readUint16s(path string) ([]uint16, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if fi.Size()%2 != 0 {
		return nil, fmt.Errorf("%s: %d bytes is not a whole number of uint16s", path, fi.Size())
	}
	out := make([]uint16, fi.Size()/2)
	buf := make([]byte, 1<<20)
	for n := 0; n < len(out); {
		b := buf[:min(len(buf), 2*(len(out)-n))]
		if _, err := io.ReadFull(f, b); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		for i := 0; i < len(b); i += 2 {
			out[n] = binary.LittleEndian.Uint16(b[i:])
			n++
		}
	}
	return out, nil
}

// readUint64s reads a file of little-endian uint64s.
func readUint64s(path string) ([]uint64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b)%8 != 0 {
		return nil, fmt.Errorf("%s: %d bytes is not a whole number of uint64s", path, len(b))
	}
	out := make([]uint64, len(b)/8)
	for i := range out {
		out[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return out, nil
}
