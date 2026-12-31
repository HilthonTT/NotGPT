package gpt

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"notgpt/model/tensor"
)

var (
	// ErrContextFull is returned when tokens do not fit in the session's MaxSeqLen positions.
	ErrContextFull = errors.New("context window is full")
	// ErrNoTokens is returned when there is no token to compute logits for.
	ErrNoTokens = errors.New("no tokens to feed")
)

// Session runs the model one token at a time, for generation. It caches the attention keys and
// values of earlier tokens, so each new token costs one position's work instead of a full
// Forward over the sequence.
//
// A Session is not safe for concurrent use, but many sessions can share one model. The cache is
// only valid for the weights it was computed with: call Reset after changing them.
type Session struct {
	model  *Model
	tokens []int32   // the cached tokens; the next one goes at position len(tokens)
	layers []kvCache // one per transformer layer

	// Scratch buffers for the token being processed, reused by every step.
	hidden     []float32 // (C), the residual stream
	normed     []float32 // (C), the output of the latest layer norm
	qkv        []float32 // (3C), the token's query, key and value, side by side
	attnOut    []float32 // (C), attention output before the projection
	attnScores []float32 // (MaxSeqLen), one head's scores, then its softmax weights
	fc         []float32 // (4C), the MLP's hidden layer
	projected  []float32 // (C), a block's output, about to be added to hidden
	logits     []float32 // (VocabSize)
}

// kvCache holds one layer's keys and values, a row per position. Only the first Session.Len()
// rows are meaningful.
type kvCache struct {
	keys, values []float32 // (MaxSeqLen, C)
}

// NewSession creates an empty inference session.
func (m *Model) NewSession() *Session {
	c := m.Config
	C, T := c.Channels, c.MaxSeqLen
	s := &Session{
		model:      m,
		tokens:     make([]int32, 0, T),
		layers:     make([]kvCache, c.NumLayers),
		hidden:     make([]float32, C),
		normed:     make([]float32, C),
		qkv:        make([]float32, 3*C),
		attnOut:    make([]float32, C),
		attnScores: make([]float32, T),
		fc:         make([]float32, 4*C),
		projected:  make([]float32, C),
		logits:     make([]float32, c.VocabSize),
	}
	for l := range s.layers {
		s.layers[l] = kvCache{keys: make([]float32, T*C), values: make([]float32, T*C)}
	}
	return s
}

// Tokens returns a copy of the tokens currently in the cache.
func (s *Session) Tokens() []int32 { return slices.Clone(s.tokens) }

// Len is the number of cached positions.
func (s *Session) Len() int { return len(s.tokens) }

// Remaining is the number of tokens that can still be fed before the context window is full.
func (s *Session) Remaining() int { return s.model.Config.MaxSeqLen - len(s.tokens) }

// Truncate drops the cached positions from n on, so a shared prefix can be reused. It does
// nothing when n is at least Len; a negative n counts as 0.
func (s *Session) Truncate(n int) {
	// The rows of the dropped positions stay in the caches until later tokens overwrite them.
	if n < len(s.tokens) {
		s.tokens = s.tokens[:max(n, 0)]
	}
}

// Reset empties the cache, keeping its memory for the next sequence.
func (s *Session) Reset() { s.Truncate(0) }

// CommonPrefix is the number of leading tokens that are already in the cache.
func (s *Session) CommonPrefix(tokens []int32) int {
	n := min(len(tokens), len(s.tokens))
	for i := range n {
		if tokens[i] != s.tokens[i] {
			return i
		}
	}
	return n
}

// Feed appends tokens to the cache and returns the logits after the last one. The slice is
// overwritten by the next call that feeds tokens. On error the session is unchanged.
func (s *Session) Feed(tokens ...int32) ([]float32, error) {
	if err := s.checkTokens(tokens, s.Remaining()); err != nil {
		return nil, err
	}
	for _, token := range tokens {
		s.step(token)
	}
	// Only the last token's logits are wanted, so the costly output projection runs once.
	s.computeLogits()
	return s.logits, nil
}

// SetTokens makes the cache hold exactly tokens and returns the logits after the last one, like
// Feed on an empty session. It only computes what follows the prefix shared with the cached
// tokens, which makes it cheap to continue a conversation. On error the session is unchanged.
func (s *Session) SetTokens(tokens []int32) ([]float32, error) {
	if err := s.checkTokens(tokens, s.model.Config.MaxSeqLen); err != nil {
		return nil, err
	}
	// The cache holds no logits, so the last token is always fed again, even if it is cached.
	reused := min(s.CommonPrefix(tokens), len(tokens)-1)
	s.Truncate(reused)
	return s.Feed(tokens[reused:]...)
}

// checkTokens reports whether tokens can be fed when there is room for that many positions.
// Checking everything up front means a rejected call never leaves the cache half updated.
func (s *Session) checkTokens(tokens []int32, room int) error {
	if len(tokens) == 0 {
		return ErrNoTokens
	}
	if len(tokens) > room {
		return ErrContextFull
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= s.model.Config.VocabSize {
			return fmt.Errorf("token id %d out of range", token)
		}
	}
	return nil
}

// step runs one token through every layer and appends it to the cache, leaving the last layer's
// output in s.hidden. The token must be valid and the cache must have room for it.
//
// This is Forward for a single row, with the same pre-norm blocks.
func (s *Session) step(token int32) {
	C := s.model.Config.Channels
	p := &s.model.Params
	pos := len(s.tokens)

	embeddingForward(s.hidden, []int32{token}, p.TokenEmb, p.PosEmb[pos*C:], 1, 1, C)
	for l := range s.layers {
		w := p.layer(l, len(s.layers))
		s.attentionBlock(w, s.layers[l], pos)
		s.mlpBlock(w)
	}
	s.tokens = append(s.tokens, token)
}

// attentionBlock computes hidden += attention(layerNorm(hidden)) for the token at position pos,
// storing its key and value in cache.
func (s *Session) attentionBlock(w layerParams, cache kvCache, pos int) {
	C, NH := s.model.Config.Channels, s.model.Config.NumHeads

	layerNormForward(s.normed, nil, nil, s.hidden, w.ln1Gain, w.ln1Bias, 1, C)
	matvec(s.qkv, w.qkvWeight, w.qkvBias, s.normed)
	// Store the key and value first: the token also attends to itself.
	copy(cache.keys[pos*C:(pos+1)*C], s.qkv[C:2*C])
	copy(cache.values[pos*C:(pos+1)*C], s.qkv[2*C:3*C])
	for h := range NH {
		s.attendHead(cache, h, pos)
	}
	matvec(s.projected, w.attnProjWeight, w.attnProjBias, s.attnOut)
	tensor.Axpy(1, s.projected, s.hidden)
}

// attendHead writes head h's slice of attnOut: the average of the cached values at positions
// 0..pos, weighted by softmax(q·k / sqrt(hs)). No causal mask is needed, because later
// positions are not in the cache yet.
func (s *Session) attendHead(cache kvCache, h, pos int) {
	C := s.model.Config.Channels
	hs := C / s.model.Config.NumHeads // head size: the channels each head works on
	scale := float32(1 / math.Sqrt(float64(hs)))
	headStart, headEnd := h*hs, (h+1)*hs
	query := s.qkv[headStart:headEnd]
	weights := s.attnScores[:pos+1]

	for t := range weights {
		key := cache.keys[t*C+headStart : t*C+headEnd]
		weights[t] = tensor.Dot(query, key) * scale
	}
	softmaxInPlace(weights)

	out := s.attnOut[headStart:headEnd]
	clear(out)
	for t, weight := range weights {
		value := cache.values[t*C+headStart : t*C+headEnd]
		tensor.Axpy(weight, value, out)
	}
}

// mlpBlock computes hidden += mlp(layerNorm(hidden)).
func (s *Session) mlpBlock(w layerParams) {
	layerNormForward(s.normed, nil, nil, s.hidden, w.ln2Gain, w.ln2Bias, 1, len(s.hidden))
	matvec(s.fc, w.fcWeight, w.fcBias, s.normed)
	geluForward(s.fc, s.fc) // element by element, so it can run in place
	matvec(s.projected, w.fcProjWeight, w.fcProjBias, s.fc)
	tensor.Axpy(1, s.projected, s.hidden)
}

// computeLogits turns the last step's hidden state into next-token logits.
func (s *Session) computeLogits() {
	p := &s.model.Params
	layerNormForward(s.normed, nil, nil, s.hidden, p.LNFGain, p.LNFBias, 1, len(s.hidden))
	// The output projection reuses the token embeddings (tied weights), with no bias.
	matvec(s.logits, p.TokenEmb, nil, s.normed)
}

// softmaxInPlace replaces scores, which must not be empty, with their softmax.
func softmaxInPlace(scores []float32) {
	// Subtracting the max score keeps exp from overflowing.
	maxScore := slices.Max(scores)
	var sum float32
	for i, score := range scores {
		e := float32(math.Exp(float64(score - maxScore)))
		scores[i] = e
		sum += e
	}
	invSum := 1 / sum
	for i := range scores {
		scores[i] *= invSum
	}
}

// matvec computes output = weight · input + bias for a single row. matmulForward gives the same
// result but only runs rows in parallel; with one row, the output channels are split instead.
//
// Shapes:
//   - input: (inChannels)
//   - weight: (outChannels, inChannels)
//   - bias: (outChannels), or nil for no bias
//   - output: (outChannels)
func matvec(output, weight, bias, input []float32) {
	inChannels := len(input)
	tensor.For(len(output), 128, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			sum := tensor.Dot(input, weight[o*inChannels:(o+1)*inChannels])
			if bias != nil {
				sum += bias[o]
			}
			output[o] = sum
		}
	})
}
