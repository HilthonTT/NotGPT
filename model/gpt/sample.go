package gpt

import (
	"cmp"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
)

// Sampler picks the next token from a model's logits. The settings can be changed between
// calls. The zero value always picks the most likely token.
//
// The filters run in this order: repetition penalty, top-k, temperature, top-p.
//
// A Sampler is not safe for concurrent use.
type Sampler struct {
	// Temperature divides the logits: below 1 favors likely tokens, above 1 evens out the
	// odds. 0 is greedy, always picking the most likely token.
	Temperature float32
	// TopK keeps only the K most likely tokens. 0 turns it off.
	TopK int
	// TopP keeps the smallest set of most likely tokens whose probabilities add up to at least
	// P. 0 or 1 turns it off.
	TopP float32
	// RepetitionPenalty above 1 makes the tokens in the last RepetitionWindow tokens of the
	// history less likely. 0 or 1 turns it off.
	RepetitionPenalty float32
	RepetitionWindow  int
	// Rand is the source of randomness. When nil, the global generator is used.
	Rand *rand.Rand

	// Scratch buffers, reused by every call.
	adjusted   []float32 // (vocabSize), the logits after the repetition penalty
	candidates []int32   // token IDs, most likely first
	weights    []float64 // unnormalized probabilities of the leading candidates
}

// NewSampler returns a sampler with settings that suit general text. The same seed gives the
// same choices.
func NewSampler(seed uint64) *Sampler {
	s := &Sampler{
		Temperature:       0.8,
		TopK:              40,
		TopP:              0.95,
		RepetitionPenalty: 1.1,
		RepetitionWindow:  64,
	}
	s.Reseed(seed)
	return s
}

// NewGreedySampler returns a sampler that always picks the most likely token, with no
// repetition penalty.
func NewGreedySampler() *Sampler { return &Sampler{} }

// Reseed restarts the random generator, so a generation can be repeated.
func (s *Sampler) Reseed(seed uint64) { s.Rand = rand.New(rand.NewPCG(seed, seed+1)) }

// Validate reports whether the settings are usable, for settings that come from a user. The
// conditions are written so that NaN fails them.
func (s *Sampler) Validate() error {
	switch {
	case !(s.Temperature >= 0) || math.IsInf(float64(s.Temperature), 0):
		return errors.New("temperature must be a finite number, 0 or more")
	case s.TopK < 0:
		return errors.New("top_k must be 0 or more")
	case !(s.TopP >= 0 && s.TopP <= 1):
		return errors.New("top_p must be in 0..1")
	case s.RepetitionPenalty != 0 && !(s.RepetitionPenalty >= 1) || math.IsInf(float64(s.RepetitionPenalty), 0):
		return errors.New("repetition_penalty must be 0 (off) or a finite number, 1 or more")
	case s.RepetitionWindow < 0:
		return errors.New("repetition_window must be 0 or more")
	}
	return nil
}

// Sample returns the ID of the next token. logits holds one value per vocabulary entry and must
// not be empty; a logit of -Inf rules its token out. history is the text so far, used only for
// the repetition penalty. Neither slice is modified.
func (s *Sampler) Sample(logits []float32, history []int32) int32 {
	adjusted := s.adjustLogits(logits, history)
	best := argmax(adjusted)
	// With an infinite top logit the softmax would divide Inf by Inf, so take the best token.
	if s.Temperature <= 0 || math.IsInf(float64(adjusted[best]), 0) {
		return best
	}
	candidates := s.topCandidates(adjusted)
	weights := s.candidateWeights(adjusted, candidates)
	return candidates[s.pick(s.applyTopP(weights))]
}

// adjustLogits returns a copy of logits with the repetition penalty applied and every NaN
// replaced by -Inf, since NaN would break the comparisons that follow.
func (s *Sampler) adjustLogits(logits []float32, history []int32) []float32 {
	s.adjusted = append(s.adjusted[:0], logits...)
	if s.RepetitionPenalty > 1 {
		window := min(max(s.RepetitionWindow, 0), len(history))
		for _, token := range history[len(history)-window:] {
			if token < 0 || int(token) >= len(logits) {
				continue // not in this vocabulary, so there is nothing to penalize
			}
			// Starting from the original logit applies the penalty once per token, however
			// often it occurs. Otherwise common tokens such as spaces would be ruled out.
			s.adjusted[token] = penalize(logits[token], s.RepetitionPenalty)
		}
	}
	for i, v := range s.adjusted {
		if v != v { // only NaN differs from itself
			s.adjusted[i] = float32(math.Inf(-1))
		}
	}
	return s.adjusted
}

// penalize lowers a logit. Dividing would raise a negative one, so those are multiplied.
func penalize(logit, penalty float32) float32 {
	if logit > 0 {
		return logit / penalty
	}
	return logit * penalty
}

// argmax returns the index of the largest value, the first one on a tie.
func argmax(values []float32) int32 {
	best := 0
	for i, v := range values {
		if v > values[best] {
			best = i
		}
	}
	return int32(best)
}

// topCandidates returns the TopK most likely token IDs (all of them when TopK is off), most
// likely first.
func (s *Sampler) topCandidates(logits []float32) []int32 {
	s.candidates = s.candidates[:0]
	for id := range logits {
		s.candidates = append(s.candidates, int32(id))
	}
	slices.SortFunc(s.candidates, func(a, b int32) int {
		// Ties go to the lower ID, so the order is always the same.
		return cmp.Or(cmp.Compare(logits[b], logits[a]), cmp.Compare(a, b))
	})
	if s.TopK > 0 && s.TopK < len(s.candidates) {
		return s.candidates[:s.TopK]
	}
	return s.candidates
}

// candidateWeights returns exp(logit / Temperature) for each candidate, scaled so the first
// weight is 1. Candidates are sorted, so it stops at the first ruled-out token or weight of 0:
// tokens that are ruled out never get a weight.
func (s *Sampler) candidateWeights(logits []float32, candidates []int32) []float64 {
	s.weights = s.weights[:0]
	// Subtracting the max logit keeps exp from overflowing.
	maxLogit := float64(logits[candidates[0]])
	for _, id := range candidates {
		logit := float64(logits[id])
		// A -Inf logit is checked directly because with an infinite Temperature its weight
		// would be NaN (-Inf / Inf), not 0.
		if math.IsInf(logit, -1) {
			break
		}
		weight := math.Exp((logit - maxLogit) / float64(s.Temperature))
		if weight == 0 {
			break
		}
		s.weights = append(s.weights, weight)
	}
	return s.weights
}

// applyTopP returns the shortest prefix of weights that holds at least TopP of their total. At
// least one weight is always kept.
func (s *Sampler) applyTopP(weights []float64) []float64 {
	if s.TopP <= 0 || s.TopP >= 1 {
		return weights
	}
	threshold := float64(s.TopP) * sum(weights)
	var cumulative float64
	for i, weight := range weights {
		cumulative += weight
		if cumulative >= threshold {
			return weights[:i+1]
		}
	}
	return weights
}

// pick returns a random index into weights, each with a chance proportional to its weight.
func (s *Sampler) pick(weights []float64) int {
	// Choose a point in [0, total) and find the weight whose interval contains it.
	point := s.randFloat() * sum(weights)
	for i, weight := range weights {
		if point < weight {
			return i
		}
		point -= weight
	}
	return len(weights) - 1 // rounding can leave point just past the end
}

// randFloat returns a random number in [0, 1).
func (s *Sampler) randFloat() float64 {
	if s.Rand == nil {
		return rand.Float64()
	}
	return s.Rand.Float64()
}

// sum adds up values.
func sum(values []float64) float64 {
	var total float64
	for _, v := range values {
		total += v
	}
	return total
}
