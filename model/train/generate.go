package train

import (
	"fmt"
	"math"
	"strings"

	"notgpt/model/chatfmt"
	"notgpt/model/gpt"
	"notgpt/model/tokenizer"
)

// Generate continues prompt for up to n tokens, stopping at <|end|> or <|endoftext|>, or when the
// context window is full. A prompt that leaves too little room for n tokens loses its oldest ones;
// see fitPrompt. On error it returns the text generated so far.
func Generate(m *gpt.Model, tok *tokenizer.Tokenizer, prompt []int32, n int, s *gpt.Sampler) (string, error) {
	sess := m.NewSession()
	logits, err := sess.Feed(fitPrompt(prompt, n, m.Config.MaxSeqLen)...)
	if err != nil {
		return "", err
	}

	// SpecialID gives -1 for a token the tokenizer lacks, which is never sampled.
	end, endOfText := tok.SpecialID(chatfmt.End), tok.SpecialID(chatfmt.EndOfText)
	dec := tok.NewStreamDecoder()
	var out strings.Builder
	for i := range n {
		next := s.Sample(logits, sess.Tokens())
		if next == end || next == endOfText {
			break
		}
		out.WriteString(dec.Push(next))
		// The last token is not fed: nothing would use its logits.
		if i == n-1 || sess.Remaining() == 0 {
			break
		}
		if logits, err = sess.Feed(next); err != nil {
			break
		}
	}
	out.WriteString(dec.Flush())
	return out.String(), err
}

// fitPrompt returns the end of prompt that leaves room to generate n tokens in a context window
// of maxSeqLen. However large n is, it keeps up to half a window of prompt.
func fitPrompt(prompt []int32, n, maxSeqLen int) []int32 {
	// The last generated token is never fed, so n tokens take up n-1 positions.
	reserved := min(max(n-1, 0), maxSeqLen/2)
	keep := maxSeqLen - reserved
	return prompt[max(len(prompt)-keep, 0):]
}

// FormatDuration renders seconds as "3d4h" (from 48 hours on), "2h05m", "4m10s" or "12s", rounded
// down. It gives "-" for a duration that is not positive or not finite.
func FormatDuration(sec float64) string {
	if !(sec > 0) || math.IsInf(sec, 0) { // the negated comparison also catches NaN
		return "-"
	}

	// Whole seconds rather than a time.Duration, which overflows after 292 years.
	const minute, hour, day = 60, 60 * 60, 24 * 60 * 60
	total := int64(min(sec, 1<<62))
	switch {
	case total >= 2*day:
		return fmt.Sprintf("%dd%dh", total/day, total%day/hour)
	case total >= hour:
		return fmt.Sprintf("%dh%02dm", total/hour, total%hour/minute)
	case total >= minute:
		return fmt.Sprintf("%dm%02ds", total/minute, total%minute)
	}
	return fmt.Sprintf("%ds", total)
}
