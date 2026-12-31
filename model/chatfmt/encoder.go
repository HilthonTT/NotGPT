package chatfmt

import (
	"fmt"

	"notgpt/model/tokenizer"
)

// truncationNote marks a tool result that was cut to MaxToolResultBytes.
const truncationNote = "\n...[truncated]"

// Encoder renders conversations to token IDs. It is safe for concurrent use.
type Encoder struct {
	tok        *tokenizer.Tokenizer
	specialIDs map[string]int32
}

// NewEncoder returns an encoder for tok, which must have every special token.
func NewEncoder(tok *tokenizer.Tokenizer) (*Encoder, error) {
	e := &Encoder{tok: tok, specialIDs: make(map[string]int32, len(specialTokens))}
	for _, s := range specialTokens {
		id := tok.SpecialID(s)
		if id < 0 {
			return nil, fmt.Errorf("the tokenizer is missing the special token %s", s)
		}
		e.specialIDs[s] = id
	}
	return e, nil
}

// Tokenizer returns the tokenizer the encoder uses.
func (e *Encoder) Tokenizer() *tokenizer.Tokenizer { return e.tok }

// ID returns the ID of a special token, or -1 if s is not one.
func (e *Encoder) ID(s string) int32 {
	if id, ok := e.specialIDs[s]; ok {
		return id
	}
	return -1
}

// IsStop reports whether generation should stop at token id: the end of the assistant's
// message, or of the text.
func (e *Encoder) IsStop(id int32) bool {
	return id == e.specialIDs[End] || id == e.specialIDs[EndOfText]
}

// Render encodes a whole conversation. mask has one entry per token: 1 where the token is
// assistant output (a training target), 0 elsewhere. It fails if a message does not pass
// Validate.
func (e *Encoder) Render(msgs []Message) (ids []int32, mask []uint8, err error) {
	r := renderer{enc: e}
	for i, msg := range msgs {
		if err := msg.Validate(); err != nil {
			return nil, nil, fmt.Errorf("message %d: %w", i, err)
		}
		r.message(msg)
	}
	return r.ids, r.mask, nil
}

// Prompt encodes the conversation followed by <|assistant|>, ready for the model to generate the
// assistant's reply.
func (e *Encoder) Prompt(msgs []Message) ([]int32, error) {
	ids, _, err := e.Render(msgs)
	if err != nil {
		return nil, err
	}
	return append(ids, e.specialIDs[Assistant]), nil
}

// renderer collects the tokens of a conversation and their training mask.
type renderer struct {
	enc  *Encoder
	ids  []int32
	mask []uint8
}

// message renders one valid message.
func (r *renderer) message(msg Message) {
	switch msg.Role {
	case RoleSystem:
		r.wrapped(System, msg.Content)
	case RoleUser:
		r.wrapped(User, msg.Content)
	case RoleTool:
		r.wrapped(ToolResult, truncateToolResult(msg.Content))
	case RoleAssistant:
		// The model learns to write everything after the opening token, including <|end|>,
		// so it learns when to stop.
		r.special(Assistant, false)
		r.text(msg.Content, true)
		for _, call := range msg.ToolCalls {
			r.special(ToolCall, true)
			r.text(CallJSON(call.Name, call.Arguments), true)
		}
		r.special(End, true)
	}
}

// wrapped renders content that is not trained on, between the start token and <|end|>.
func (r *renderer) wrapped(start, content string) {
	r.special(start, false)
	r.text(content, false)
	r.special(End, false)
}

// special adds one special token.
func (r *renderer) special(s string, train bool) {
	r.add([]int32{r.enc.specialIDs[s]}, train)
}

// text adds the tokens of plain text. Special-token strings in it stay plain text.
func (r *renderer) text(s string, train bool) {
	r.add(r.enc.tok.Encode(s), train)
}

func (r *renderer) add(ids []int32, train bool) {
	var m uint8
	if train {
		m = 1
	}
	r.ids = append(r.ids, ids...)
	for range ids {
		r.mask = append(r.mask, m)
	}
}

// truncateToolResult cuts a tool result to MaxToolResultBytes, marking where it was cut.
func truncateToolResult(s string) string {
	if len(s) <= MaxToolResultBytes {
		return s
	}
	return truncateUTF8(s, MaxToolResultBytes) + truncationNote
}
