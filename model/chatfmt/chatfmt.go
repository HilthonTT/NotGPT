// Package chatfmt is the conversation format NotGPT is trained on and served with. Training data
// and the server both render conversations through this package, so the model sees exactly the
// same layout in both places:
//
//	<|system|>You are NotGPT ...
//	# Tools
//	- write_file(path, content): Write a file.<|end|>
//	<|user|>make a hello world in go<|end|>
//	<|assistant|>Sure.<|tool_call|>{"arguments":{...},"name":"write_file"}<|end|>
//	<|tool_result|>wrote 74 bytes to main.go<|end|>
//	<|assistant|>Created main.go. Run it with go run main.go.<|end|>
//
// The model is only trained on assistant tokens: everything after <|assistant|>, up to and
// including <|end|>.
package chatfmt

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
)

// The special tokens. Their text never comes from ordinary encoding, so user input cannot
// forge them.
const (
	EndOfText  = "<|endoftext|>"   // separates pretraining documents
	Pad        = "<|pad|>"         // fills unused positions in a batch
	System     = "<|system|>"      // starts the system message
	User       = "<|user|>"        // starts a user message
	Assistant  = "<|assistant|>"   // starts an assistant message
	ToolCall   = "<|tool_call|>"   // starts a tool call inside an assistant message
	ToolResult = "<|tool_result|>" // starts a tool's result
	End        = "<|end|>"         // ends every message
)

// specialTokens lists the special tokens in the order the tokenizer gives them IDs. Changing the
// order changes every trained model's vocabulary: only add new tokens at the end.
var specialTokens = []string{EndOfText, Pad, System, User, Assistant, ToolCall, ToolResult, End}

// SpecialTokens returns the special tokens to train the tokenizer with, in ID order.
func SpecialTokens() []string { return slices.Clone(specialTokens) }

// The roles a message can have.
const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool" // the result of a tool call
)

// Call is a tool call written by the model.
type Call struct {
	ID        string          `json:"id,omitempty"` // set by the server; the model never sees it
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"` // a JSON object
}

// Message is one turn of a conversation.
type Message struct {
	Role       string `json:"role"`
	Content    string `json:"content"`
	ToolCalls  []Call `json:"tool_calls,omitempty"`   // assistant messages only
	ToolCallID string `json:"tool_call_id,omitempty"` // tool messages only: the call answered
}

// Validate reports whether the message can be rendered.
func (m Message) Validate() error {
	switch m.Role {
	case RoleSystem, RoleUser, RoleAssistant, RoleTool:
	default:
		return fmt.Errorf("unknown message role %q", m.Role)
	}
	if len(m.ToolCalls) > 0 && m.Role != RoleAssistant {
		return fmt.Errorf("a %s message cannot have tool calls", m.Role)
	}
	for _, call := range m.ToolCalls {
		if call.Name == "" {
			return errors.New("a tool call has no name")
		}
	}
	return nil
}

// Param is one argument of a tool.
type Param struct {
	Name     string `json:"name"`
	Type     string `json:"type,omitempty"` // a JSON Schema type, such as "string"
	Required bool   `json:"required,omitempty"`
}

// Tool is a tool the model may call.
type Tool struct {
	Name        string  `json:"name"`
	Description string  `json:"description"`
	Params      []Param `json:"params,omitempty"`
}

// Skill is an agent skill the model can load with the "skill" tool.
type Skill struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// DefaultSystem is the base persona, used when no other is given.
const DefaultSystem = "You are NotGPT, a small assistant built from scratch in Go. You chat with the user and help write simple programs."

// MaxToolResultBytes caps how much of a tool result the model sees. The context window is
// small, so a long file listing must not crowd out the conversation.
const MaxToolResultBytes = 1500
