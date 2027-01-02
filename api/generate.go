package api

import "encoding/json"

// ToolSpec describes a tool the client can execute. InputSchema is a JSON Schema object, as in MCP.
type ToolSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema,omitempty"`
}

// SkillSpec advertises an agent skill (its body is loaded on demand via the "skill" tool).
type SkillSpec struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// Input item types for GenerateRequest.
const (
	InputUser       = "user"
	InputToolResult = "tool_result"
)

// InputItem is a user message or a tool result. ToolCallID and IsError are for tool results only.
type InputItem struct {
	Type       string `json:"type"`
	Content    string `json:"content"`
	ToolCallID string `json:"tool_call_id,omitempty"`
	IsError    bool   `json:"is_error,omitempty"`
}

// GenerateRequest appends Input to the conversation and streams the assistant's reply. Tools and
// skills are what the client offers this turn; the client executes tool calls and sends the
// results back as tool_result inputs in the next request.
type GenerateRequest struct {
	Model       string      `json:"model,omitempty"`
	Mode        string      `json:"mode,omitempty"` // build, plan or chat
	System      string      `json:"system,omitempty"`
	Input       []InputItem `json:"input"`
	Tools       []ToolSpec  `json:"tools,omitempty"`
	Skills      []SkillSpec `json:"skills,omitempty"`
	Temperature *float32    `json:"temperature,omitempty"`
	MaxTokens   int         `json:"max_tokens,omitempty"`
}

// Stream event types (Server-Sent Events, "event: <type>", data is a StreamEvent).
const (
	EventMessageStart = "message_start"
	EventTextDelta    = "text_delta"
	EventToolCall     = "tool_call"
	EventMessageEnd   = "message_end"
	EventError        = "error"
)

// Stop reasons.
const (
	StopEndTurn   = "end_turn"
	StopToolUse   = "tool_use"
	StopMaxTokens = "max_tokens"
	StopContext   = "context_full"
	StopCancelled = "cancelled"
)

// StreamEvent is one event of a streamed reply. Type says which of the other fields are set.
type StreamEvent struct {
	Type       string    `json:"type"`
	MessageID  string    `json:"message_id,omitempty"`
	Model      string    `json:"model,omitempty"`
	Text       string    `json:"text,omitempty"`
	ToolCall   *ToolCall `json:"tool_call,omitempty"`
	StopReason string    `json:"stop_reason,omitempty"`
	Usage      *Usage    `json:"usage,omitempty"`
	DurationMs int64     `json:"duration_ms,omitempty"`
	Error      string    `json:"error,omitempty"`
}
