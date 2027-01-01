package chatfmt

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"strings"
)

// CallJSON renders a tool call as the model writes it after <|tool_call|>: compact JSON with the
// keys sorted, so the same call always becomes the same tokens. Arguments that are missing, null,
// invalid or not a JSON object render as {}. Special-token text inside strings is escaped, so a
// call that writes "<|tool_call|>" into a file still parses back as one call.
func CallJSON(name string, args json.RawMessage) string {
	nameJSON, _ := marshalNoEscape(name) // a string always marshals
	return escapeSpecialTokens(`{"arguments":` + string(canonicalArguments(args)) + `,"name":` + string(nameJSON) + `}`)
}

// escapeSpecialTokens writes the "<" that starts special-token text as \u003c. In JSON a "<" can
// only appear inside a string, so the escape keeps the value the same while ParseAssistant, which
// splits the text at <|tool_call|>, no longer sees a marker there.
func escapeSpecialTokens(jsonText string) string {
	return strings.ReplaceAll(jsonText, "<|", `\u003c|`)
}

// FormatAssistant writes an assistant message's content and tool calls as the model generates
// them, without the <|assistant|> and <|end|> around them. ParseAssistant reverses it.
func FormatAssistant(content string, calls []Call) string {
	var b strings.Builder
	b.WriteString(content)
	for _, call := range calls {
		b.WriteString(ToolCall)
		b.WriteString(CallJSON(call.Name, call.Arguments))
	}
	return b.String()
}

// canonicalArguments returns args as compact JSON with sorted keys, or {} if args is not a
// JSON object.
func canonicalArguments(args json.RawMessage) []byte {
	obj, err := decodeObject(args)
	if err != nil || obj == nil {
		return []byte("{}")
	}
	// Maps marshal with their keys sorted, at every level.
	out, err := marshalNoEscape(obj)
	if err != nil {
		return []byte("{}")
	}
	return out
}

// decodeObject decodes data, which must hold exactly one JSON object or null. Numbers are kept
// as written: decoding them as float64 would round large integers.
func decodeObject(data []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("unexpected data after the JSON object")
	}
	return obj, nil
}

// marshalNoEscape is json.Marshal without escaping <, > and &, which would waste tokens on
// code such as "a < b".
func marshalNoEscape(v any) ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(b.Bytes(), []byte("\n")), nil
}

// ParseAssistant splits generated assistant text (everything between <|assistant|> and <|end|>,
// with the <|tool_call|> markers written out) into prose and tool calls. Malformed calls, and any
// text after a call's JSON, are kept as prose, so nothing the model wrote is lost. Pieces of
// prose are trimmed and joined with newlines.
func ParseAssistant(text string) (content string, calls []Call) {
	parts := strings.Split(text, ToolCall)
	var prose []string
	addProse := func(s string) {
		if s = strings.TrimSpace(s); s != "" {
			prose = append(prose, s)
		}
	}
	addProse(parts[0])
	for _, part := range parts[1:] {
		call, rest, ok := parseCall(part)
		if !ok {
			addProse(part)
			continue
		}
		calls = append(calls, call)
		addProse(rest)
	}
	return strings.Join(prose, "\n"), calls
}

// parseCall decodes the tool call JSON at the start of s and returns the text after it. ok is
// false when s does not start with a call that has a name and object (or no) arguments.
func parseCall(s string) (call Call, rest string, ok bool) {
	dec := json.NewDecoder(strings.NewReader(s))
	var raw struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := dec.Decode(&raw); err != nil || raw.Name == "" {
		return Call{}, "", false
	}
	args := bytes.TrimSpace(raw.Arguments)
	switch {
	case len(args) == 0 || string(args) == "null":
		args = []byte("{}")
	case args[0] != '{':
		return Call{}, "", false
	}
	return Call{Name: raw.Name, Arguments: json.RawMessage(args)}, s[dec.InputOffset():], true
}
