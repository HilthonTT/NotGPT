package chatfmt

import (
	"encoding/json"
	"slices"
	"testing"
)

// TestCallJSON checks that arguments are rendered the same way however they were written.
func TestCallJSON(t *testing.T) {
	cases := map[string]string{
		`{"path": "a.go", "content": "x < y"}`:    `{"content":"x < y","path":"a.go"}`,
		`{"b": {"z": 1, "y": [2, 3]}, "a": true}`: `{"a":true,"b":{"y":[2,3],"z":1}}`,
		`{"id": 12345678901234567890}`:            `{"id":12345678901234567890}`,
		`{"text": "stop <|end|>"}`:                `{"text":"stop \u003c|end|>"}`,
		``:                                        `{}`,
		`null`:                                    `{}`,
		`[1, 2]`:                                  `{}`,
		`{"a": 1} trailing`:                       `{}`,
		`{broken`:                                 `{}`,
	}
	for args, wantArgs := range cases {
		want := `{"arguments":` + wantArgs + `,"name":"write_file"}`
		if got := CallJSON("write_file", json.RawMessage(args)); got != want {
			t.Errorf("CallJSON(%q) = %s, want %s", args, got, want)
		}
	}
}

// TestParseAssistant checks how prose and calls are separated.
func TestParseAssistant(t *testing.T) {
	read := Call{Name: "read_file", Arguments: json.RawMessage(`{"path":"a.go"}`)}
	cases := map[string]struct {
		text    string
		content string
		calls   []Call
	}{
		"prose only":     {"  Hello.  ", "Hello.", nil},
		"one call":       {"Sure." + ToolCall + `{"arguments":{"path":"a.go"},"name":"read_file"}`, "Sure.", []Call{read}},
		"malformed call": {"Sure." + ToolCall + `{"arguments":{"path":"a.go"},"name":"read_file"}` + ToolCall + "not json", "Sure.\nnot json", []Call{read}},
		"text after":     {ToolCall + `{"name":"read_file","arguments":{"path":"a.go"}} and more`, "and more", []Call{read}},
		"no arguments":   {ToolCall + `{"name":"list"}`, "", []Call{{Name: "list", Arguments: json.RawMessage(`{}`)}}},
		"null arguments": {ToolCall + `{"name":"list","arguments":null}`, "", []Call{{Name: "list", Arguments: json.RawMessage(`{}`)}}},
		"array args":     {ToolCall + `{"name":"list","arguments":[1]}`, `{"name":"list","arguments":[1]}`, nil},
		"no name":        {ToolCall + `{"arguments":{}}`, `{"arguments":{}}`, nil},
		"empty marker":   {"Done." + ToolCall, "Done.", nil},
	}
	for name, tc := range cases {
		content, calls := ParseAssistant(tc.text)
		if content != tc.content || !slices.EqualFunc(calls, tc.calls, equalCalls) {
			t.Errorf("%s: got %q %+v, want %q %+v", name, content, calls, tc.content, tc.calls)
		}
	}
}

// TestFormatAssistant checks that ParseAssistant reverses FormatAssistant.
func TestFormatAssistant(t *testing.T) {
	calls := []Call{
		{Name: "write_file", Arguments: json.RawMessage(`{"content":"package main","path":"main.go"}`)},
		{Name: "run", Arguments: json.RawMessage(`{"cmd":"go run main.go"}`)},
	}
	content, parsed := ParseAssistant(FormatAssistant("Here you go.", calls))
	if content != "Here you go." || !slices.EqualFunc(parsed, calls, equalCalls) {
		t.Errorf("round trip gave %q %+v", content, parsed)
	}
}

// TestFormatAssistantSpecialText checks that special-token text inside a call's arguments does
// not split the call when it is parsed back.
func TestFormatAssistantSpecialText(t *testing.T) {
	const fileText = "a " + ToolCall + " b " + End
	args, err := json.Marshal(map[string]string{"content": fileText})
	if err != nil {
		t.Fatal(err)
	}
	text := FormatAssistant("Here.", []Call{{Name: "write_file", Arguments: args}})
	content, parsed := ParseAssistant(text)
	if content != "Here." || len(parsed) != 1 || parsed[0].Name != "write_file" {
		t.Fatalf("parsing %q gave %q %+v", text, content, parsed)
	}
	var got map[string]string
	if err := json.Unmarshal(parsed[0].Arguments, &got); err != nil || got["content"] != fileText {
		t.Errorf("arguments came back as %s (%v)", parsed[0].Arguments, err)
	}
}

func equalCalls(a, b Call) bool {
	return a.ID == b.ID && a.Name == b.Name && string(a.Arguments) == string(b.Arguments)
}
