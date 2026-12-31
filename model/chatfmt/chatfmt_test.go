package chatfmt

import (
	"testing"

	"notgpt/model/tokenizer"
)

// TestSpecialTokens checks that a tokenizer accepts the special tokens and gives them their
// own IDs.
func TestSpecialTokens(t *testing.T) {
	tok, err := tokenizer.New(nil, SpecialTokens())
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range SpecialTokens() {
		if id := tok.SpecialID(s); id < 0 || !tok.IsSpecial(id) {
			t.Errorf("%s did not get a special ID", s)
		}
	}
	// SpecialTokens returns a copy, so callers cannot change the vocabulary order.
	SpecialTokens()[0] = "changed"
	if SpecialTokens()[0] != EndOfText {
		t.Error("changing the returned slice changed the special tokens")
	}
}

// TestMessageValidate checks which messages are accepted.
func TestMessageValidate(t *testing.T) {
	call := []Call{{Name: "read_file"}}
	valid := []Message{
		{Role: RoleSystem, Content: "x"},
		{Role: RoleUser, Content: "x"},
		{Role: RoleAssistant, ToolCalls: call},
		{Role: RoleTool, Content: "x", ToolCallID: "1"},
	}
	for _, m := range valid {
		if err := m.Validate(); err != nil {
			t.Errorf("%+v was rejected: %v", m, err)
		}
	}
	invalid := map[string]Message{
		"unknown role":        {Role: "robot"},
		"user with calls":     {Role: RoleUser, ToolCalls: call},
		"call without a name": {Role: RoleAssistant, ToolCalls: []Call{{}}},
	}
	for name, m := range invalid {
		if err := m.Validate(); err == nil {
			t.Errorf("%s: Validate accepted it", name)
		}
	}
}
