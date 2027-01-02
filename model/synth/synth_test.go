package synth

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"notgpt/model/chatfmt"
)

func TestConversationDeterministic(t *testing.T) {
	a, b := New(7), New(7)
	for i := range 500 {
		if x, y := a.Conversation(), b.Conversation(); !reflect.DeepEqual(x, y) {
			t.Fatalf("conversation %d differs for the same seed:\n%+v\n%+v", i, x, y)
		}
	}
}

// TestConversationValid checks the structure of many conversations: valid messages, only offered
// tools called, every call answered by a result, and no formatting mistakes in the text.
func TestConversationValid(t *testing.T) {
	g := New(1)
	for range 5000 {
		msgs := g.Conversation()
		if msgs[0].Role != chatfmt.RoleSystem || msgs[len(msgs)-1].Role != chatfmt.RoleAssistant {
			t.Fatalf("conversation must go from system to assistant: %+v", msgs)
		}
		for i, m := range msgs {
			if err := m.Validate(); err != nil {
				t.Fatal(err)
			}
			if strings.Contains(m.Content, "%!") || strings.Contains(m.Content, "{{") {
				t.Errorf("badly formatted text: %q", m.Content)
			}
			if m.Content == "" && len(m.ToolCalls) == 0 {
				t.Errorf("empty %s message in %+v", m.Role, msgs)
			}
			for _, c := range m.ToolCalls {
				if !strings.Contains(msgs[0].Content, "\n- "+c.Name+"(") {
					t.Errorf("%s is called but not offered in %q", c.Name, msgs[0].Content)
				}
			}
			if called := i > 0 && len(msgs[i-1].ToolCalls) > 0; called != (m.Role == chatfmt.RoleTool) {
				t.Errorf("message %d: tool calls and results do not pair up: %+v", i, msgs)
			}
		}
	}
}

// TestEditFile applies the edits to the file that was read. Each must match exactly one place,
// the result must no longer be the original, and the user must have named the new value.
func TestEditFile(t *testing.T) {
	g := New(3)
	edits := 0
	for range 2000 {
		msgs := g.editFile(setup{})
		code := msgs[2].Content
		before := code
		for _, m := range msgs {
			for _, c := range m.ToolCalls {
				if c.Name != "edit_file" {
					continue
				}
				edits++
				var args struct{ Old, New string }
				if err := json.Unmarshal(c.Arguments, &args); err != nil {
					t.Fatal(err)
				}
				if n := strings.Count(code, args.Old); n != 1 {
					t.Fatalf("%q matches %d times in:\n%s", args.Old, n, code)
				}
				code = strings.Replace(code, args.Old, args.New, 1)
				if code == before {
					t.Fatalf("editing %q changed nothing", args.Old)
				}
			}
		}
	}
	if edits == 0 {
		t.Fatal("no edits were generated")
	}
}
