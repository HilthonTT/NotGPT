package chatfmt

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"

	"notgpt/model/tokenizer"
)

// newTestEncoder returns an encoder on a byte-level tokenizer, which needs no training.
func newTestEncoder(t *testing.T) *Encoder {
	t.Helper()
	tok, err := tokenizer.New(nil, SpecialTokens())
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEncoder(tok)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// TestRenderMask checks that only the assistant's output is trained on.
func TestRenderMask(t *testing.T) {
	e := newTestEncoder(t)
	msgs := []Message{
		{Role: RoleSystem, Content: "Be brief."},
		{Role: RoleUser, Content: "hello " + End},
		{Role: RoleAssistant, Content: "hi", ToolCalls: []Call{{Name: "write_file", Arguments: json.RawMessage(`{"path":"main.go"}`)}}},
		{Role: RoleTool, Content: "ok"},
		{Role: RoleAssistant, Content: "done"},
	}
	ids, mask, err := e.Render(msgs)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != len(mask) {
		t.Fatalf("%d tokens but %d mask entries", len(ids), len(mask))
	}
	var all, trained []int32
	for i, m := range mask {
		all = append(all, ids[i])
		if m == 1 {
			trained = append(trained, ids[i])
		}
	}
	tok := e.Tokenizer()
	wantAll := System + "Be brief." + End + User + "hello " + End + End +
		Assistant + "hi" + ToolCall + `{"arguments":{"path":"main.go"},"name":"write_file"}` + End +
		ToolResult + "ok" + End + Assistant + "done" + End
	if got := tok.Decode(all); got != wantAll {
		t.Errorf("rendered:\n%q\nwant\n%q", got, wantAll)
	}
	wantTrained := "hi" + ToolCall + `{"arguments":{"path":"main.go"},"name":"write_file"}` + End + "done" + End
	if got := tok.Decode(trained); got != wantTrained {
		t.Errorf("trained text:\n%q\nwant\n%q", got, wantTrained)
	}
	// The user's "<|end|>" is plain text, not the special token: only 5 real <|end|> tokens.
	count := 0
	for _, id := range ids {
		if id == e.ID(End) {
			count++
		}
	}
	if count != len(msgs) {
		t.Errorf("found %d <|end|> tokens, want %d", count, len(msgs))
	}
}

// TestPrompt checks that the prompt hands over to the assistant.
func TestPrompt(t *testing.T) {
	e := newTestEncoder(t)
	ids, err := e.Prompt([]Message{{Role: RoleUser, Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := e.Tokenizer().Decode(ids), User+"hi"+End+Assistant; got != want {
		t.Errorf("Prompt = %q, want %q", got, want)
	}
	if _, err := e.Prompt([]Message{{Role: "robot"}}); err == nil {
		t.Error("Prompt accepted an unknown role")
	}
}

// TestToolResultTruncation checks the cut and its marker.
func TestToolResultTruncation(t *testing.T) {
	if got := truncateToolResult("short"); got != "short" {
		t.Errorf("a short result changed to %q", got)
	}
	long := strings.Repeat("ü", MaxToolResultBytes) // 2 bytes per character
	got := truncateToolResult(long)
	kept, ok := strings.CutSuffix(got, truncationNote)
	if !ok || len(kept) > MaxToolResultBytes || !utf8.ValidString(kept) || !strings.HasPrefix(long, kept) {
		t.Errorf("bad truncation: %d bytes kept", len(kept))
	}
}

// TestEncoderIDs checks special-token lookups and the stop tokens.
func TestEncoderIDs(t *testing.T) {
	e := newTestEncoder(t)
	if e.ID("<|nope|>") != -1 {
		t.Error("ID of an unknown token is not -1")
	}
	if !e.IsStop(e.ID(End)) || !e.IsStop(e.ID(EndOfText)) || e.IsStop(e.ID(User)) || e.IsStop('a') {
		t.Error("IsStop picks the wrong tokens")
	}
	tok, err := tokenizer.New(nil, []string{End})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewEncoder(tok); err == nil {
		t.Error("NewEncoder accepted a tokenizer without the special tokens")
	}
}
