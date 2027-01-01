package chatfmt

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"
)

// TestSystemPrompt checks the layout of each section.
func TestSystemPrompt(t *testing.T) {
	tools := []Tool{
		{Name: "write_file", Description: "Write a file.\nCreates folders as needed.", Params: []Param{
			{Name: "path", Required: true}, {Name: "content", Required: true}, {Name: "mode"},
		}},
		{Name: "time_now"},
	}
	skills := []Skill{{Name: "go-testing", Description: "  How to write\ttests.  "}}
	cases := map[string]struct {
		base   string
		tools  []Tool
		skills []Skill
		want   string
	}{
		"persona only": {"Be brief.\n", nil, nil, "Be brief."},
		"default":      {"", nil, nil, DefaultSystem},
		"blank":        {" \n\t", nil, nil, DefaultSystem},
		"tools": {"Be brief.", tools, nil, "Be brief.\n# Tools\n" +
			"- write_file(path, content, mode?): Write a file.\n- time_now()"},
		"skills only": {"Be brief.", nil, skills, "Be brief.\n# Skills\n- go-testing: How to write tests."},
		"both": {"Be brief.", tools[1:], skills, "Be brief.\n# Tools\n- time_now()\n" +
			"# Skills\n- go-testing: How to write tests."},
	}
	for name, tc := range cases {
		if got := SystemPrompt(tc.base, tc.tools, tc.skills); got != tc.want {
			t.Errorf("%s:\ngot  %q\nwant %q", name, got, tc.want)
		}
	}
}

// TestSummarize checks that long descriptions are cut without breaking characters.
func TestSummarize(t *testing.T) {
	if got := summarize("Short one. Second sentence."); got != "Short one." {
		t.Errorf("got %q", got)
	}
	long := strings.Repeat("é", 200) // 400 bytes, no sentence end
	got := summarize(long)
	if len(got) > maxSummaryBytes || !utf8.ValidString(got) || !strings.HasPrefix(long, got) {
		t.Errorf("summarize cut %d bytes badly: %q", len(got), got)
	}
}

// TestParamsFromSchema checks the order and the types.
func TestParamsFromSchema(t *testing.T) {
	schema := `{"type":"object","properties":{
		"b":{"type":"string"},"a":{"type":"number"},"c":{"type":["null","integer"]},"d":{},"e":true},
		"required":["c","b"]}`
	want := []Param{
		{Name: "b", Type: "string", Required: true},
		{Name: "c", Type: "integer", Required: true},
		{Name: "a", Type: "number"},
		{Name: "d"},
		{Name: "e"},
	}
	got := ParamsFromSchema(json.RawMessage(schema))
	if len(got) != len(want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("param %d = %+v, want %+v", i, got[i], want[i])
		}
	}
	for _, bad := range []string{``, `not json`, `[]`} {
		if got := ParamsFromSchema(json.RawMessage(bad)); got != nil {
			t.Errorf("ParamsFromSchema(%q) = %+v, want nil", bad, got)
		}
	}
}
