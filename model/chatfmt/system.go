package chatfmt

import (
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"
)

// maxSummaryBytes caps a tool or skill description in the system prompt, which has to fit in a
// small context window.
const maxSummaryBytes = 160

// SystemPrompt renders the system message: the persona (DefaultSystem when base is blank), then
// a line per tool and a line per skill:
//
//	You are NotGPT ...
//	# Tools
//	- write_file(path, content, mode?): Write a file.
//	# Skills
//	- go-testing: How to write table-driven tests.
//
// Optional parameters are marked with ?, and descriptions are cut to their first sentence.
func SystemPrompt(base string, tools []Tool, skills []Skill) string {
	// Trim before the check, so a base of only whitespace also gets the default persona.
	base = strings.TrimSpace(base)
	if base == "" {
		base = DefaultSystem
	}
	var b strings.Builder
	b.WriteString(base)
	if len(tools) > 0 {
		b.WriteString("\n# Tools")
		for _, tool := range tools {
			writeListItem(&b, toolSignature(tool), tool.Description)
		}
	}
	if len(skills) > 0 {
		b.WriteString("\n# Skills")
		for _, skill := range skills {
			writeListItem(&b, skill.Name, skill.Description)
		}
	}
	return b.String()
}

// writeListItem writes "\n- name: summary", leaving out the colon when there is no description.
func writeListItem(b *strings.Builder, name, description string) {
	b.WriteString("\n- ")
	b.WriteString(name)
	if summary := summarize(description); summary != "" {
		b.WriteString(": ")
		b.WriteString(summary)
	}
}

// toolSignature returns a tool's name and parameters, such as "read_file(path, limit?)".
func toolSignature(tool Tool) string {
	names := make([]string, len(tool.Params))
	for i, p := range tool.Params {
		names[i] = p.Name
		if !p.Required {
			names[i] += "?"
		}
	}
	return tool.Name + "(" + strings.Join(names, ", ") + ")"
}

// summarize shortens a description to one line: its first sentence if that is short enough,
// otherwise its first maxSummaryBytes bytes.
func summarize(description string) string {
	// Fields splits on any whitespace, so line breaks and tabs become single spaces.
	s := strings.Join(strings.Fields(description), " ")
	if end := strings.Index(s, ". "); end > 0 && end < maxSummaryBytes {
		return s[:end+1]
	}
	return truncateUTF8(s, maxSummaryBytes)
}

// truncateUTF8 returns at most the first n bytes of s, without cutting a character in two.
func truncateUTF8(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}

// ParamsFromSchema turns a JSON Schema object, as MCP tools describe their input, into a
// parameter list: required parameters first, then by name, so the prompt is always the same.
// It returns nil for a schema it cannot read.
func ParamsFromSchema(schema json.RawMessage) []Param {
	var parsed struct {
		// Each property is decoded on its own: JSON Schema also allows true or false as a
		// property's schema, which must not make the whole schema unreadable.
		Properties map[string]json.RawMessage `json:"properties"`
		Required   []string                   `json:"required"`
	}
	if json.Unmarshal(schema, &parsed) != nil {
		return nil
	}
	var params []Param
	for name, prop := range parsed.Properties {
		params = append(params, Param{
			Name:     name,
			Type:     propertyType(prop),
			Required: slices.Contains(parsed.Required, name),
		})
	}
	slices.SortFunc(params, func(a, b Param) int {
		if a.Required != b.Required {
			if a.Required {
				return -1
			}
			return 1
		}
		return strings.Compare(a.Name, b.Name)
	})
	return params
}

// propertyType returns the type of one property's schema, or "" when it has none, as for the
// boolean schemas true and false.
func propertyType(prop json.RawMessage) string {
	var schema struct {
		Type json.RawMessage `json:"type"`
	}
	if json.Unmarshal(prop, &schema) != nil {
		return ""
	}
	return schemaType(schema.Type)
}

// schemaType reads a JSON Schema "type", which is either a string or a list such as
// ["string", "null"]. For a list it returns the first type other than "null".
func schemaType(raw json.RawMessage) string {
	var single string
	if json.Unmarshal(raw, &single) == nil {
		return single
	}
	var list []string
	if json.Unmarshal(raw, &list) == nil {
		for _, t := range list {
			if t != "null" {
				return t
			}
		}
	}
	return ""
}
