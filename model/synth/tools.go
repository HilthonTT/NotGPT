package synth

import (
	"notgpt/model/chatfmt"
)

// Built-in tools, identical to the TUI's.
var (
	ToolRead   = chatfmt.Tool{Name: "read_file", Description: "Read a file from the project.", Params: []chatfmt.Param{{Name: "path", Required: true}}}
	ToolWrite  = chatfmt.Tool{Name: "write_file", Description: "Create or overwrite a file.", Params: []chatfmt.Param{{Name: "path", Required: true}, {Name: "content", Required: true}}}
	ToolEdit   = chatfmt.Tool{Name: "edit_file", Description: "Replace exact text in a file.", Params: []chatfmt.Param{{Name: "path", Required: true}, {Name: "old", Required: true}, {Name: "new", Required: true}}}
	ToolList   = chatfmt.Tool{Name: "list_files", Description: "List files in a directory.", Params: []chatfmt.Param{{Name: "path"}}}
	ToolRun    = chatfmt.Tool{Name: "run_command", Description: "Run a shell command in the project.", Params: []chatfmt.Param{{Name: "command", Required: true}}}
	ToolSkill  = chatfmt.Tool{Name: "skill", Description: "Load the instructions of a skill by name.", Params: []chatfmt.Param{{Name: "name", Required: true}}}
	BuildTools = []chatfmt.Tool{ToolRead, ToolWrite, ToolEdit, ToolList, ToolRun}
	PlanTools  = []chatfmt.Tool{ToolRead, ToolList}
)

// System prompt bases, matching the TUI's agent modes.
const (
	BuildSystem = chatfmt.DefaultSystem + " Mode: build. Use the tools to create and change files."
	PlanSystem  = chatfmt.DefaultSystem + " Mode: plan. Read files and explain a plan; do not change files."
	ChatSystem  = chatfmt.DefaultSystem
)
