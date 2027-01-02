// Package synth generates synthetic chat conversations for supervised fine-tuning: small talk,
// programming Q&A, code answers, and agentic flows that call tools (write_file, read_file,
// edit_file, list_files, run_command), load agent skills and use MCP-style tools.
//
// Pretraining teaches the model language and code; these conversations teach it the chat format
// and when and how to call tools. The tool names and parameters here must match the tools the TUI
// provides (tui/internal/tools).
package synth

import (
	"encoding/json"
	"math/rand/v2"
	"slices"

	"notgpt/model/chatfmt"
)

// Generator produces conversations. It is deterministic for a given seed.
type Generator struct {
	r *rand.Rand
}

// New returns a generator.
func New(seed uint64) *Generator { return &Generator{r: rand.New(rand.NewPCG(seed, seed^0xabcdef))} }

func (g *Generator) pick(xs []string) string { return xs[g.r.IntN(len(xs))] }
func (g *Generator) chance(p float64) bool   { return g.r.Float64() < p }

type setup struct {
	mode   string // chat, build, plan
	tools  []chatfmt.Tool
	skills []skillDef
	mcp    []mcpTool
}

func (s setup) has(name string) bool {
	return slices.ContainsFunc(s.tools, func(t chatfmt.Tool) bool { return t.Name == name })
}

func (g *Generator) newSetup() setup {
	var s setup
	switch r := g.r.Float64(); {
	case r < 0.25:
		s.mode = "chat"
	case r < 0.85:
		s.mode = "build"
		s.tools = slices.Clone(BuildTools)
	default:
		s.mode = "plan"
		s.tools = slices.Clone(PlanTools)
	}
	if s.mode != "chat" {
		if g.chance(0.5) {
			for _, i := range g.r.Perm(len(skills))[:1+g.r.IntN(3)] {
				s.skills = append(s.skills, skills[i])
			}
			s.tools = append(s.tools, ToolSkill)
		}
		if g.chance(0.45) {
			for _, i := range g.r.Perm(len(mcpTools))[:1+g.r.IntN(3)] {
				s.mcp = append(s.mcp, mcpTools[i])
				s.tools = append(s.tools, mcpTools[i].tool())
			}
		}
		g.r.Shuffle(len(s.tools), func(i, j int) { s.tools[i], s.tools[j] = s.tools[j], s.tools[i] })
	}
	return s
}

func (s setup) system() chatfmt.Message {
	base := ChatSystem
	switch s.mode {
	case "build":
		base = BuildSystem
	case "plan":
		base = PlanSystem
	}
	var sk []chatfmt.Skill
	for _, d := range s.skills {
		sk = append(sk, chatfmt.Skill{Name: d.name, Description: d.desc})
	}
	return chatfmt.Message{Role: chatfmt.RoleSystem, Content: chatfmt.SystemPrompt(base, s.tools, sk)}
}

// Conversation returns one synthetic conversation (system message first).
func (g *Generator) Conversation() []chatfmt.Message {
	s := g.newSetup()
	msgs := []chatfmt.Message{s.system()}
	turns := 1
	if g.chance(0.25) {
		turns = 2
	}
	for range turns {
		msgs = append(msgs, g.turn(s)...)
	}
	return msgs
}

func (g *Generator) turn(s setup) []chatfmt.Message {
	type kind struct {
		w  float64
		fn func(setup) []chatfmt.Message
		ok bool
	}
	kinds := []kind{
		{12, g.smallTalk, true},
		{12, g.qa, true},
		{6, g.math, true},
		{12, g.codeAnswer, true},
		{30, g.buildApp, s.has("write_file")},
		{10, g.planApp, s.mode == "plan"},
		{8, g.readExplain, s.has("read_file")},
		{8, g.editFile, s.has("edit_file")},
		{5, g.listFiles, s.has("list_files")},
		{5, g.runCommand, s.has("run_command")},
		{14, g.useSkill, len(s.skills) > 0},
		{16, g.useMCP, len(s.mcp) > 0},
	}
	var total float64
	for _, k := range kinds {
		if k.ok {
			total += k.w
		}
	}
	x := g.r.Float64() * total
	for _, k := range kinds {
		if !k.ok {
			continue
		}
		if x -= k.w; x <= 0 {
			return k.fn(s)
		}
	}
	return g.smallTalk(s)
}

func user(s string) chatfmt.Message { return chatfmt.Message{Role: chatfmt.RoleUser, Content: s} }
func assistant(s string, calls ...chatfmt.Call) chatfmt.Message {
	return chatfmt.Message{Role: chatfmt.RoleAssistant, Content: s, ToolCalls: calls}
}
func toolResult(s string) chatfmt.Message { return chatfmt.Message{Role: chatfmt.RoleTool, Content: s} }

func call(name string, args map[string]string) chatfmt.Call {
	b, _ := json.Marshal(args) // a map of strings always marshals
	return chatfmt.Call{Name: name, Arguments: b}
}
