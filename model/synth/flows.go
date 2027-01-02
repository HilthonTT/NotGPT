package synth

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"notgpt/model/chatfmt"
)

func writeResult(path, content string) string {
	return fmt.Sprintf("Wrote %d bytes to %s.", len(content), path)
}

func (g *Generator) buildApp(s setup) []chatfmt.Message {
	p, v := g.program()
	code := fill(p.code, v)
	msgs := []chatfmt.Message{user(g.askForProgram(p, v, true))}
	intro := g.pick([]string{
		"I'll create %s.", "Creating %s.", "Sure, I'll write %s.", "Let me write %s.", "", "On it. Writing %s.",
	})
	if intro != "" {
		intro = fmt.Sprintf(intro, p.file)
	}
	msgs = append(msgs, assistant(intro, call("write_file", map[string]string{"path": p.file, "content": code})))
	msgs = append(msgs, toolResult(writeResult(p.file, code)))
	ran := false
	if p.exits() && s.has("run_command") && g.chance(0.45) {
		run := fill(p.run, v)
		msgs = append(msgs, assistant(g.pick([]string{"Let me run it.", "Running it to check.", ""}), call("run_command", map[string]string{"command": run})))
		msgs = append(msgs, toolResult(p.wantOutput(v)))
		ran = true
	}
	summary := fmt.Sprintf(g.pick([]string{
		"I created %s, %s program that %s.", "Done! %s is %s program that %s.", "%s is ready: %s program that %s.",
	}), "`"+p.file+"`", aLang(p.lang), fill(p.desc, v))
	if ran {
		summary += " It runs and prints the expected output."
	} else if p.run != "" {
		summary += " Run it with `" + fill(p.run, v) + "`."
	} else {
		summary += " " + fill(p.explain, v)
	}
	return append(msgs, assistant(summary))
}

func (g *Generator) planApp(s setup) []chatfmt.Message {
	p, v := g.program()
	steps := []string{
		fmt.Sprintf("Create `%s` with %s program that %s.", p.file, aLang(p.lang), fill(p.desc, v)),
	}
	if p.lang == "go" {
		steps = append(steps, "Keep everything in package main so it runs with go run.")
	}
	if p.run != "" {
		steps = append(steps, "Run it with `"+fill(p.run, v)+"` and check the output.")
	} else {
		steps = append(steps, "Open `"+p.file+"` in a browser and check it.")
	}
	var b strings.Builder
	b.WriteString(g.pick([]string{"Here is the plan:", "Plan:", "This is how I would do it:"}))
	for i, st := range steps {
		fmt.Fprintf(&b, "\n%d. %s", i+1, st)
	}
	b.WriteString("\n\nSwitch to build mode and I will write the files.")
	return []chatfmt.Message{user(g.askForProgram(p, v, true)), assistant(b.String())}
}

func (g *Generator) readExplain(s setup) []chatfmt.Message {
	p, v := g.program()
	code := fill(p.code, v)
	q := fmt.Sprintf(g.pick([]string{
		"what does %s do?", "explain %s", "can you read %s and tell me what it does?", "what is in %s?", "summarize %s",
	}), p.file)
	return []chatfmt.Message{
		user(g.casing(q)),
		assistant("", call("read_file", map[string]string{"path": p.file})),
		toolResult(code),
		assistant(fmt.Sprintf("`%s` is %s program that %s. %s", p.file, aLang(p.lang), fill(p.desc, v), fill(p.explain, v))),
	}
}

// editOption is a placeholder a user may ask to change.
type editOption struct {
	key    string
	values []string // what to change it to
	asks   []string // %[1]s is the file, %[2]s the old value and %[3]s the new one
}

var editOptions = []editOption{
	{"greeting", names["greeting"], []string{"change the greeting in %[1]s to %[3]s", "in %[1]s, say %[3]s instead", "replace %[2]s with %[3]s in %[1]s"}},
	{"fn", []string{"compute", "doWork", "apply", "helper"}, []string{"rename the function %[2]s to %[3]s in %[1]s", "rename %[2]s to %[3]s in %[1]s"}},
	{"port", names["port"], []string{"use port %[3]s instead of %[2]s in %[1]s", "change the port in %[1]s to %[3]s"}},
}

// editFile changes a value everywhere the program uses it, with one edit_file call per line. It
// replaces whole lines because the value alone may also appear in unrelated places.
func (g *Generator) editFile(s setup) []chatfmt.Message {
	p, v := g.program()
	var opts []editOption
	for _, o := range editOptions {
		if strings.Contains(p.code, "{{"+o.key+"}}") {
			opts = append(opts, o)
		}
	}
	if len(opts) == 0 {
		return g.readExplain(s)
	}
	o := opts[g.r.IntN(len(opts))]
	old := v[o.key]
	repl := g.pick(slices.DeleteFunc(slices.Clone(o.values), func(x string) bool { return x == old }))
	edited := maps.Clone(v)
	edited[o.key] = repl

	// The request is not passed through casing: the model has to copy the new value from it.
	msgs := []chatfmt.Message{
		user(fmt.Sprintf(g.pick(o.asks), p.file, old, repl)),
		assistant("", call("read_file", map[string]string{"path": p.file})),
		toolResult(fill(p.code, v)),
	}
	for line := range strings.Lines(p.code) {
		if !strings.Contains(line, "{{"+o.key+"}}") {
			continue
		}
		line = strings.TrimSpace(line)
		msgs = append(msgs,
			assistant("", call("edit_file", map[string]string{"path": p.file, "old": fill(line, v), "new": fill(line, edited)})),
			toolResult("Edited "+p.file+"."),
		)
	}
	done := g.pick([]string{"Done. I replaced %[2]s with %[3]s in `%[1]s`.", "Updated `%[1]s`: %[2]s is now %[3]s."})
	return append(msgs, assistant(fmt.Sprintf(done, p.file, old, repl)))
}

var fileSets = [][]string{
	{"main.go", "go.mod", "README.md"},
	{"index.html", "style.css", "app.js"},
	{"todo.py", "todo.txt"},
	{"main.go", "main_test.go", "go.mod", "Makefile"},
	{"server.py", "requirements.txt", "README.md", "static/"},
	{"package.json", "index.js", "README.md", "src/"},
}

func (g *Generator) listFiles(s setup) []chatfmt.Message {
	files := fileSets[g.r.IntN(len(fileSets))]
	q := g.pick([]string{"what files are here?", "list the files", "what's in this folder?", "show me the project files", "which files do we have?"})
	return []chatfmt.Message{
		user(g.casing(q)),
		assistant("", call("list_files", map[string]string{"path": "."})),
		toolResult(strings.Join(files, "\n")),
		assistant(fmt.Sprintf("There are %d entries: %s.", len(files), strings.Join(files, ", "))),
	}
}

var commandCases = []struct{ ask, cmd, out, answer string }{
	{"run the tests", "go test ./...", "ok  \texample\t0.012s", "All tests pass."},
	{"run the go tests", "go test ./...", "--- FAIL: TestAdd (0.00s)\n    main_test.go:9: got 3, want 4\nFAIL", "One test fails: TestAdd expected 4 but got 3. The bug is probably in the add function."},
	{"build the project", "go build ./...", "", "The build succeeded with no errors."},
	{"what version of go is installed?", "go version", "go version go1.27.5 windows/amd64", "Go 1.27.5 is installed."},
	{"run main.go", "go run main.go", "Hello, world!", "It printed: Hello, world!"},
	{"format the code", "gofmt -w .", "", "Formatted all Go files with gofmt."},
	{"run the python script", "python main.py", "Traceback (most recent call last):\n  File \"main.py\", line 3\nNameError: name 'x' is not defined", "The script fails: x is used on line 3 before it is defined."},
	{"check git status", "git status --short", " M main.go\n?? notes.txt", "main.go is modified and notes.txt is new and untracked."},
}

func (g *Generator) runCommand(s setup) []chatfmt.Message {
	c := commandCases[g.r.IntN(len(commandCases))]
	out := c.out
	if out == "" {
		out = "(no output)"
	}
	return []chatfmt.Message{
		user(g.casing(c.ask)),
		assistant("", call("run_command", map[string]string{"command": c.cmd})),
		toolResult(out),
		assistant(c.answer),
	}
}

func (g *Generator) useSkill(s setup) []chatfmt.Message {
	d := s.skills[g.r.IntN(len(s.skills))]
	ask := g.pick(d.asks)
	return []chatfmt.Message{
		user(ask),
		assistant("", call("skill", map[string]string{"name": d.name})),
		toolResult(d.body),
		assistant(d.answer(ask)),
	}
}

func (g *Generator) useMCP(s setup) []chatfmt.Message {
	m := s.mcp[g.r.IntN(len(s.mcp))]
	vals := make([]string, len(m.params))
	anyVals := make([]any, len(m.params))
	args := map[string]string{}
	for i, p := range m.params {
		vals[i] = g.pick(m.values[p])
		anyVals[i] = vals[i]
		args[p] = vals[i]
	}
	result, answer := m.result(vals), m.answer(vals)
	if g.chance(0.1) {
		// Tools fail sometimes; the model should report it plainly.
		result = "error: " + m.server + " server is not responding"
		answer = fmt.Sprintf("The %s tool failed: the %s server is not responding. Try again later or check the MCP server.", m.fullName(), m.server)
	}
	return []chatfmt.Message{
		user(fmt.Sprintf(g.pick(m.asks), anyVals...)),
		assistant("", call(m.fullName(), args)),
		toolResult(result),
		assistant(answer),
	}
}
