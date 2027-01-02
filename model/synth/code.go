package synth

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"notgpt/model/chatfmt"
)

// casing varies how users type: lower case, no punctuation. Typos are not modelled.
func (g *Generator) casing(s string) string {
	switch g.r.IntN(4) {
	case 0:
		return strings.ToLower(s)
	case 1:
		return strings.TrimRight(strings.ToLower(s), "?.!")
	case 2:
		if s != "" {
			return strings.ToUpper(s[:1]) + s[1:]
		}
	}
	return s
}

// program picks a program and the values for its placeholders.
func (g *Generator) program() (program, map[string]string) {
	p := programs[g.r.IntN(len(programs))]
	v := make(map[string]string, len(names))
	// Sorted, because map order would make the output differ between runs with the same seed.
	for _, k := range slices.Sorted(maps.Keys(names)) {
		v[k] = g.pick(p.options(k))
	}
	return p, v
}

// askForProgram words a request for p: to create it in a file, or only to show the code.
func (g *Generator) askForProgram(p program, v map[string]string, create bool) string {
	task := g.pick(p.task)
	lang := langName(p.lang)
	desc := fill(p.desc, v)
	var forms []string
	if create {
		forms = []string{
			"create a %[1]s in %[2]s", "make a %[1]s in %[2]s", "build me a %[1]s in %[2]s",
			"can you create a %[1]s using %[2]s?", "write %[4]s %[1]s and save it", "I want a %[1]s in %[2]s",
			"please make a simple %[1]s with %[2]s", "set up %[4]s %[1]s for me",
			"create %[4]s program that %[3]s", "make %[4]s file that %[3]s",
		}
	} else {
		forms = []string{
			"write a %[1]s in %[2]s", "show me a %[1]s in %[2]s", "how do I write a %[1]s in %[2]s?",
			"can you write %[4]s %[1]s?", "give me %[2]s code for a %[1]s", "write %[4]s program that %[3]s",
			"what does a %[1]s look like in %[2]s?", "I need %[2]s code that %[3]s",
		}
	}
	return g.casing(fmt.Sprintf(g.pick(forms), task, lang, desc, aLang(p.lang)))
}

func (g *Generator) codeAnswer(s setup) []chatfmt.Message {
	p, v := g.program()
	code := fill(p.code, v)
	intro := g.pick([]string{
		"Here is %[1]s %[3]s:", "Sure! Here's %[1]s %[3]s:", "Here's a simple %[2]s %[3]s:", "This %[2]s %[3]s does the job:",
	})
	text := fmt.Sprintf(intro, aLang(p.lang), langName(p.lang), g.pick(p.task)) + "\n\n" + codeBlock(p.lang, code) + "\n\n" + fill(p.explain, v)
	if p.run != "" && g.chance(0.6) {
		text += " Save it as " + p.file + " and run it with `" + fill(p.run, v) + "`."
	}
	return []chatfmt.Message{user(g.askForProgram(p, v, false)), assistant(text)}
}
