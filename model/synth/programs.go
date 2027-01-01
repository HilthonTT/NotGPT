package synth

import "strings"

// program is a small app the model learns to write. Code uses {{name}}-style placeholders that
// the generator fills with varied identifiers so the model learns patterns, not one fixed string.
type program struct {
	task    []string // ways to name the task ("todo list app", "todo app")
	desc    string   // what it does, finishing "a program that ..."
	lang    string
	file    string
	run     string
	output  string
	code    string
	explain string
}

// TODO: add programs
var programs = []program{}

// langName is how a program's lang is written in prose. Unknown languages come back unchanged.
func langName(lang string) string {
	switch lang {
	case "go":
		return "Go"
	case "python":
		return "Python"
	case "javascript":
		return "JavaScript"
	case "html":
		return "HTML"
	}
	return lang
}

// fill replaces each {{key}} in s with vars[key]. It makes a single pass, so a value that itself
// contains a placeholder is left alone and the result does not depend on map order. Placeholders
// with no entry in vars are kept as they are.
func fill(s string, vars map[string]string) string {
	pairs := make([]string, 0, 2*len(vars))
	for k, v := range vars {
		pairs = append(pairs, "{{"+k+"}}", v)
	}
	return strings.NewReplacer(pairs...).Replace(s)
}
