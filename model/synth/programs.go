package synth

import (
	"fmt"
	"math/big"
	"slices"
	"strconv"
	"strings"
)

// program is a small app the model learns to write. Code uses {{name}}-style placeholders that
// the generator fills with varied identifiers so the model learns patterns, not one fixed string.
type program struct {
	task    []string // ways to name the task ("todo list app", "todo app")
	desc    string   // what it does, finishing "a program that ..."
	lang    string
	file    string
	run     string // the command that runs it; empty for web pages
	output  string // what run prints; see wantOutput
	waits   bool   // waits for input or serves forever, so run_command would not return
	code    string
	explain string
	names   map[string][]string // placeholder values used instead of the shared names
}

// programs are all templates; each language lives in its own programs_<lang>.go file.
var programs = slices.Concat(goPrograms, pythonPrograms, webPrograms)

// names are the values each placeholder can take, unless a program has its own.
var names = map[string][]string{
	"greeting": {"Hello", "Hi", "Hey", "Greetings", "Howdy", "Hallo", "Bonjour"},
	"n":        {"5", "7", "10", "12", "15", "20", "25", "30", "50", "100"},
	"port":     {"8080", "3000", "8000", "9000", "5000"},
	"handler":  {"hello", "handler", "home", "index", "greet"},
	"Handler":  {"Handler", "Hello", "Greeter", "Home"},
	"fn":       {"convert", "compute", "calc", "solve", "run", "check"},
	"file":     {"todoFile", "fileName", "path", "store", "dbFile"},
	"result":   {"result", "res", "answer", "out", "value"},
	"secret":   {"secret", "target", "number", "answer"},
	"left":     {"left", "n", "i", "seconds"},
	"count":    {"count", "total", "words", "counter", "n"},
	"items":    {"items", "notes", "store", "list"},
	"Title":    {"My Page", "Welcome", "Hello There", "My Homepage", "NotGPT Demo"},
}

// options returns the values the placeholder key can take in p.
func (p program) options(key string) []string {
	if own, ok := p.names[key]; ok {
		return own
	}
	return names[key]
}

// exits reports whether p has a command that runs to the end without input.
func (p program) exits() bool { return p.run != "" && !p.waits }

// computed are extra placeholders for a program's output, worked out from {{n}}.
var computed = map[string]func(n int) string{
	"fizzbuzz": func(n int) string {
		return joinRange(1, n, "\n", func(i int) string {
			switch {
			case i%15 == 0:
				return "FizzBuzz"
			case i%3 == 0:
				return "Fizz"
			case i%5 == 0:
				return "Buzz"
			}
			return strconv.Itoa(i)
		})
	},
	"fibonacci": func(n int) string {
		a, b := 0, 1
		return joinRange(1, n, " ", func(int) string {
			s := strconv.Itoa(a)
			a, b = b, a+b
			return s
		})
	},
	"countdown": func(n int) string {
		return joinRange(1, n, "\n", func(i int) string { return strconv.Itoa(n + 1 - i) })
	},
	"factorial": func(n int) string {
		f := 1
		for i := 2; i <= n; i++ {
			f *= i
		}
		return strconv.Itoa(f)
	},
	"prime":      func(n int) string { return strconv.FormatBool(big.NewInt(int64(n)).ProbablyPrime(0)) },
	"fahrenheit": func(n int) string { return fmt.Sprintf("%.1f", float64(n)*9/5+32) },
}

// joinRange joins f(from) to f(to) with sep.
func joinRange(from, to int, sep string, f func(int) string) string {
	var parts []string
	for i := from; i <= to; i++ {
		parts = append(parts, f(i))
	}
	return strings.Join(parts, sep)
}

// wantOutput returns what p prints when its placeholders are filled with vars.
func (p program) wantOutput(vars map[string]string) string {
	out := p.output
	for key, compute := range computed {
		if placeholder := "{{" + key + "}}"; strings.Contains(out, placeholder) {
			n, _ := strconv.Atoi(vars["n"]) // every option for n is a number
			out = strings.ReplaceAll(out, placeholder, compute(n))
		}
	}
	return fill(out, vars)
}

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

// aLang is langName with its article: "a Go", "an HTML".
func aLang(lang string) string {
	if lang == "html" {
		return "an HTML"
	}
	return "a " + langName(lang)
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

const fence = "```"

// codeBlock wraps code in a Markdown code fence.
func codeBlock(lang, code string) string {
	return fence + lang + "\n" + strings.TrimRight(code, "\n") + "\n" + fence
}
