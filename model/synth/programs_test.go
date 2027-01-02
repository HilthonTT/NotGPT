package synth

import (
	"go/ast"
	"go/format"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"maps"
	"strings"
	"testing"
)

func TestFill(t *testing.T) {
	tests := []struct {
		name string
		in   string
		vars map[string]string
		want string
	}{
		{"repeated", "{{a}} {{b}} {{a}}", map[string]string{"a": "x", "b": "y"}, "x y x"},
		{"unknown kept", "{{a}} {{b}}", map[string]string{"a": "x"}, "x {{b}}"},
		{"no vars", "{{a}}", nil, "{{a}}"},
		{"values not refilled", "{{a}} {{b}}", map[string]string{"a": "{{b}}", "b": "{{a}}"}, "{{b}} {{a}}"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Map order is random, so repeat to catch a result that depends on it.
			for range 50 {
				if got := fill(tt.in, tt.vars); got != tt.want {
					t.Fatalf("fill(%q) = %q, want %q", tt.in, got, tt.want)
				}
			}
		})
	}
}

func TestLangName(t *testing.T) {
	for lang, want := range map[string]string{
		"go": "Go", "python": "Python", "javascript": "JavaScript", "html": "HTML", "rust": "rust",
	} {
		if got := langName(lang); got != want {
			t.Errorf("langName(%q) = %q, want %q", lang, got, want)
		}
	}
}

// variants returns placeholder values for p that together use every option of every placeholder.
func variants(p program) []map[string]string {
	base := map[string]string{}
	for key := range names {
		base[key] = p.options(key)[0]
	}
	all := []map[string]string{base}
	for key := range base {
		if !strings.Contains(p.code, "{{"+key+"}}") {
			continue
		}
		for _, opt := range p.options(key)[1:] {
			v := maps.Clone(base)
			v[key] = opt
			all = append(all, v)
		}
	}
	return all
}

// TestProgramsFilled checks that no template uses a placeholder without a value.
func TestProgramsFilled(t *testing.T) {
	for _, p := range programs {
		// Generator.program only fills the shared names, so a program cannot add a key.
		for key := range p.names {
			if _, ok := names[key]; !ok {
				t.Errorf("%s %s: placeholder %q is not in names", p.lang, p.task[0], key)
			}
		}
		for _, v := range variants(p) {
			for _, text := range []string{p.code, p.desc, p.run, p.explain} {
				for key := range v {
					text = strings.ReplaceAll(text, "{{"+key+"}}", "")
				}
				if strings.Contains(text, "{{") {
					t.Errorf("%s %s: unfilled placeholder in %q", p.lang, p.task[0], text)
				}
			}
			if out := p.wantOutput(v); strings.Contains(out, "{{") {
				t.Errorf("%s %s: unfilled placeholder in output %q", p.lang, p.task[0], out)
			}
		}
		if p.exits() != (p.output != "") {
			t.Errorf("%s %s: a program needs output exactly when it can be run", p.lang, p.task[0])
		}
	}
}

// TestGoProgramsCompile type-checks the Go templates with every name they can be given.
func TestGoProgramsCompile(t *testing.T) {
	fset := token.NewFileSet()
	conf := types.Config{Importer: importer.ForCompiler(fset, "gc", nil)}
	for _, p := range goPrograms {
		for _, v := range variants(p) {
			code := fill(p.code, v)
			file, err := parser.ParseFile(fset, p.file, code, 0)
			if err == nil {
				_, err = conf.Check("main", fset, []*ast.File{file}, nil)
			}
			if err != nil {
				t.Errorf("%s: %v\n%s", p.task[0], err, code)
				continue
			}
			if formatted, err := format.Source([]byte(code)); err != nil || string(formatted) != code {
				t.Errorf("%s is not gofmt-formatted (%v):\n%s", p.task[0], err, code)
			}
		}
	}
}

func TestWantOutput(t *testing.T) {
	for output, want := range map[string]string{
		"{{n}}! = {{factorial}}": "7! = 5040",
		"{{fizzbuzz}}":           "1\n2\nFizz\n4\nBuzz\nFizz\n7",
		"{{fibonacci}}":          "0 1 1 2 3 5 8",
		"{{countdown}}":          "7\n6\n5\n4\n3\n2\n1",
		"{{prime}}":              "true",
		"{{fahrenheit}}":         "44.6",
	} {
		if got := (program{output: output}).wantOutput(map[string]string{"n": "7"}); got != want {
			t.Errorf("wantOutput of %q = %q, want %q", output, got, want)
		}
	}
}
