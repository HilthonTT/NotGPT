package synth

import (
	"fmt"
	"strings"
	"testing"
)

// TestMCPTools checks that every parameter has values and appears in every request.
func TestMCPTools(t *testing.T) {
	for _, m := range mcpTools {
		vals := make([]string, len(m.params))
		args := make([]any, len(m.params))
		for i, p := range m.params {
			if len(m.values[p]) == 0 {
				t.Fatalf("%s: no values for %q", m.fullName(), p)
			}
			vals[i] = m.values[p][0]
			args[i] = vals[i]
		}
		for _, ask := range m.asks {
			got := fmt.Sprintf(ask, args...)
			for _, v := range vals {
				if !strings.Contains(got, v) {
					t.Errorf("%s: request %q does not mention %q", m.fullName(), got, v)
				}
			}
		}
		for _, text := range []string{m.result(vals), m.answer(vals)} {
			if text == "" || strings.Contains(text, "%!") {
				t.Errorf("%s: bad text %q", m.fullName(), text)
			}
		}
	}
}

// TestSkillAnswers checks that requests get the answer meant for them.
func TestSkillAnswers(t *testing.T) {
	for ask, want := range map[string]string{
		"commit message for fixing the crash on startup": "fix: ",
		"write a commit message for updating the readme": "docs: ",
		"write a readme for the web server":              "# Web Server",
		"how do we name things in go here?":              "short, clear names",
		"eli5: what is the internet?":                    "The internet",
		"sql to count products per category":             "GROUP BY category",
	} {
		found := false
		for _, d := range skills {
			for _, a := range d.asks {
				if a == ask {
					found = true
					if got := d.answer(ask); !strings.Contains(got, want) {
						t.Errorf("%s: answer to %q is %q, want it to contain %q", d.name, ask, got, want)
					}
				}
			}
		}
		if !found {
			t.Errorf("no skill is asked %q", ask)
		}
	}
}
