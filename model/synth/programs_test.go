package synth

import "testing"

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
