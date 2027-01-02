package common

import (
	"errors"
	"flag"
	"os"
	"strings"
	"testing"
)

// clearEnv unsets the variables LoadConfig reads, whatever the machine running the tests has set.
func clearEnv(t *testing.T) {
	t.Helper()
	for _, entry := range os.Environ() {
		if name, _, _ := strings.Cut(entry, "="); strings.HasPrefix(name, "NOTGPT_") {
			t.Setenv(name, "")
		}
	}
}

func TestLoadConfig(t *testing.T) {
	defaults := Config{
		Addr: "127.0.0.1:7777", DataDir: "workspace/server", ModelsDir: "workspace/models",
		AuthMode: "required", MaxTokens: 384,
	}
	with := func(change func(*Config)) Config {
		c := defaults
		change(&c)
		return c
	}
	tests := []struct {
		name string
		env  map[string]string
		args []string
		want Config
	}{
		{"defaults", nil, nil, defaults},
		{"environment", map[string]string{"NOTGPT_ADDR": ":80", "NOTGPT_MAX_TOKENS": "50"}, nil,
			with(func(c *Config) { c.Addr, c.MaxTokens = ":80", 50 })},
		{"flag over environment", map[string]string{"NOTGPT_AUTH": "required"}, []string{"-auth", "none"},
			with(func(c *Config) { c.AuthMode = "none" })},
		{"origin with a slash", nil, []string{"-cors-origin", "http://localhost:3000/"},
			with(func(c *Config) { c.CORSOrigin = "http://localhost:3000" })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			got, err := LoadConfig(tt.args)
			if err != nil || got != tt.want {
				t.Errorf("got %+v, %v\nwant %+v", got, err, tt.want)
			}
		})
	}
}

func TestLoadConfigRefuses(t *testing.T) {
	tests := []struct {
		name string
		env  map[string]string
		args []string
		want string // part of the error
	}{
		{"unknown auth mode", nil, []string{"-auth", "off"}, `"off"`},
		{"unknown auth mode in environment", map[string]string{"NOTGPT_AUTH": "None"}, nil, `"None"`},
		{"number in environment", map[string]string{"NOTGPT_MAX_TOKENS": "1k"}, nil, "NOTGPT_MAX_TOKENS"},
		{"no tokens", nil, []string{"-max-tokens", "0"}, "max-tokens"},
		{"address without port", nil, []string{"-addr", "localhost"}, "addr"},
		{"empty address", nil, []string{"-addr", ""}, "addr"},
		{"stray argument", nil, []string{"none", "-auth", "none"}, `"none"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearEnv(t)
			for k, v := range tt.env {
				t.Setenv(k, v)
			}
			if got, err := LoadConfig(tt.args); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("got %+v, %v, want an error with %q", got, err, tt.want)
			}
		})
	}
}

func TestLoadConfigHelp(t *testing.T) {
	clearEnv(t)
	if _, err := LoadConfig([]string{"-h"}); !errors.Is(err, flag.ErrHelp) {
		t.Errorf("got %v, want flag.ErrHelp", err)
	}
}
