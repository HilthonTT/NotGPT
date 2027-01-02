package common

import (
	"flag"
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"
)

// The values of Config.AuthMode.
const (
	AuthRequired = "required" // accounts and tokens
	AuthNone     = "none"     // a single local user; anyone who can reach the server is that user
)

// Config is the server configuration, from flags with environment-variable defaults.
type Config struct {
	Addr         string
	DataDir      string
	ModelsDir    string
	DefaultModel string
	AuthMode     string // AuthRequired or AuthNone
	MaxTokens    int    // default limit per reply
	CORSOrigin   string // empty allows no browser clients
}

// LoadConfig reads and checks the configuration. args are the command-line arguments without the
// program name. It returns flag.ErrHelp if they ask for help.
func LoadConfig(args []string) (Config, error) {
	maxTokens, err := envInt("NOTGPT_MAX_TOKENS", 384)
	if err != nil {
		return Config{}, err
	}
	var c Config
	fs := flag.NewFlagSet("notgpt-server", flag.ContinueOnError)
	fs.StringVar(&c.Addr, "addr", env("NOTGPT_ADDR", "127.0.0.1:7777"), "listen address")
	fs.StringVar(&c.DataDir, "data", env("NOTGPT_DATA", "workspace/server"), "where users and conversations are stored")
	fs.StringVar(&c.ModelsDir, "models", env("NOTGPT_MODELS", "workspace/models"), "directory of exported .ngpt models")
	fs.StringVar(&c.DefaultModel, "model", env("NOTGPT_MODEL", ""), "default model id (file name without .ngpt)")
	fs.StringVar(&c.AuthMode, "auth", env("NOTGPT_AUTH", AuthRequired), "required: accounts and tokens; none: single local user")
	fs.IntVar(&c.MaxTokens, "max-tokens", maxTokens, "default maximum tokens per reply")
	fs.StringVar(&c.CORSOrigin, "cors-origin", env("NOTGPT_CORS_ORIGIN", ""), "allowed CORS origin for browser clients")
	if err := fs.Parse(args); err != nil {
		return Config{}, err
	}
	if fs.NArg() > 0 {
		// Parsing stops at the first argument that is not a flag, so the flags after it were ignored.
		return Config{}, fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	// Browsers send an origin without a trailing slash.
	c.CORSOrigin = strings.TrimRight(c.CORSOrigin, "/")
	if err := c.validate(); err != nil {
		return Config{}, err
	}
	return c, nil
}

func (c Config) validate() error {
	if _, _, err := net.SplitHostPort(c.Addr); err != nil {
		return fmt.Errorf("addr must be host:port: %w", err)
	}
	if c.AuthMode != AuthRequired && c.AuthMode != AuthNone {
		return fmt.Errorf("auth must be %q or %q, not %q", AuthRequired, AuthNone, c.AuthMode)
	}
	if c.MaxTokens < 1 {
		return fmt.Errorf("max-tokens must be at least 1, not %d", c.MaxTokens)
	}
	return nil
}

// env returns an environment variable, or def if it is unset or empty.
func env(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

// envInt is env for a number.
func envInt(name string, def int) (int, error) {
	v := os.Getenv(name)
	if v == "" {
		return def, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("%s must be a whole number, not %q", name, v)
	}
	return n, nil
}
