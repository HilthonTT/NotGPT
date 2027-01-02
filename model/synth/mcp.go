package synth

import (
	"fmt"
	"strings"

	"notgpt/model/chatfmt"
)

// mcpTool imitates a tool exposed by an MCP server. The TUI names MCP tools <server>_<tool>, so
// the model learns to pick a tool by matching its name and description to the request and to copy
// argument values from the user's message.
type mcpTool struct {
	server, name, desc string
	params             []string
	values             map[string][]string
	asks               []string // %[1]s.. are the values in params order
	result             func(v []string) string
	answer             func(v []string) string
}

func (m mcpTool) fullName() string { return m.server + "_" + m.name }

func (m mcpTool) tool() chatfmt.Tool {
	t := chatfmt.Tool{Name: m.fullName(), Description: m.desc}
	for _, p := range m.params {
		t.Params = append(t.Params, chatfmt.Param{Name: p, Required: true})
	}
	return t
}

// mcpTools are the MCP tools a conversation can offer.
var mcpTools = []mcpTool{
	{
		server: "weather", name: "forecast", desc: "Get the weather forecast for a city.",
		params: []string{"city"}, values: map[string][]string{"city": {"Brussels", "Paris", "Tokyo", "London", "New York", "Berlin", "Lisbon", "Oslo"}},
		asks: []string{"what's the weather in %[1]s?", "will it rain in %[1]s?", "weather forecast for %[1]s", "how warm is it in %[1]s today?"},
		result: func(v []string) string {
			return fmt.Sprintf(`{"city":"%s","today":"light rain, 11°C","tomorrow":"sunny, 14°C"}`, v[0])
		},
		answer: func(v []string) string {
			return fmt.Sprintf("In %s it's light rain and 11°C today, and tomorrow will be sunny at 14°C.", v[0])
		},
	},
	{
		server: "github", name: "search_repos", desc: "Search GitHub repositories.",
		params: []string{"query"}, values: map[string][]string{"query": {"tui framework go", "bubble tea", "markdown parser", "http router", "tiny llm"}},
		asks: []string{"find github repos for %[1]s", "search github for %[1]s", "are there any repos about %[1]s?"},
		result: func(v []string) string {
			slug := strings.ReplaceAll(v[0], " ", "-")
			return fmt.Sprintf(`[{"name":"awesome/%s","stars":1520},{"name":"dev/%s-lite","stars":310}]`, slug, slug)
		},
		answer: func(v []string) string {
			slug := strings.ReplaceAll(v[0], " ", "-")
			return fmt.Sprintf("I found two: awesome/%s (1520 stars) and dev/%s-lite (310 stars).", slug, slug)
		},
	},
	{
		server: "notes", name: "create", desc: "Create a note with a title and text.",
		params: []string{"title", "text"}, values: map[string][]string{"title": {"groceries", "ideas", "meeting", "todo"}, "text": {"buy milk and eggs", "build a tiny llm", "call Sam at 3pm", "fix the login bug"}},
		asks:   []string{"make a note called %[1]s: %[2]s", "create a note titled %[1]s that says %[2]s", "save a note %[1]s with %[2]s"},
		result: func(v []string) string { return fmt.Sprintf(`{"id":"note_%d","title":"%s"}`, len(v[1])*7, v[0]) },
		answer: func(v []string) string { return fmt.Sprintf("Saved the note \"%s\".", v[0]) },
	},
	{
		server: "calendar", name: "list_events", desc: "List calendar events on a date.",
		params: []string{"date"}, values: map[string][]string{"date": {"today", "tomorrow", "2026-03-14", "monday", "friday"}},
		asks: []string{"what's on my calendar %[1]s?", "do I have meetings %[1]s?", "list my events for %[1]s"},
		result: func(v []string) string {
			return `[{"time":"09:30","title":"Standup"},{"time":"14:00","title":"Design review"}]`
		},
		answer: func(v []string) string {
			return fmt.Sprintf("For %s you have two events: Standup at 09:30 and Design review at 14:00.", v[0])
		},
	},
	{
		server: "time", name: "now", desc: "Get the current time in a timezone.",
		params: []string{"timezone"}, values: map[string][]string{"timezone": {"Europe/Brussels", "UTC", "Asia/Tokyo", "America/New_York"}},
		asks:   []string{"what time is it in %[1]s?", "current time in %[1]s", "tell me the time in %[1]s"},
		result: func(v []string) string { return fmt.Sprintf(`{"timezone":"%s","time":"16:42"}`, v[0]) },
		answer: func(v []string) string { return fmt.Sprintf("It's 16:42 in %s.", v[0]) },
	},
	{
		server: "db", name: "query", desc: "Run a read-only SQL query on the app database.",
		params: []string{"sql"}, values: map[string][]string{"sql": {"SELECT COUNT(*) FROM users", "SELECT name FROM products LIMIT 3"}},
		asks: []string{"run this query: %[1]s", "query the database: %[1]s", "can you run %[1]s?"},
		result: func(v []string) string {
			if strings.Contains(v[0], "COUNT") {
				return `[{"count":1284}]`
			}
			return `[{"name":"Lamp"},{"name":"Desk"},{"name":"Chair"}]`
		},
		answer: func(v []string) string {
			if strings.Contains(v[0], "COUNT") {
				return "There are 1284 users."
			}
			return "The first three products are Lamp, Desk and Chair."
		},
	},
	{
		server: "web", name: "fetch", desc: "Fetch a web page and return its text.",
		params: []string{"url"}, values: map[string][]string{"url": {"https://go.dev", "https://example.com", "https://charm.sh"}},
		asks:   []string{"what's on %[1]s?", "fetch %[1]s", "summarize the page %[1]s"},
		result: func(v []string) string { return "Title: Example\nThis domain is for use in documentation examples." },
		answer: func(v []string) string {
			return fmt.Sprintf("%s says it is an example page meant for use in documentation.", v[0])
		},
	},
	{
		server: "jira", name: "get_issue", desc: "Get a Jira issue by key.",
		params: []string{"key"}, values: map[string][]string{"key": {"APP-12", "WEB-301", "CORE-7"}},
		asks: []string{"what is %[1]s about?", "look up issue %[1]s", "show me ticket %[1]s"},
		result: func(v []string) string {
			return fmt.Sprintf(`{"key":"%s","summary":"Login button does nothing","status":"In Progress"}`, v[0])
		},
		answer: func(v []string) string {
			return fmt.Sprintf("%s is \"Login button does nothing\" and it is In Progress.", v[0])
		},
	},
}
