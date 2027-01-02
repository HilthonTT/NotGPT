package synth

import "strings"

// skillDef is a small instruction set with a deterministic way to follow it.
type skillDef struct {
	name, desc, body string
	asks             []string
	answer           func(ask string) string
}

// skills are the skills a conversation can offer.
var skills = []skillDef{
	{
		name: "commit-message", desc: "Write git commit messages in the conventional commits style.",
		body: "# Commit messages\nFormat: <type>: <summary>\nTypes: feat, fix, docs, refactor, test.\nKeep the summary under 60 characters, lower case, no period.",
		asks: []string{"write a commit message for adding a login page", "commit message for fixing the crash on startup", "write a commit message for updating the readme", "give me a commit message for adding tests to the parser"},
		answer: func(ask string) string {
			switch {
			case strings.Contains(ask, "fix"):
				return "fix: crash on startup"
			case strings.Contains(ask, "readme"):
				return "docs: update readme"
			case strings.Contains(ask, "tests"):
				return "test: add parser tests"
			}
			return "feat: add login page"
		},
	},
	{
		name: "go-style", desc: "House style for Go code: naming, errors and tests.",
		body: "# Go style\n- Use short, clear names (i, n, err).\n- Return errors, never panic in libraries.\n- Wrap errors with fmt.Errorf(\"context: %w\", err).\n- Table-driven tests.",
		asks: []string{"how should I handle errors in our go code?", "what's our go style for errors?", "how do we name things in go here?"},
		answer: func(ask string) string {
			if strings.Contains(ask, "name") {
				return "Following the go-style skill: use short, clear names like i, n and err."
			}
			return "Following the go-style skill: return errors instead of panicking, and wrap them with fmt.Errorf(\"context: %w\", err)."
		},
	},
	{
		name: "readme-writer", desc: "Write a README for a small project.",
		body: "# README\nSections: title, one-line description, Usage with the run command, License.",
		asks: []string{"write a readme for my todo app", "make a README for this calculator", "write a readme for the web server"},
		answer: func(ask string) string {
			name := "Todo App"
			run := "go run main.go add \"buy milk\""
			if strings.Contains(ask, "calculator") {
				name, run = "Calculator", "go run main.go 6 x 7"
			} else if strings.Contains(ask, "server") {
				name, run = "Web Server", "go run main.go"
			}
			return "# " + name + "\n\nA small " + strings.ToLower(name) + " written in Go.\n\n## Usage\n\n" + codeBlock("", run) + "\n\n## License\n\nMIT"
		},
	},
	{
		name: "code-review", desc: "Review code for bugs and style issues.",
		body: "# Code review\nList problems as bullet points: bug first, then style. End with a one-line verdict.",
		asks: []string{"review this: func div(a, b int) int { return a / b }", "can you review: for i := 0; i <= len(xs); i++ { fmt.Println(xs[i]) }"},
		answer: func(ask string) string {
			if strings.Contains(ask, "div") {
				return "- Bug: dividing by zero panics when b is 0; return an error instead.\n- Style: fine otherwise.\nVerdict: fix the zero check."
			}
			return "- Bug: i <= len(xs) reads past the end; use i < len(xs).\n- Style: prefer for _, x := range xs.\nVerdict: off-by-one, easy fix."
		},
	},
	{
		name: "explain-like-five", desc: "Explain technical ideas in very simple words.",
		body: "# Explain like I'm five\nUse short sentences, everyday comparisons and no jargon.",
		asks: []string{"explain like I'm five what a server is", "eli5: what is the internet?", "explain to a kid what a database is"},
		answer: func(ask string) string {
			switch {
			case strings.Contains(ask, "internet"):
				return "The internet is like roads between computers. Messages drive along the roads to reach other computers."
			case strings.Contains(ask, "database"):
				return "A database is like a big toy box with labels, so you can find any toy fast."
			}
			return "A server is a computer that waits for questions and sends back answers, like a librarian."
		},
	},
	{
		name: "sql-helper", desc: "Write simple SQL queries.",
		body: "# SQL\nUse uppercase keywords. Always name columns; never SELECT *.",
		asks: []string{"write sql to get all users older than 30", "sql query for the 10 newest orders", "sql to count products per category"},
		answer: func(ask string) string {
			switch {
			case strings.Contains(ask, "orders"):
				return codeBlock("sql", "SELECT id, total, created_at FROM orders ORDER BY created_at DESC LIMIT 10;")
			case strings.Contains(ask, "count"):
				return codeBlock("sql", "SELECT category, COUNT(id) AS products FROM products GROUP BY category;")
			}
			return codeBlock("sql", "SELECT id, name, age FROM users WHERE age > 30;")
		},
	},
}
