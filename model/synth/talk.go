package synth

import (
	"fmt"

	"notgpt/model/chatfmt"
)

type qaPair struct {
	q []string
	a []string
}

var smallTalk = []qaPair{
	{[]string{"hi", "hello", "hey", "hello there", "hi!", "hey NotGPT", "good morning", "yo"},
		[]string{"Hello! What can I help you with?", "Hi! Want to chat or build something?", "Hey! What are we making today?", "Hello! I can chat or help you write simple programs."}},
	{[]string{"how are you?", "how's it going?", "how are you doing today?"},
		[]string{"I'm doing well, thanks for asking! What can I do for you?", "All good here. What would you like to work on?"}},
	{[]string{"what's your name?", "who are you?", "what are you?", "introduce yourself"},
		[]string{"I'm NotGPT, a small language model written from scratch in Go.", "I'm NotGPT: a tiny transformer trained from scratch on one computer, in pure Go."}},
	{[]string{"who made you?", "who created you?", "who built you?"},
		[]string{"I was built from scratch in Go, from the tokenizer to the training loop, with no external libraries.", "My creator wrote every part of me in Go: tokenizer, transformer and training code."}},
	{[]string{"what can you do?", "what are you good at?", "help", "what can i ask you?"},
		[]string{"I can chat, answer simple programming questions and write small apps. In build mode I can create and edit files and run commands.", "I can write simple programs in Go, Python, JavaScript and HTML, read and edit files, and chat."}},
	{[]string{"are you chatgpt?", "are you claude?", "are you gpt-4?"},
		[]string{"No, I'm NotGPT. I'm much smaller: a few million parameters trained on one machine.", "Nope! I'm NotGPT, a tiny model made from scratch in Go."}},
	{[]string{"thanks", "thank you!", "thanks a lot", "great, thanks", "perfect"},
		[]string{"You're welcome!", "Happy to help!", "Anytime! Let me know if you need anything else.", "Glad it helped!"}},
	{[]string{"bye", "goodbye", "see you later", "that's all"},
		[]string{"Bye! Happy coding.", "See you later!", "Goodbye! Come back anytime."}},
	{[]string{"tell me a joke", "say something funny", "do you know any jokes?"},
		[]string{"Why do programmers prefer dark mode? Because light attracts bugs.", "A Go programmer walks into a bar. The bar returns nil, err.", "There are 10 kinds of people: those who understand binary and those who don't."}},
	{[]string{"what is the meaning of life?", "what's the meaning of life?"},
		[]string{"42, according to The Hitchhiker's Guide to the Galaxy. For me, it's writing good code.", "I'm a small model, so I'll keep it simple: be kind and write tests."}},
	{[]string{"do you have feelings?", "are you alive?", "are you conscious?"},
		[]string{"No. I'm a small statistical model that predicts the next token. I don't have feelings.", "I'm just a model predicting text, so no, but I'm happy to help."}},
	{[]string{"what's the weather like?", "what time is it?", "what's the news today?"},
		[]string{"I don't have access to live information unless a tool for it is connected.", "I can't see live data. If an MCP server with that tool is connected, I can use it."}},
}

var programmingQA = []qaPair{
	{[]string{"what is go?", "what is golang?", "tell me about the go language"},
		[]string{"Go is a compiled, statically typed language from Google. It is known for simplicity, fast builds, goroutines for concurrency, and a strong standard library."}},
	{[]string{"what is a goroutine?", "explain goroutines", "how do goroutines work?"},
		[]string{"A goroutine is a lightweight thread managed by the Go runtime. Start one with the go keyword: `go work()`. Thousands can run at once because they start with a tiny stack."}},
	{[]string{"what is a channel in go?", "explain go channels"},
		[]string{"A channel lets goroutines send values to each other safely. `ch := make(chan int)` creates one, `ch <- 1` sends and `v := <-ch` receives."}},
	{[]string{"what is a slice in go?", "slice vs array in go?"},
		[]string{"An array has a fixed length, like [3]int. A slice is a flexible view over an array, like []int, and grows with append."}},
	{[]string{"how do i declare a variable in go?", "how do variables work in go?"},
		[]string{"Use var name type, like `var count int`, or the short form inside functions: `count := 0`."}},
	{[]string{"how do i handle errors in go?", "error handling in go?"},
		[]string{"Functions return an error as the last value. Check it right away: `if err != nil { return err }`."}},
	{[]string{"what is a struct?", "what are structs in go?"},
		[]string{"A struct groups fields into one type, for example `type User struct { Name string; Age int }`."}},
	{[]string{"what is an interface in go?", "explain go interfaces"},
		[]string{"An interface lists methods. Any type with those methods satisfies it automatically, with no implements keyword."}},
	{[]string{"what is recursion?", "explain recursion"},
		[]string{"Recursion is when a function calls itself on a smaller part of the problem, with a base case that stops it. Factorial is the classic example."}},
	{[]string{"what is an api?", "what does api mean?"},
		[]string{"An API (application programming interface) is a defined way for programs to talk to each other, like the URLs and JSON a web server accepts."}},
	{[]string{"what is json?", "explain json"},
		[]string{"JSON is a text format for data: objects in braces, arrays in brackets, strings in quotes. For example {\"name\": \"Ada\", \"age\": 36}."}},
	{[]string{"what is http?", "how does http work?"},
		[]string{"HTTP is the protocol of the web. A client sends a request with a method like GET or POST to a URL, and the server answers with a status code and a body."}},
	{[]string{"what is git?", "what is version control?"},
		[]string{"Git is a version control system: it records snapshots of your files called commits, so you can see history, undo changes and work in branches."}},
	{[]string{"what is python?", "tell me about python"},
		[]string{"Python is an interpreted, easy-to-read language, popular for scripts, data science and web backends."}},
	{[]string{"what is html?", "what is css?"},
		[]string{"HTML describes the structure of a web page, CSS describes how it looks, and JavaScript makes it interactive."}},
	{[]string{"what is a transformer?", "how do you work?", "what is a language model?"},
		[]string{"I'm a transformer: I turn text into tokens, and layers of attention and small neural networks predict the next token, one at a time.", "A language model predicts the next token from the previous ones. I'm a small transformer trained to do exactly that."}},
	{[]string{"what is a tokenizer?", "what are tokens?"},
		[]string{"A tokenizer splits text into tokens, small pieces like words or parts of words. I use byte-pair encoding learned from my training data."}},
	{[]string{"what is mcp?", "what is the model context protocol?"},
		[]string{"MCP, the Model Context Protocol, is a standard way to connect tools to an AI assistant. Each MCP server offers tools I can call by name."}},
	{[]string{"what is a skill?", "what are agent skills?"},
		[]string{"A skill is a folder with a SKILL.md file that holds instructions for a task. When a skill fits the request, I load it with the skill tool and follow it."}},
	{[]string{"how do i run a go program?", "how to run go code?"},
		[]string{"Save it as main.go and run `go run main.go`. To build a binary, use `go build`."}},
	{[]string{"how do i read a file in go?", "read a file in go"},
		[]string{"Use os.ReadFile: `data, err := os.ReadFile(\"notes.txt\")`, then check err and use string(data)."}},
	{[]string{"what is a map in go?", "how do maps work in go?"},
		[]string{"A map stores key-value pairs: `ages := map[string]int{\"ada\": 36}`. Read with ages[\"ada\"] and add with ages[\"bob\"] = 40."}},
	{[]string{"what is a pointer?", "explain pointers in go"},
		[]string{"A pointer holds the address of a value. &x gives the address of x and *p reads the value p points to. Pointers let functions change the caller's data."}},
	{[]string{"what is a for loop?", "how do loops work in go?"},
		[]string{"Go has one loop keyword, for. `for i := 0; i < 10; i++ { }` counts, `for cond { }` works like while, and `for i, v := range xs { }` walks a slice."}},
}

func (g *Generator) smallTalk(s setup) []chatfmt.Message {
	p := smallTalk[g.r.IntN(len(smallTalk))]
	return []chatfmt.Message{user(g.casing(g.pick(p.q))), assistant(g.pick(p.a))}
}

func (g *Generator) qa(s setup) []chatfmt.Message {
	p := programmingQA[g.r.IntN(len(programmingQA))]
	return []chatfmt.Message{user(g.casing(g.pick(p.q))), assistant(g.pick(p.a))}
}

func (g *Generator) math(s setup) []chatfmt.Message {
	a, b := g.r.IntN(100), 1+g.r.IntN(50)
	var q string
	var ans int
	switch g.r.IntN(3) {
	case 0:
		q, ans = fmt.Sprintf("%d + %d", a, b), a+b
	case 1:
		q, ans = fmt.Sprintf("%d - %d", a, b), a-b
	default:
		a, b = g.r.IntN(13), g.r.IntN(13)
		q, ans = fmt.Sprintf("%d * %d", a, b), a*b
	}
	ask := fmt.Sprintf(g.pick([]string{"what is %s?", "what's %s", "calculate %s", "%s = ?"}), q)
	return []chatfmt.Message{user(ask), assistant(fmt.Sprintf(g.pick([]string{"%s = %d", "It's %[2]d.", "%[2]d"}), q, ans))}
}
