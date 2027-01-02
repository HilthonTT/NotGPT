package synth

// goPrograms are the Go templates.
var goPrograms = []program{
	{
		task: []string{"hello world program", "hello world app", "hello world"},
		desc: "prints a greeting", lang: "go", file: "main.go", run: "go run main.go", output: "{{greeting}}, world!",
		code: `package main

import "fmt"

func main() {
	fmt.Println("{{greeting}}, world!")
}
`,
		explain: "It imports fmt and prints one line from main.",
	},
	{
		task: []string{"fizzbuzz program", "fizzbuzz"},
		desc: "prints the numbers 1 to {{n}}, replacing multiples of 3 with Fizz and multiples of 5 with Buzz", lang: "go", file: "main.go", run: "go run main.go", output: "{{fizzbuzz}}",
		code: `package main

import "fmt"

func main() {
	for i := 1; i <= {{n}}; i++ {
		switch {
		case i%15 == 0:
			fmt.Println("FizzBuzz")
		case i%3 == 0:
			fmt.Println("Fizz")
		case i%5 == 0:
			fmt.Println("Buzz")
		default:
			fmt.Println(i)
		}
	}
}
`,
		explain: "The switch checks 15 first, because a multiple of 15 is also a multiple of 3 and 5.",
	},
	{
		task: []string{"todo list app", "todo app", "todo list cli", "to-do list program"},
		desc: "keeps a todo list in a text file and lets you add and list items", lang: "go", file: "main.go", run: "go run main.go add \"buy milk\"", output: "added: buy milk",
		code: `package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
)

const {{file}} = "todo.txt"

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: todo add <item> | todo list")
		return
	}
	switch os.Args[1] {
	case "add":
		item := strings.Join(os.Args[2:], " ")
		f, err := os.OpenFile({{file}}, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		defer f.Close()
		fmt.Fprintln(f, item)
		fmt.Println("added:", item)
	case "list":
		f, err := os.Open({{file}})
		if err != nil {
			fmt.Println("nothing to do")
			return
		}
		defer f.Close()
		s := bufio.NewScanner(f)
		for i := 1; s.Scan(); i++ {
			fmt.Printf("%d. %s\n", i, s.Text())
		}
	default:
		fmt.Println("unknown command:", os.Args[1])
	}
}
`,
		explain: "Items are appended to todo.txt with add and printed with numbers by list.",
	},
	{
		task: []string{"web server", "http server", "hello web server"},
		desc: "serves a greeting over HTTP on port {{port}}", lang: "go", file: "main.go", run: "go run main.go", waits: true,
		code: `package main

import (
	"fmt"
	"log"
	"net/http"
)

func {{handler}}(w http.ResponseWriter, r *http.Request) {
	fmt.Fprintln(w, "{{greeting}} from Go!")
}

func main() {
	http.HandleFunc("/", {{handler}})
	fmt.Println("listening on :{{port}}")
	log.Fatal(http.ListenAndServe(":{{port}}", nil))
}
`,
		explain: "Open http://localhost:{{port}} in a browser to see the greeting.",
	},
	{
		task: []string{"calculator", "calculator app", "command line calculator"},
		desc: "reads two numbers and an operator and prints the result", lang: "go", file: "main.go", run: "go run main.go 6 x 7", output: "42",
		code: `package main

import (
	"fmt"
	"os"
	"strconv"
)

func main() {
	if len(os.Args) != 4 {
		fmt.Println("usage: calc <a> <op> <b>")
		return
	}
	a, errA := strconv.ParseFloat(os.Args[1], 64)
	b, errB := strconv.ParseFloat(os.Args[3], 64)
	if errA != nil || errB != nil {
		fmt.Println("both values must be numbers")
		return
	}
	var {{result}} float64
	switch os.Args[2] {
	case "+":
		{{result}} = a + b
	case "-":
		{{result}} = a - b
	case "x", "*":
		{{result}} = a * b
	case "/":
		if b == 0 {
			fmt.Println("cannot divide by zero")
			return
		}
		{{result}} = a / b
	default:
		fmt.Println("unknown operator")
		return
	}
	fmt.Println({{result}})
}
`,
		explain: "Use x for multiply, because * is expanded by most shells.",
	},
	{
		task: []string{"number guessing game", "guess the number game", "guessing game"},
		desc: "picks a random number from 1 to {{n}} and tells you if your guess is too high or too low", lang: "go", file: "main.go", run: "go run main.go", waits: true,
		code: `package main

import (
	"bufio"
	"fmt"
	"math/rand"
	"os"
	"strconv"
)

func main() {
	{{secret}} := rand.Intn({{n}}) + 1
	fmt.Println("Guess a number from 1 to {{n}}:")
	in := bufio.NewScanner(os.Stdin)
	tries := 0
	for in.Scan() {
		guess, err := strconv.Atoi(in.Text())
		if err != nil {
			fmt.Println("please type a number")
			continue
		}
		tries++
		switch {
		case guess < {{secret}}:
			fmt.Println("too low")
		case guess > {{secret}}:
			fmt.Println("too high")
		default:
			fmt.Printf("correct in %d tries!\n", tries)
			return
		}
	}
}
`,
		explain: "The loop keeps asking until the guess matches the secret number.",
	},
	{
		task: []string{"word counter", "word count program", "word counting tool"},
		desc: "counts the words in a file", lang: "go", file: "main.go", run: "go run main.go notes.txt", output: "notes.txt: 128 words",
		code: `package main

import (
	"fmt"
	"os"
	"strings"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: wc <file>")
		return
	}
	data, err := os.ReadFile(os.Args[1])
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	{{count}} := len(strings.Fields(string(data)))
	fmt.Printf("%s: %d words\n", os.Args[1], {{count}})
}
`,
		explain: "strings.Fields splits on any whitespace, so the length is the word count.",
	},
	{
		task: []string{"temperature converter", "celsius to fahrenheit converter"},
		desc: "converts Celsius to Fahrenheit", lang: "go", file: "main.go", run: "go run main.go {{n}}", output: "{{n}}.0°C = {{fahrenheit}}°F",
		names: map[string][]string{"fn": {"convert", "toFahrenheit", "celsiusToFahrenheit"}},
		code: `package main

import (
	"fmt"
	"os"
	"strconv"
)

func {{fn}}(c float64) float64 {
	return c*9/5 + 32
}

func main() {
	if len(os.Args) != 2 {
		fmt.Println("usage: convert <celsius>")
		return
	}
	c, err := strconv.ParseFloat(os.Args[1], 64)
	if err != nil {
		fmt.Println("give a number in Celsius")
		return
	}
	fmt.Printf("%.1f°C = %.1f°F\n", c, {{fn}}(c))
}
`,
		explain: "The formula is F = C × 9/5 + 32.",
	},
	{
		task: []string{"factorial function", "factorial program"},
		desc: "computes the factorial of a number", lang: "go", file: "main.go", run: "go run main.go", output: "{{n}}! = {{factorial}}",
		names: map[string][]string{"fn": {"factorial", "fact"}, "n": {"5", "7", "10", "12", "15", "20"}}, // 21! overflows an int64
		code: `package main

import "fmt"

func {{fn}}(n int) int {
	if n <= 1 {
		return 1
	}
	return n * {{fn}}(n-1)
}

func main() {
	fmt.Printf("{{n}}! = %d\n", {{fn}}({{n}}))
}
`,
		explain: "It is recursive: n! is n times (n-1)!, and 1! is 1.",
	},
	{
		task: []string{"fibonacci program", "fibonacci sequence generator", "fibonacci"},
		desc: "prints the first {{n}} Fibonacci numbers", lang: "go", file: "main.go", run: "go run main.go", output: "{{fibonacci}}",
		names: map[string][]string{"n": {"5", "7", "10", "12", "15", "20", "25", "30", "50"}}, // large ones overflow
		code: `package main

import "fmt"

func main() {
	a, b := 0, 1
	for i := 0; i < {{n}}; i++ {
		fmt.Print(a, " ")
		a, b = b, a+b
	}
	fmt.Println()
}
`,
		explain: "Each step shifts the pair forward: the next number is the sum of the previous two.",
	},
	{
		task: []string{"prime checker", "prime number checker", "primality test"},
		desc: "checks whether a number is prime", lang: "go", file: "main.go", run: "go run main.go", output: "{{n}} prime: {{prime}}",
		names: map[string][]string{"fn": {"isPrime", "prime", "checkPrime"}, "n": {"7", "10", "13", "21", "29", "91", "97", "100"}},
		code: `package main

import "fmt"

func {{fn}}(n int) bool {
	if n < 2 {
		return false
	}
	for d := 2; d*d <= n; d++ {
		if n%d == 0 {
			return false
		}
	}
	return true
}

func main() {
	fmt.Println({{n}}, "prime:", {{fn}}({{n}}))
}
`,
		explain: "It only tries divisors up to the square root of n.",
	},
	{
		task: []string{"string reverser", "string reversing function", "string reversal program"},
		desc: "reverses a string", lang: "go", file: "main.go", run: "go run main.go", output: "olleh",
		names: map[string][]string{"fn": {"reverse", "reversed", "flip"}},
		code: `package main

import "fmt"

func {{fn}}(s string) string {
	r := []rune(s)
	for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {
		r[i], r[j] = r[j], r[i]
	}
	return string(r)
}

func main() {
	fmt.Println({{fn}}("hello"))
}
`,
		explain: "Converting to runes first keeps characters like é intact.",
	},
	{
		task: []string{"json api", "rest api", "json api server", "notes api"},
		desc: "serves a list of notes as JSON and lets you add one with POST", lang: "go", file: "main.go", run: "go run main.go", waits: true,
		code: `package main

import (
	"encoding/json"
	"log"
	"net/http"
	"sync"
)

type Note struct {
	Text string
}

var mu sync.Mutex

var {{items}} = []Note{}

func handleNotes(w http.ResponseWriter, r *http.Request) {
	mu.Lock()
	defer mu.Unlock()
	if r.Method == http.MethodPost {
		var n Note
		if err := json.NewDecoder(r.Body).Decode(&n); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		{{items}} = append({{items}}, n)
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode({{items}})
}

func main() {
	http.HandleFunc("/notes", handleNotes)
	log.Println("listening on :{{port}}")
	log.Fatal(http.ListenAndServe(":{{port}}", nil))
}
`,
		explain: "GET /notes lists notes; POST /notes with {\"Text\": \"...\"} adds one. The mutex keeps concurrent requests safe.",
	},
	{
		task: []string{"countdown timer", "timer program", "countdown"},
		desc: "counts down from {{n}} seconds", lang: "go", file: "main.go", run: "go run main.go", output: "{{countdown}}\ntime's up!",
		names: map[string][]string{"n": {"3", "5", "10"}},
		code: `package main

import (
	"fmt"
	"time"
)

func main() {
	for {{left}} := {{n}}; {{left}} > 0; {{left}}-- {
		fmt.Println({{left}})
		time.Sleep(time.Second)
	}
	fmt.Println("time's up!")
}
`,
		explain: "time.Sleep pauses one second between numbers.",
	},
}
