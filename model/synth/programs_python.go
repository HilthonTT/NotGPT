package synth

// pythonPrograms are the Python templates.
var pythonPrograms = []program{
	{
		task: []string{"hello world program", "hello world script", "hello world"},
		desc: "prints a greeting", lang: "python", file: "hello.py", run: "python hello.py", output: "{{greeting}}, world!",
		code: `print("{{greeting}}, world!")
`,
		explain: "One call to print is all it takes in Python.",
	},
	{
		task: []string{"fizzbuzz program", "fizzbuzz script", "fizzbuzz"},
		desc: "prints the numbers 1 to {{n}}, replacing multiples of 3 with Fizz and multiples of 5 with Buzz", lang: "python", file: "fizzbuzz.py", run: "python fizzbuzz.py", output: "{{fizzbuzz}}",
		code: `for i in range(1, {{n}} + 1):
    if i % 15 == 0:
        print("FizzBuzz")
    elif i % 3 == 0:
        print("Fizz")
    elif i % 5 == 0:
        print("Buzz")
    else:
        print(i)
`,
		explain: "It checks 15 first, because a multiple of 15 is also a multiple of 3 and 5.",
	},
	{
		task: []string{"todo list app", "todo app", "todo list script"},
		desc: "keeps a todo list in a text file and lets you add and list items", lang: "python", file: "todo.py", run: "python todo.py add \"buy milk\"", output: "added: buy milk",
		code: `import sys

{{file}} = "todo.txt"

def add(item):
    with open({{file}}, "a") as f:
        f.write(item + "\n")
    print("added:", item)

def show():
    try:
        with open({{file}}) as f:
            for i, line in enumerate(f, 1):
                print(f"{i}. {line.strip()}")
    except FileNotFoundError:
        print("nothing to do")

if len(sys.argv) > 2 and sys.argv[1] == "add":
    add(" ".join(sys.argv[2:]))
else:
    show()
`,
		explain: "add appends a line to todo.txt and show prints every line with a number.",
	},
	{
		task: []string{"web server", "http server", "flask-free web server"},
		desc: "serves a greeting over HTTP on port {{port}}", lang: "python", file: "server.py", run: "python server.py", waits: true,
		code: `from http.server import BaseHTTPRequestHandler, HTTPServer

class {{Handler}}(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{{greeting}} from Python!")

print("listening on :{{port}}")
HTTPServer(("", {{port}}), {{Handler}}).serve_forever()
`,
		explain: "It uses only the standard library; open http://localhost:{{port}} to try it.",
	},
	{
		task: []string{"calculator", "calculator script"},
		desc: "reads two numbers and an operator and prints the result", lang: "python", file: "calc.py", run: "python calc.py", waits: true,
		code: `a = float(input("a: "))
op = input("op: ")
b = float(input("b: "))

if op == "+":
    {{result}} = a + b
elif op == "-":
    {{result}} = a - b
elif op == "*":
    {{result}} = a * b
elif op == "/":
    {{result}} = a / b if b != 0 else "cannot divide by zero"
else:
    {{result}} = "unknown operator"
print({{result}})
`,
		explain: "It asks for each value with input and prints the result.",
	},
	{
		task: []string{"number guessing game", "guess the number game", "guessing game"},
		desc: "picks a random number from 1 to {{n}} and tells you if your guess is too high or too low", lang: "python", file: "guess.py", run: "python guess.py", waits: true,
		code: `import random

{{secret}} = random.randint(1, {{n}})
print("Guess a number from 1 to {{n}}:")
tries = 0
while True:
    guess = int(input())
    tries += 1
    if guess < {{secret}}:
        print("too low")
    elif guess > {{secret}}:
        print("too high")
    else:
        print(f"correct in {tries} tries!")
        break
`,
		explain: "The loop keeps asking until the guess matches the secret number.",
	},
	{
		task: []string{"factorial function", "factorial program"},
		desc: "computes the factorial of a number", lang: "python", file: "factorial.py", run: "python factorial.py", output: "{{n}}! = {{factorial}}",
		names: map[string][]string{"fn": {"factorial", "fact"}, "n": {"5", "7", "10", "12", "15", "20"}},
		code: `def {{fn}}(n):
    if n <= 1:
        return 1
    return n * {{fn}}(n - 1)

print(f"{{n}}! = {{{fn}}({{n}})}")
`,
		explain: "It is recursive: n! is n times (n-1)!, and 1! is 1.",
	},
	{
		task: []string{"string reverser", "string reversing function"},
		desc: "reverses a string", lang: "python", file: "reverse.py", run: "python reverse.py", output: "olleh",
		names: map[string][]string{"fn": {"reverse", "reverse_string", "flip"}},
		code: `def {{fn}}(s):
    return s[::-1]

print({{fn}}("hello"))
`,
		explain: "The slice [::-1] walks the string backwards.",
	},
	{
		task: []string{"list sorter", "sorting program", "bubble sort"},
		desc: "sorts a list of numbers with bubble sort", lang: "python", file: "sort.py", run: "python sort.py", output: "[1, 2, 5, 7, 9]",
		names: map[string][]string{"fn": {"bubble_sort", "sort_list", "sort_numbers"}},
		code: `def {{fn}}(xs):
    xs = list(xs)
    for i in range(len(xs)):
        for j in range(len(xs) - 1 - i):
            if xs[j] > xs[j + 1]:
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
    return xs

print({{fn}}([5, 2, 9, 1, 7]))
`,
		explain: "Each pass bubbles the largest remaining number to the end.",
	},
}
