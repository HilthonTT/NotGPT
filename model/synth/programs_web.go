package synth

// webPrograms are the JavaScript and HTML templates.
var webPrograms = []program{
	{
		task: []string{"temperature converter", "celsius to fahrenheit converter"},
		desc: "converts Celsius to Fahrenheit", lang: "javascript", file: "convert.js", run: "node convert.js {{n}}", output: "{{n}}°C = {{fahrenheit}}°F",
		names: map[string][]string{"fn": {"convert", "toFahrenheit", "celsiusToFahrenheit"}},
		code: `function {{fn}}(c) {
  return c * 9 / 5 + 32;
}

const c = Number(process.argv[2]);
console.log(c + "°C = " + {{fn}}(c).toFixed(1) + "°F");
`,
		explain: "The formula is F = C × 9/5 + 32.",
	},
	{
		task: []string{"landing page", "web page", "personal homepage"},
		desc: "shows a title, a short text and a button", lang: "html", file: "index.html",
		code: `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>{{Title}}</title>
  <style>
    body { font-family: sans-serif; max-width: 600px; margin: 40px auto; }
    button { padding: 8px 16px; }
  </style>
</head>
<body>
  <h1>{{Title}}</h1>
  <p>{{greeting}}! This page was made by NotGPT.</p>
  <button onclick="alert('{{greeting}}!')">Click me</button>
</body>
</html>
`,
		explain: "Open index.html in a browser to see it.",
	},
	{
		task: []string{"counter app", "click counter", "counter web page"},
		desc: "counts button clicks in the browser", lang: "html", file: "counter.html",
		code: `<!DOCTYPE html>
<html>
<body>
  <h1 id="{{count}}">0</h1>
  <button onclick="increment()">+1</button>
  <script>
    let n = 0;
    function increment() {
      n++;
      document.getElementById("{{count}}").textContent = n;
    }
  </script>
</body>
</html>
`,
		explain: "Each click runs increment, which updates the number on the page.",
	},
	{
		task: []string{"fibonacci program", "fibonacci sequence generator", "fibonacci"},
		desc: "prints the first {{n}} Fibonacci numbers", lang: "javascript", file: "fib.js", run: "node fib.js", output: "{{fibonacci}}",
		names: map[string][]string{"n": {"5", "7", "10", "12", "15", "20", "25", "30", "50"}}, // large ones overflow
		code: `let a = 0, b = 1;
const out = [];
for (let i = 0; i < {{n}}; i++) {
  out.push(a);
  [a, b] = [b, a + b];
}
console.log(out.join(" "));
`,
		explain: "Each step shifts the pair forward: the next number is the sum of the previous two.",
	},
}
