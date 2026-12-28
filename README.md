# NotGPT

A tiny Claude-style assistant built **from scratch in Go**. It has its own transformer, tokenizer, training loop and data pipeline, a backend where users keep conversations, and a terminal client with tool calls, agent skills and MCP support.

```
 █   █  ███  █████  ████ ████  █████
 ██  █ █   █   █   █     █   █   █
 █ █ █ █   █   █   █  ██ ████    █
 █  ██ █   █   █   █   █ █       █
 █   █  ███    █    ████ █       █
```

| Part       | What it is                                                                                                                                                                    | Dependencies                         |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `model/`   | GPT-style transformer with hand-written forward and backward passes, byte-level BPE tokenizer, data fetchers, synthetic chat data, trainer, and the `notgpt-train` CLI        | **Go standard library only**         |
| `api/`     | HTTP contract (request/response types, SSE events) plus a Go client                                                                                                           | standard library only                |
| `server/`  | Modular monolith in the style of [m-jovanovic/modular-monolith](https://github.com/m-jovanovic/modular-monolith): identity, conversations and inference modules               | standard library only                |
| `mcpdemo/` | A small MCP server (stdio + streamable HTTP) with demo tools, for testing the TUI's MCP support                                                                               | standard library only                |
| `tui/`     | Bubble Tea v2 client styled after [opencode](https://github.com/anomalyco/opencode) and [nightcode](https://github.com/HilthonTT/nightcode), with local tools, skills and MCP | Charm (bubbletea, bubbles, lipgloss) |

The zero-dependency rule is enforced by the module boundaries: `model`, `api`, `server` and `mcpdemo` have no `require` lines for third-party code.

## Quick start

Run everything from the repo root. On Windows, use PowerShell; to set an environment variable there, write `$env:GOEXPERIMENT="simd"` instead of the bash prefix form.

```bash
# 0. Optional but ~2-4x faster training: enable Go's experimental AVX2 kernels
export GOEXPERIMENT=simd

# 1. Data: Go source from this machine + TinyStories + synthetic chats
go run ./model/cmd/notgpt-train data fetch gocode tinystories
go run ./model/cmd/notgpt-train data synth -n 100000

# 2. Tokenizer and shards
go run ./model/cmd/notgpt-train tokenizer train -vocab 8192
go run ./model/cmd/notgpt-train data build -max-len 256

# 3. Train: pretrain, then chat fine-tune (Ctrl+C saves; -resume continues)
go run ./model/cmd/notgpt-train bench
go run ./model/cmd/notgpt-train train -preset micro -steps 20000
go run ./model/cmd/notgpt-train train -stage sft -preset micro -init workspace/runs/micro-pretrain/best.ngpt -steps 3000
go run ./model/cmd/notgpt-train status -watch          # in another terminal

# 4. Serve it
go run ./model/cmd/notgpt-train export -run micro-sft
go run ./server/cmd/notgpt-server

# 5. Chat (in another terminal)
go run ./tui/cmd/notgpt auth register
go run ./tui/cmd/notgpt
```

The server and TUI work before any model is trained: the server falls back to a "stub" model that streams a canned reply, so you can try conversations, tools and MCP right away.

The full step-by-step walkthrough, which explains every piece and how to rebuild it yourself, is in **[docs/GUIDE.md](docs/GUIDE.md)**.

## What to expect from the model

This machine (8 cores, AVX2) trains at roughly:

| Preset | Params | Context | Tokens/s         | 100M tokens |
| ------ | ------ | ------- | ---------------- | ----------- |
| nano   | 1.1M   | 256     | ~6,400           | ~4 h        |
| micro  | 6.9M   | 256     | ~1,500           | ~19 h       |
| small  | 17.5M  | 512     | ~550             | ~2 days     |
| base   | ~45M   | 512     | ~200 (estimated) | ~6 days     |

A micro or small model learns the chat format, short answers, and templated tool calls for simple apps from the synthetic data. It will not reason. That's the fun of it: every weight came from your own code on your own machine.

## Repository layout

```
go.work                    workspace tying the four modules together
model/                     the AI (stdlib only)
  tensor/                  parallel loops, dot/axpy kernels (+ AVX2 via GOEXPERIMENT=simd)
  gpt/                     transformer: params, ops, forward/backward, AdamW, checkpoints, KV-cache inference, sampling
  tokenizer/               byte-level BPE: pre-tokenizer, trainer, encoder, streaming decoder
  chatfmt/                 chat template, special tokens, tool-call format (shared by training and serving)
  data/                    sources (download/collect), raw docs, token shards, batch loader
  synth/                   synthetic chat + tool-use conversations for fine-tuning
  train/                   training loop, LR schedule, eval, checkpoints, status files
  cmd/notgpt-train/        the training CLI
api/                       HTTP types + Go client (stdlib only)
server/                    backend (stdlib only)
  cmd/notgpt-server/       composition root
  internal/common/         shared kernel: config, domain errors, web, store, event bus, auth
  internal/modules/
    identity/              users, sessions, usage (domain, database, features)
    conversations/         chats + streaming generate endpoint
    inference/             model registry, prompt building, KV cache, generation (+ contracts)
  tests/architecture/      enforces module boundaries
mcpdemo/                   test MCP server (stdlib only)
  mcpserver/               JSON-RPC 2.0 MCP server: stdio + streamable HTTP, pagination, sessions
  tools/                   demo tools: weather_forecast, time_now, notes_*, util_* (echo/add/fail/sleep)
  cmd/notgpt-mcp-demo/     the binary
tui/                       terminal client (Bubble Tea v2)
  cmd/notgpt/              TUI + auth/mcp/skills subcommands
  internal/agent/          agentic loop: stream, call tools, ask permission, repeat
  internal/tools/          read/write/edit/list/run + skill + MCP tool adapters
  internal/mcp/            MCP client: stdio + streamable HTTP
  internal/skills/         SKILL.md discovery
  internal/ui/             screens, themes, markdown, palette, dialogs, approvals
examples/                  sample MCP config and skills
docs/GUIDE.md              step-by-step guide
```

## Trying MCP

`mcpdemo` is a test MCP server. Its tool names match the fake MCP servers in the synthetic training data, so a trained model knows how to call them:

```bash
go install ./mcpdemo/cmd/notgpt-mcp-demo
notgpt-mcp-demo -http 127.0.0.1:8808 -set notes &   # the HTTP server from the example config
mkdir -p .notgpt && cp examples/mcp.json .notgpt/mcp.json
go run ./tui/cmd/notgpt mcp                         # lists weather_forecast, time_now, notes_* ...
go run ./tui/cmd/notgpt                             # then /mcp in the TUI
```

## Tests

```bash
go test ./model/... ./api/... ./server/... ./mcpdemo/... ./tui/...
```

These include a finite-difference gradient check of the whole transformer, KV-cache vs. batched-forward equivalence, a tokenizer round trip, chat-mask rendering, the server's end-to-end API flow, architecture rules, the TUI's tools and rendering.
