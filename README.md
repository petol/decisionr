# decisionr

A LangGraph multi-agent decision system. Drop a question in a file, get a reasoned decision backed by independent research and a vote.

## How it works

1. **Research phase** — 3 agents using different LLMs research the question independently via web search, each producing a suggested decision and rationale
2. **Synthesis** — a fourth agent reads all three outputs and produces a synthesized decision and rationale
3. **Vote** — the same 3 agents vote yes/no on the synthesized decision
4. **Output** — results written to `output/` as JSON and plain text

```
START
  ├── researcher_0 (gpt-5.4)        ─┐
  ├── researcher_1 (claude-opus-4-6) ┼─→ synthesizer → ├── voter_0 ─┐
  └── researcher_2 (grok-4)         ─┘                  ├── voter_1 ─┼─→ output
                                                         └── voter_2 ─┘
```

## Setup

```bash
nix-shell        # sets up venv and installs deps automatically
cp .env.example .env
# fill in REQUESTY_API_KEY and TAVILY_API_KEY
```

## Usage

```bash
# run a decision
echo "Should we adopt a four-day workweek?" > question.txt
python -m decisionr.main

# pass a custom question file
python -m decisionr.main path/to/question.txt

# pipe in secrets (e.g. from a password manager)
pass show decisionr/env | python -m decisionr.main question.txt

# view results in the browser
python -m decisionr.viewer   # → http://localhost:8000
```

## Requirements

- [Requesty](https://requesty.ai) API key — routes all LLM calls (gpt-5.4, claude-opus-4-6, grok-4)
- [Tavily](https://tavily.com) API key — web search for research and vote agents
