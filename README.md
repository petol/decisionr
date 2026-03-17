# decisionr

A LangGraph multi-agent decision system. Drop a question in a file, get a reasoned decision backed by independent research and a vote. 100% made by Claude Coe. 

## How it works

1. **Research phase** — 3 agents research the question independently via web search, each with a configurable bias (yes/no/neutral), producing a suggested decision and rationale
2. **Synthesis** — a fourth agent reads all three outputs and produces a synthesized decision and rationale
3. **Vote** — the same 3 agents vote yes/no on the synthesized decision
4. **Output** — results written to `output/` as JSON and plain text

```
START
  ├── researcher_0 [yes bias]     ─┐
  ├── researcher_1 [no bias]      ┼─→ synthesizer → ├── voter_0 ─┐
  └── researcher_2 [neutral bias] ─┘                 ├── voter_1 ─┼─→ output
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

## Configuration

Edit `decisionr/config.py` to change models, biases, and routing.

### Models

Any model supported by [Requesty](https://requesty.ai) can be used with its `provider/model-name` slug. Prefix with `ollama/` to run a model locally instead.

```python
AGENT_MODELS = [
    "openai/gpt-5.4",
    "anthropic/claude-opus-4-6",
    "xai/grok-4",
]

SYNTHESIS_MODEL = "anthropic/claude-opus-4-6"
```

### Bias

Each researcher can be given a stance that shapes how it frames its research and argumentation:

```python
AGENT_BIASES = ["yes", "no", "neutral"]  # maps 1:1 to AGENT_MODELS
```

- `"yes"` — argues for an affirmative answer, seeks supporting evidence
- `"no"` — argues against, seeks contradicting evidence
- `"neutral"` — researches objectively and lets the facts guide the conclusion

### Local Ollama

Prefix any model with `ollama/` to route it through a local Ollama instance:

```python
AGENT_MODELS = [
    "openai/gpt-5.4",
    "ollama/qwen3:32b",   # runs locally
    "xai/grok-4",
]
```

Ollama defaults to `http://localhost:11434/v1`. Override via env if needed:

```bash
OLLAMA_BASE_URL=http://192.168.1.10:11434/v1 python -m decisionr.main
```

When more than one agent uses an `ollama/` model, agents automatically run **sequentially** to avoid GPU contention. A single Ollama model among cloud models still runs in parallel.

## Requirements

- [Requesty](https://requesty.ai) API key — routes all non-Ollama LLM calls
- [Tavily](https://tavily.com) API key — web search for research and vote agents
- [Ollama](https://ollama.com) — optional, for local model inference
