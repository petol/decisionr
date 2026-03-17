import os

REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
REQUESTY_API_KEY = os.environ.get("REQUESTY_API_KEY", "")

# Local Ollama — override via env if running on a non-default host/port
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

# Three distinct models — one per research/vote agent
'''AGENT_MODELS = [
    "openai/gpt-5.4",
    "anthropic/claude-opus-4-6",
    "xai/grok-4",
]'''
AGENT_MODELS = [
    "ollama/gpt-oss:120b",
    "ollama/gpt-oss:120b",
    "ollama/gpt-oss:120b"
]

# Model used for synthesis
SYNTHESIS_MODEL = "anthropic/claude-opus-4-6"

AGENT_IDS = ["researcher_0", "researcher_1", "researcher_2"]

# Bias per researcher: "yes", "no", or "neutral"
# "yes"/"no" — agent argues strongly for that position while still using evidence
# "neutral"  — agent researches objectively without a predetermined stance
AGENT_BIASES = ["yes", "no", "neutral"]

INPUT_FILE = "question.txt"
OUTPUT_DIR = "output"
