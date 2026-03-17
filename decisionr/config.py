import os

REQUESTY_BASE_URL = "https://router.requesty.ai/v1"
REQUESTY_API_KEY = os.environ.get("REQUESTY_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

# Three distinct models — one per research/vote agent
AGENT_MODELS = [
    "openai/gpt-5.4",
    "anthropic/claude-opus-4-6",
    "xai/grok-4",
]

# Model used for synthesis
SYNTHESIS_MODEL = "anthropic/claude-opus-4-6"

AGENT_IDS = ["researcher_0", "researcher_1", "researcher_2"]

INPUT_FILE = "question.txt"
OUTPUT_DIR = "output"
