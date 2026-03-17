import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# If stdin is a pipe, read KEY=VALUE env vars from it before importing config
if not sys.stdin.isatty():
    for line in sys.stdin.read().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from decisionr.config import INPUT_FILE, OUTPUT_DIR, AGENT_MODELS
from decisionr.graph import build_graph
from decisionr.log import logger
from decisionr.output import write_output


def main() -> None:
    question_file = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
    question = Path(question_file).read_text(encoding="utf-8").strip()

    if not question:
        logger.error("Question file is empty: %s", question_file)
        sys.exit(1)

    logger.info("Question: %s", question[:120])
    graph = build_graph()

    initial_state = {
        "question": question,
        "research_outputs": [],
        "synthesized_decision": "",
        "synthesized_rationale": "",
        "vote_outputs": [],
    }

    ollama_count = sum(1 for m in AGENT_MODELS if m.startswith("ollama/"))
    concurrency = 1 if ollama_count > 1 else None
    mode = "sequential" if ollama_count > 1 else "parallel"
    logger.info("--- phase 1: research (3 agents, %s) ---", mode)
    final_state = graph.invoke(initial_state, config={"max_concurrency": concurrency})
    logger.info("--- phase 2: voting complete ---")

    output_path = write_output(final_state, OUTPUT_DIR)
    logger.info("Results written to: %s", output_path)

    yes = sum(1 for v in final_state["vote_outputs"] if v["vote"] == "yes")
    no = sum(1 for v in final_state["vote_outputs"] if v["vote"] == "no")
    logger.info("Decision: %s", final_state["synthesized_decision"])
    logger.info("Vote:     %d yes / %d no", yes, no)


if __name__ == "__main__":
    main()
