from langchain_core.messages import HumanMessage, SystemMessage

from decisionr.config import SYNTHESIS_MODEL
from decisionr.llm_factory import make_llm
from decisionr.log import logger
from decisionr.state import GraphState


SYNTHESIS_SYSTEM_PROMPT = """\
You are a senior decision analyst. You will receive independent research outputs \
from three analysts. Your job is to:
1. Identify points of agreement and disagreement
2. Weigh the evidence and reasoning
3. Synthesize a single recommended decision and a comprehensive rationale

Be balanced and evidence-driven. Acknowledge significant minority views."""


def synthesis_node(state: GraphState) -> dict:
    """Reads all research_outputs, produces synthesized_decision and synthesized_rationale."""
    logger.info("[synthesizer] started  (model: %s, inputs: %d)", SYNTHESIS_MODEL, len(state["research_outputs"]))
    llm = make_llm(SYNTHESIS_MODEL, temperature=0.2)

    research_summaries = []
    for r in state["research_outputs"]:
        research_summaries.append(
            f"=== {r['agent_id']} (model: {r['model']}) ===\n"
            f"Decision: {r['suggested_decision']}\n"
            f"Rationale: {r['rationale']}"
        )

    prompt = (
        f"Original question: {state['question']}\n\n"
        f"Three independent research analyses:\n\n"
        f"{chr(10).join(research_summaries)}\n\n"
        f"Synthesize these into a final decision. Respond in this exact format:\n"
        f"SYNTHESIZED_DECISION: <one-sentence final decision>\n"
        f"SYNTHESIZED_RATIONALE: <comprehensive rationale, 2-4 paragraphs>"
    )

    response = llm.invoke([
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    decision, rationale = _parse_synthesis(response.content)
    logger.info("[synthesizer] done  → %s", decision[:80])
    return {
        "synthesized_decision": decision,
        "synthesized_rationale": rationale,
    }


def _parse_synthesis(text: str) -> tuple[str, str]:
    lines = text.strip().splitlines()
    decision, rationale_lines = "", []
    in_rationale = False
    for line in lines:
        if line.startswith("SYNTHESIZED_DECISION:"):
            decision = line.removeprefix("SYNTHESIZED_DECISION:").strip()
            in_rationale = False
        elif line.startswith("SYNTHESIZED_RATIONALE:"):
            in_rationale = True
            rationale_lines.append(line.removeprefix("SYNTHESIZED_RATIONALE:").strip())
        elif in_rationale:
            rationale_lines.append(line)
    if not decision:
        decision = "See rationale"
        rationale_lines = [text.strip()]
    return decision, "\n".join(rationale_lines).strip()
