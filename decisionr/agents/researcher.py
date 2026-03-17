from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from decisionr.llm_factory import make_llm
from decisionr.log import logger, ToolLoggingHandler
from decisionr.state import ResearchWorkerState, ResearchOutput
from decisionr.tools import build_search_tool


_BIAS_INSTRUCTIONS = {
    "yes": (
        "You are arguing FOR a 'yes' answer. Use web search to find the strongest "
        "evidence and arguments that support a positive/affirmative decision. "
        "Acknowledge counterarguments briefly but focus on building the 'yes' case."
    ),
    "no": (
        "You are arguing FOR a 'no' answer. Use web search to find the strongest "
        "evidence and arguments that support a negative/against decision. "
        "Acknowledge counterarguments briefly but focus on building the 'no' case."
    ),
    "neutral": (
        "You are researching objectively without a predetermined stance. "
        "Use web search to gather balanced evidence on all sides and let the "
        "facts guide your conclusion."
    ),
}

_SYSTEM_BASE = """\
You are a research analyst. Given a question, use web search to gather \
relevant, up-to-date information. After researching, produce:
1. A clear, concise suggested_decision (one sentence)
2. A detailed rationale explaining your evidence and reasoning

Your research will be compared with two other analysts.

CRITICAL: Your final response MUST end with these two lines in exactly this format — \
no substitutions, no references to other sections:
SUGGESTED_DECISION: <a single, self-contained sentence stating your decision>
RATIONALE: <your detailed reasoning>"""

_REFORMAT_PROMPT = """\
Your previous response did not contain the required output format. \
You MUST restate your conclusion using EXACTLY these two lines:

SUGGESTED_DECISION: <a single, self-contained sentence — do NOT write "see rationale" or reference other sections>
RATIONALE: <your detailed reasoning>

Provide a real, specific decision sentence now."""


def research_node(state: ResearchWorkerState) -> dict:
    """LangGraph node for a single research agent. Returns one ResearchOutput."""
    bias = state.get("bias", "neutral")
    logger.info("[%s] research started  (model: %s, bias: %s)", state["agent_id"], state["model"], bias)
    llm = make_llm(state["model"], temperature=0.3)
    tool = build_search_tool(max_results=5)
    agent = create_react_agent(llm, tools=[tool])

    system_prompt = f"{_SYSTEM_BASE}\n\nYour stance: {_BIAS_INSTRUCTIONS[bias]}"

    prompt = (
        f"Research the following question and provide your analysis:\n\n"
        f"QUESTION: {state['question']}\n\n"
        f"After researching, respond in this exact format — the last two lines of your response must be:\n"
        f"SUGGESTED_DECISION: <a single, self-contained sentence stating your decision>\n"
        f"RATIONALE: <your detailed reasoning with evidence>"
    )

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
    result = agent.invoke(
        {"messages": messages},
        config={"callbacks": [ToolLoggingHandler(state["agent_id"])]},
    )

    final_text = result["messages"][-1].content
    suggested_decision, rationale = _parse_research_output(final_text)

    if not suggested_decision:
        logger.warning("[%s] format parse failed — retrying with reformat prompt", state["agent_id"])
        reformat_result = llm.invoke(
            result["messages"] + [HumanMessage(content=_REFORMAT_PROMPT)]
        )
        suggested_decision, rationale = _parse_research_output(reformat_result.content)
        if not suggested_decision:
            logger.error("[%s] reformat also failed — raw output: %s", state["agent_id"], reformat_result.content[:200])
            raise ValueError(f"[{state['agent_id']}] could not extract SUGGESTED_DECISION after retry")

    output: ResearchOutput = {
        "agent_id": state["agent_id"],
        "model": state["model"],
        "bias": bias,
        "suggested_decision": suggested_decision,
        "rationale": rationale,
    }
    logger.info("[%s] research done  → %s", state["agent_id"], suggested_decision[:80])
    return {"research_outputs": [output]}


def _parse_research_output(text: str) -> tuple[str | None, str]:
    """Parse SUGGESTED_DECISION / RATIONALE from model output.

    Returns (None, raw_text) if the required SUGGESTED_DECISION line is absent,
    so callers can detect failure and retry.
    """
    lines = text.strip().splitlines()
    decision: str | None = None
    rationale_lines: list[str] = []
    in_rationale = False
    for line in lines:
        if line.startswith("SUGGESTED_DECISION:"):
            candidate = line.removeprefix("SUGGESTED_DECISION:").strip()
            # Reject placeholder answers that reference the rationale section
            if candidate.lower() not in {"see rationale", "see below", "see rationale."}:
                decision = candidate
            in_rationale = False
        elif line.startswith("RATIONALE:"):
            in_rationale = True
            rationale_lines.append(line.removeprefix("RATIONALE:").strip())
        elif in_rationale:
            rationale_lines.append(line)
    return decision, " ".join(rationale_lines).strip() or text.strip()
