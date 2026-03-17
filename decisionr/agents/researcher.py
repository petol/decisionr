from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from decisionr.llm_factory import make_llm
from decisionr.log import logger
from decisionr.state import ResearchWorkerState, ResearchOutput
from decisionr.tools import build_search_tool


RESEARCH_SYSTEM_PROMPT = """\
You are an independent research analyst. Given a question, use web search to \
gather relevant, up-to-date information. After researching, produce:
1. A clear, concise suggested_decision (one sentence)
2. A detailed rationale explaining your evidence and reasoning

Be thorough but objective. Your research will be compared with two other analysts."""


def research_node(state: ResearchWorkerState) -> dict:
    """LangGraph node for a single research agent. Returns one ResearchOutput."""
    logger.info("[%s] research started  (model: %s)", state["agent_id"], state["model"])
    llm = make_llm(state["model"], temperature=0.3)
    tool = build_search_tool(max_results=5)
    agent = create_react_agent(llm, tools=[tool])

    prompt = (
        f"Research the following question and provide your independent analysis:\n\n"
        f"QUESTION: {state['question']}\n\n"
        f"After researching, respond in this exact format:\n"
        f"SUGGESTED_DECISION: <your one-sentence decision>\n"
        f"RATIONALE: <your detailed reasoning with evidence>"
    )

    result = agent.invoke({
        "messages": [
            SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    })

    final_text = result["messages"][-1].content
    suggested_decision, rationale = _parse_research_output(final_text)

    output: ResearchOutput = {
        "agent_id": state["agent_id"],
        "model": state["model"],
        "suggested_decision": suggested_decision,
        "rationale": rationale,
    }
    logger.info("[%s] research done  → %s", state["agent_id"], suggested_decision[:80])
    return {"research_outputs": [output]}


def _parse_research_output(text: str) -> tuple[str, str]:
    lines = text.strip().splitlines()
    decision, rationale_lines = "", []
    in_rationale = False
    for line in lines:
        if line.startswith("SUGGESTED_DECISION:"):
            decision = line.removeprefix("SUGGESTED_DECISION:").strip()
            in_rationale = False
        elif line.startswith("RATIONALE:"):
            in_rationale = True
            rationale_lines.append(line.removeprefix("RATIONALE:").strip())
        elif in_rationale:
            rationale_lines.append(line)
    # Fallback: if parsing fails, use the full text as rationale
    if not decision:
        decision = "See rationale"
        rationale_lines = [text.strip()]
    return decision, " ".join(rationale_lines).strip()
