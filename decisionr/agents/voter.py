from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from decisionr.llm_factory import make_llm
from decisionr.log import logger, ToolLoggingHandler
from decisionr.state import VoteWorkerState, VoteOutput
from decisionr.tools import build_search_tool


VOTE_SYSTEM_PROMPT = """\
You are a critical evaluator reviewing a proposed decision. You previously researched \
this question independently. Now vote yes or no on the synthesized decision.
You may use web search to verify key facts before voting.
Be brief but precise in your reason."""


def vote_node(state: VoteWorkerState) -> dict:
    """LangGraph node for a single voting agent. Returns one VoteOutput."""
    logger.info("[%s] vote started  (model: %s)", state["agent_id"], state["model"])
    llm = make_llm(state["model"], temperature=0.1)
    tool = build_search_tool(max_results=3)
    agent = create_react_agent(llm, tools=[tool])

    prompt = (
        f"Original question: {state['question']}\n\n"
        f"Proposed synthesized decision:\n"
        f"DECISION: {state['synthesized_decision']}\n"
        f"RATIONALE: {state['synthesized_rationale']}\n\n"
        f"Do you agree with this decision? You may search the web to verify key facts.\n\n"
        f"Respond in this exact format:\n"
        f"VOTE: yes   (or VOTE: no)\n"
        f"REASON: <one to three sentences explaining your vote>"
    )

    result = agent.invoke(
        {"messages": [SystemMessage(content=VOTE_SYSTEM_PROMPT), HumanMessage(content=prompt)]},
        config={"callbacks": [ToolLoggingHandler(state["agent_id"])]},
    )

    final_text = result["messages"][-1].content
    vote, reason = _parse_vote(final_text)

    output: VoteOutput = {
        "agent_id": state["agent_id"],
        "model": state["model"],
        "vote": vote,
        "reason": reason,
    }
    logger.info("[%s] vote done  → %s  (%s)", state["agent_id"], vote.upper(), reason[:60])
    return {"vote_outputs": [output]}


def _parse_vote(text: str) -> tuple[str, str]:
    vote, reason = "no", ""
    for line in text.strip().splitlines():
        if line.upper().startswith("VOTE:"):
            raw = line.split(":", 1)[1].strip().lower()
            vote = "yes" if "yes" in raw else "no"
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    if not reason:
        reason = text.strip()
    return vote, reason
