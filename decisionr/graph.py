import openai
from langgraph.graph import StateGraph, START, END
from langgraph.types import RetryPolicy, Send

from decisionr.state import GraphState, ResearchWorkerState, VoteWorkerState
from decisionr.config import AGENT_IDS, AGENT_MODELS, AGENT_BIASES
from decisionr.agents.researcher import research_node
from decisionr.agents.synthesizer import synthesis_node
from decisionr.agents.voter import vote_node


def fan_out_research(state: GraphState) -> list[Send]:
    """Fan out one research task per agent at graph start."""
    return [
        Send(
            "research_agent",
            ResearchWorkerState(
                agent_id=agent_id,
                model=model,
                bias=bias,
                question=state["question"],
            ),
        )
        for agent_id, model, bias in zip(AGENT_IDS, AGENT_MODELS, AGENT_BIASES)
    ]


def fan_out_votes(state: GraphState) -> list[Send]:
    """Fan out one vote task per agent after synthesis."""
    return [
        Send(
            "vote_agent",
            VoteWorkerState(
                agent_id=agent_id,
                model=model,
                question=state["question"],
                synthesized_decision=state["synthesized_decision"],
                synthesized_rationale=state["synthesized_rationale"],
            ),
        )
        for agent_id, model in zip(AGENT_IDS, AGENT_MODELS)
    ]


_retry = RetryPolicy(
    max_attempts=3,
    retry_on=(openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError),
)


def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("research_agent", research_node, retry=_retry)
    builder.add_node("synthesizer", synthesis_node, retry=_retry)
    builder.add_node("vote_agent", vote_node, retry=_retry)

    # Phase 1: parallel research fan-out from START
    builder.add_conditional_edges(START, fan_out_research, ["research_agent"])

    # Fan-in: all research agents converge on synthesizer
    builder.add_edge("research_agent", "synthesizer")

    # Phase 2: parallel vote fan-out from synthesizer
    builder.add_conditional_edges("synthesizer", fan_out_votes, ["vote_agent"])

    # Fan-in: all vote agents converge on END
    builder.add_edge("vote_agent", END)

    return builder.compile()
