import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict


class ResearchOutput(TypedDict):
    agent_id: str
    model: str
    bias: str
    suggested_decision: str
    rationale: str


class VoteOutput(TypedDict):
    agent_id: str
    model: str
    vote: Literal["yes", "no"]
    reason: str


# State injected into each research worker via Send
class ResearchWorkerState(TypedDict):
    agent_id: str
    model: str
    bias: str
    question: str


# State injected into each vote worker via Send
class VoteWorkerState(TypedDict):
    agent_id: str
    model: str
    question: str
    synthesized_decision: str
    synthesized_rationale: str


# Main graph-wide state
class GraphState(TypedDict):
    question: str
    # operator.add: each parallel worker returns [single_item], appended into the list
    research_outputs: Annotated[list[ResearchOutput], operator.add]
    synthesized_decision: str
    synthesized_rationale: str
    vote_outputs: Annotated[list[VoteOutput], operator.add]
