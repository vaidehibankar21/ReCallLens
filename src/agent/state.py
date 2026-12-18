"""TypedDict state shared across graph nodes."""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """
    Memory of the agent during a conversation.
    All keys are optional to make merges ergonomic.
    """

    messages: Annotated[list, add_messages]
    product_info: dict
    retrieved_docs: str
    verdict: str
    evidence: str
    retrieval_attempts: int
    retrieval_relevant: bool
