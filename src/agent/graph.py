"""LangGraph agent: parse -> retrieve -> grade -> judge (with retry loop)."""
import json
from typing import Literal

import anyio
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from src.agent.schemas import ProductInfo, RetrievalGrade, Verdict
from src.agent.state import AgentState
from src.agent.tools import search_recalls
from src.config import get_settings

settings = get_settings()

llm = ChatGoogleGenerativeAI(
    model=settings.gemini_model,
    google_api_key=settings.google_api_key,
)


def _extract_text(content) -> str:
    """Normalize Gemini content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(block["text"])
                elif isinstance(block.get("text"), str):
                    parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def _last_user_text(state: AgentState) -> str:
    """Return the latest human message text (not messages[0])."""
    for msg in reversed(state.get("messages", [])):
        msg_type = getattr(msg, "type", None)
        if msg_type == "human" or isinstance(msg, HumanMessage):
            return _extract_text(msg.content)
    if state.get("messages"):
        return _extract_text(state["messages"][-1].content)
    return ""


async def _ainvoke_structured(prompt_or_messages, schema, max_retries: int = 3):
    structured = llm.with_structured_output(schema)
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            result = await structured.ainvoke(prompt_or_messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as e:
            last_error = e
            print(f"[retry {attempt + 1}/{max_retries}] structured output failed: {e}")
    raise last_error  # type: ignore[misc]



async def parse_product_info(state: AgentState) -> dict:
    print("\n[NODE] Parsing product info...")
    user_message = _last_user_text(state)
    previous = state.get("product_info", {}) or {}

    prompt = f"""Extract product details from the user's message.

User message: "{user_message}"
Previously extracted info (may be empty): {json.dumps(previous)}

Rules:
- Merge the new extraction with previous info (keep old values if the new message doesn't override them).
- Return null only if a field has never been mentioned.

Return a JSON object with keys: brand, product, model, date."""

    info = await _ainvoke_structured(prompt, ProductInfo)

    # Reset per-turn retrieval flags so old thread state doesn't leak.
    return {
        "product_info": info.model_dump(),
        "retrieval_attempts": 0,
        "retrieval_relevant": False,
        "retrieved_docs": "",
    }


def route_after_parse(state: AgentState) -> Literal["ask_for_info", "retrieve"]:
    try:
        info = ProductInfo(**(state.get("product_info") or {}))
    except Exception:
        return "ask_for_info"
    return "retrieve" if info.has_critical_info() else "ask_for_info"


async def ask_for_info(state: AgentState) -> dict:
    print("\n[NODE] Asking user for more info...")
    reply = (
        "I couldn't identify the product from your message. "
        "Could you share the brand and product name "
        "(plus model number / purchase date if you have them)?\n\n"
        "Example: *'I have a Graco stroller from 2022'*"
    )
    return {
        "verdict": "Needs Info",
        "evidence": "",
        "messages": [AIMessage(content=reply)],
    }


async def retrieve_recalls(state: AgentState) -> dict:
    print("\n[NODE] Retrieving recalls...")
    info = state.get("product_info") or {}

    brand = (info.get("brand") or "").strip()
    product = (info.get("product") or "").strip()
    model = (info.get("model") or "").strip()

    parts = [p for p in (brand, product, model) if p and p.lower() != "none"]
    if parts:
        query = " ".join(parts) + " recall"
    else:
        query = _last_user_text(state)

    print(f"[DEBUG] Search query: '{query}'")

    docs = await anyio.to_thread.run_sync(search_recalls.invoke, query)
    attempts = state.get("retrieval_attempts", 0) + 1
    return {"retrieved_docs": docs, "retrieval_attempts": attempts}


async def grade_retrieval(state: AgentState) -> dict:
    print("\n[NODE] Grading retrieval relevance...")
    info = state.get("product_info") or {}
    docs = state.get("retrieved_docs", "")

    if not docs.strip():
        return {"retrieval_relevant": False}

    prompt = f"""You are a retrieval grader. Decide if the retrieved recall notices
are relevant to the user's product.

Product info: {json.dumps(info)}

Retrieved notices (excerpt):
{docs[:4000]}

Return relevant=True if any notice discusses this product or brand. Otherwise False."""

    grade = await _ainvoke_structured(prompt, RetrievalGrade)
    return {"retrieval_relevant": grade.relevant}


def route_after_grade(state: AgentState) -> Literal["judge", "rewrite_query"]:
    if state.get("retrieval_relevant", False):
        return "judge"
    if state.get("retrieval_attempts", 0) >= settings.max_retrieval_retries:
        return "judge"
    return "rewrite_query"


async def rewrite_query(state: AgentState) -> dict:
    print("\n[NODE] Rewriting query (retry)...")
    user_message = _last_user_text(state)
    info = state.get("product_info") or {}

    prompt = f"""Previous search returned no relevant results.
User message: {user_message}
Extracted info: {json.dumps(info)}

Generate a SHORT, GENERAL search query (2-5 words) that is likely to find
recall notices for this product. Return ONLY the query string."""

    response = await llm.ainvoke(prompt)
    new_query = _extract_text(response.content).strip().strip('"').strip("'")
    print(f"[DEBUG] Rewritten query: '{new_query}'")

    docs = await anyio.to_thread.run_sync(search_recalls.invoke, new_query)
    attempts = state.get("retrieval_attempts", 0) + 1
    return {"retrieved_docs": docs, "retrieval_attempts": attempts}


async def judge_applicability(state: AgentState) -> dict:
    print("\n[NODE] Judging applicability...")

    docs = state.get("retrieved_docs", "")
    info = state.get("product_info") or {}
    latest_user = _last_user_text(state)

    if not docs.strip():
        return {
            "verdict": "Needs Info",
            "evidence": "",
            "messages": [
                AIMessage(
                    content=(
                        "**Verdict:** Needs Info\n\n"
                        "I couldn't find any recall notices matching your product. "
                        "Could you share the brand name, model number, or purchase date?"
                    )
                )
            ],
        }

    system_prompt = """You are an AI safety assistant verifying product recalls.

Given the user's product details and the retrieved CPSC recall notices, decide if the user's product is affected.

Rules:
- 'Affected' ONLY if a notice explicitly names the brand/model AND covers the user's unit.
- 'Not Affected' if:
  (a) the notices clearly don't match the user's product, OR
  (b) the user gave a purchase/manufacture date and it falls OUTSIDE the affected date range / sales period stated in the notice, OR
  (c) the user gave a model number and it is NOT in the notice's affected model list.
- 'Needs Info' ONLY if the notice matches the brand/product but you genuinely cannot decide without more details (model number, date code, lot number) — and the user has NOT given a date that already rules it out.
- 'evidence' MUST be a verbatim quote from a notice (include a relevant quote even for Needs Info so the user sees why).
- 'explanation' is a clear, concise explanation for the user."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Extracted product info: {json.dumps(info)}"),
        HumanMessage(content=f"Latest user message: {latest_user}"),
        HumanMessage(content=f"Retrieved recall notices:\n\n{docs[:8000]}"),
    ]

    result = await _ainvoke_structured(messages, Verdict)

    final_reply = (
        f"**Verdict:** {result.verdict}\n\n"
        f"**Explanation:** {result.explanation}\n\n"
        f"**Official Evidence:** \"{result.evidence}\""
    )

    return {
        "verdict": result.verdict,
        "evidence": result.evidence,
        "messages": [AIMessage(content=final_reply)],
    }



# Graph builder


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)

    builder.add_node("parse_info", parse_product_info)
    builder.add_node("ask_for_info", ask_for_info)
    builder.add_node("retrieve", retrieve_recalls)
    builder.add_node("grade", grade_retrieval)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("judge", judge_applicability)

    builder.set_entry_point("parse_info")

    builder.add_conditional_edges(
        "parse_info",
        route_after_parse,
        {"ask_for_info": "ask_for_info", "retrieve": "retrieve"},
    )
    builder.add_edge("ask_for_info", END)
    builder.add_edge("retrieve", "grade")

    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"judge": "judge", "rewrite_query": "rewrite_query"},
    )
    builder.add_edge("rewrite_query", "grade")
    builder.add_edge("judge", END)

    return builder.compile(checkpointer=checkpointer)