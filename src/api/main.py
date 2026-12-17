"""FastAPI backend with SSE streaming + SQLite checkpointer."""
import json
import logging
import time
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from src.agent.graph import build_graph
from src.agent.tools import _get_retriever
from src.config import get_settings

logger = logging.getLogger("recalllens")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

settings = get_settings()

NODE_NAMES = {
    "parse_info", "ask_for_info", "retrieve", "grade", "rewrite_query", "judge",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start/stop the checkpointer + compiled agent, and preload retriever."""
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
        app.state.agent = build_graph(checkpointer)

        # Preload embedding model + Chroma + BM25 in a worker thread at startup.
        # Without this, the first user request waits ~60-90s for SentenceTransformer.
        logger.info("Preloading hybrid retriever (this may take ~30-60s on first run)...")
        await anyio.to_thread.run_sync(_get_retriever)
        logger.info("Retriever preloaded.")

        logger.info("Agent + checkpointer ready (db=%s)", settings.checkpoint_db)
        yield


app = FastAPI(
    title="RecallLens API",
    description="Agentic AI for checking CPSC product recalls",
    version="2.1.0",
    lifespan=lifespan,
)


# Schemas


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="default_thread", max_length=128)


class ChatResponse(BaseModel):
    reply: str
    verdict: str | None = None


# Endpoints

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Non-streaming single-shot chat."""
    config = {"configurable": {"thread_id": request.thread_id}}
    inputs = {"messages": [HumanMessage(content=request.message)]}

    start = time.perf_counter()
    try:
        result = await app.state.agent.ainvoke(inputs, config=config)
    except Exception as e:
        logger.exception("agent failed")
        raise HTTPException(status_code=500, detail=str(e))

    final_msg = result["messages"][-1]
    content = final_msg.content if hasattr(final_msg, "content") else str(final_msg)

    logger.info(
        "chat completed",
        extra={
            "thread_id": request.thread_id,
            "verdict": result.get("verdict"),
            "latency_ms": (time.perf_counter() - start) * 1000,
        },
    )
    return ChatResponse(reply=content, verdict=result.get("verdict"))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """SSE stream: node status updates + final result."""
    config = {"configurable": {"thread_id": request.thread_id}}
    inputs = {"messages": [HumanMessage(content=request.message)]}

    async def event_generator():
        try:
            async for event in app.state.agent.astream_events(
                inputs, config=config, version="v2"
            ):
                kind = event["event"]
                name = event.get("name", "")

                if name not in NODE_NAMES:
                    continue

                if kind == "on_chain_start":
                    yield f"data: {json.dumps({'type': 'node_start', 'node': name})}\n\n"

                elif kind == "on_chain_end":
                    output = event.get("data", {}).get("output", {})
                    if name in ("judge", "ask_for_info") and isinstance(output, dict):
                        messages = output.get("messages", [])
                        if messages:
                            msg = messages[-1]
                            content = msg.content if hasattr(msg, "content") else str(msg)
                            yield f"data: {json.dumps({'type': 'result', 'content': content})}\n\n"

                    yield f"data: {json.dumps({'type': 'node_end', 'node': name})}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:
            logger.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   
            "Connection": "keep-alive",
        },
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": app.version}