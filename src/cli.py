"""Terminal client for RecallLens — single, batch, and interactive modes."""
import argparse
import asyncio
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.agent.graph import build_graph
from src.config import get_settings

settings = get_settings()


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def print_result(result: dict) -> None:
    final = result["messages"][-1]
    print("\n" + "=" * 60)
    print(extract_text(final.content))
    print("=" * 60)
    print(f"Verdict: {result.get('verdict', 'Unknown')}")
    print(f"Retrieval attempts: {result.get('retrieval_attempts', 0)}")


async def run_once(message: str, thread_id: str) -> None:
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
        agent = build_graph(checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )
        print_result(result)


async def run_interactive(thread_id: str) -> None:
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
        agent = build_graph(checkpointer)
        config = {"configurable": {"thread_id": thread_id}}
        print(f"RecallLens CLI — thread '{thread_id}'")
        print("Type 'exit' / 'quit' to stop.\n")
        while True:
            try:
                msg = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not msg or msg.lower() in ("exit", "quit", "q"):
                break
            try:
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=msg)]},
                    config=config,
                )
                print_result(result)
                print()
            except Exception as e:
                print(f"[error] {e}\n")


async def run_batch(messages: list[str], thread_prefix: str) -> None:
    run_id = uuid.uuid4().hex[:8]
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as checkpointer:
        agent = build_graph(checkpointer)
        for i, msg in enumerate(messages, 1):
            print(f"\n[{i}/{len(messages)}] {msg}")
            config = {"configurable": {"thread_id": f"{thread_prefix}-{run_id}-{i}"}}
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content=msg)]},
                config=config,
            )
            print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="recalllens",
        description="Query the RecallLens agent from the terminal.",
    )
    parser.add_argument("message", nargs="?", help="Single query to run")
    parser.add_argument("--thread", "-t", default=None, help="Thread ID (optional)")
    parser.add_argument("--interactive", "-i", action="store_true", help="REPL mode")
    parser.add_argument("--batch", nargs="+", metavar="MSG", help="Run multiple one-shot queries")
    args = parser.parse_args()

    if args.interactive:
        thread_id = args.thread or f"interactive-{uuid.uuid4().hex[:8]}"
        asyncio.run(run_interactive(thread_id))
    elif args.batch:
        asyncio.run(run_batch(args.batch, args.thread or "batch"))
    elif args.message:
        thread_id = args.thread or f"single-{uuid.uuid4().hex[:8]}"
        asyncio.run(run_once(args.message, thread_id))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()