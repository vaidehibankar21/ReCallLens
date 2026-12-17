"""Golden-dataset evaluation. Run: uv run python -m tests.evaluate"""
import asyncio
import json
import sys
import time

from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph
from src.config import get_settings

settings = get_settings()


async def run_evaluation() -> None:
    print("Starting RecallLens evaluation...")

    with open(settings.golden_dataset, "r", encoding="utf-8") as f:
        cases = json.load(f)

    # Fresh graph without checkpointer -> each case is an independent single-turn query.
    agent = build_graph()

    passed = 0
    failures: list[dict] = []
    t0 = time.perf_counter()

    for i, case in enumerate(cases, 1):
        query = case["query"]
        expected = case["expected_verdict"]
        print(f"\n[{i}/{len(cases)}] '{query}'")

        try:
            result = await agent.ainvoke({"messages": [HumanMessage(content=query)]})
            actual = result.get("verdict", "Unknown")
        except Exception as e:
            actual = f"ERROR: {e}"

        ok = expected.lower() in str(actual).lower()
        if ok:
            print(f"PASS (expected={expected})")
            passed += 1
        else:
            print(f"FAIL (expected={expected}, got={actual})")
            failures.append({"query": query, "expected": expected, "actual": actual})

    elapsed = time.perf_counter() - t0
    score = passed / len(cases) * 100 if cases else 0.0

    print("\n" + "=" * 60)
    print(f"Final Score: {passed}/{len(cases)} ({score:.1f}%)  in {elapsed:.1f}s")
    if failures:
        print("\nFailures:")
        for f in failures:
            print(f"  - '{f['query']}' -> expected={f['expected']}, got={f['actual']}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
    sys.exit(0)