"""Live integration checks. Uses the signed-in Codex allowance, serially."""

import json
import sqlite3
import time
import uuid

from codex_bridge.workshop import ROOT, LocalTrace, configure


def main():
    configure()
    from codex_bridge.launch import ensure_bridge
    ensure_bridge()
    from agents import create_db_agent, create_docs_agent, create_supervisor_agent
    from config import DEFAULT_MODEL, DEFAULT_DB_PATH
    from langchain.chat_models import init_chat_model
    from pydantic import BaseModel

    results = {"model_alias": DEFAULT_MODEL, "checks": []}
    started = time.monotonic()
    trace = LocalTrace()
    llm = init_chat_model(DEFAULT_MODEL, timeout=240, max_retries=0)
    class Score(BaseModel):
        reasoning: str
        score: bool
    score = llm.with_structured_output(Score).invoke(
        'Is the statement "2 + 2 = 4" correct?', config={"callbacks": [trace]})
    assert score.score is True
    results["checks"].append({"name": "structured_json", "passed": True})
    print("PASS structured JSON evaluator response", flush=True)

    streamed = "".join(chunk.content or "" for chunk in llm.stream(
        "Reply with exactly STREAM_OK", config={"callbacks": [trace]}))
    assert "STREAM_OK" in streamed
    results["checks"].append({"name": "buffered_streaming", "passed": True})
    print("PASS Chat Completions streaming compatibility", flush=True)

    with sqlite3.connect(DEFAULT_DB_PATH) as db:
        order_id, status, tracking = db.execute(
            "SELECT order_id, status, tracking_number FROM orders WHERE tracking_number IS NOT NULL ORDER BY order_id LIMIT 1").fetchone()
    db_agent = create_db_agent()
    session = {"configurable": {"thread_id": uuid.uuid4().hex}, "callbacks": [trace], "recursion_limit": 16}
    first = db_agent.invoke({"messages": [{"role": "user", "content": f"What is the status of order {order_id}?"}]}, session)
    answer = first["messages"][-1].content
    assert status.lower() in answer.lower(), answer
    assert any(t["name"] == "get_order_status" for t in trace.tools)
    results["checks"].append({"name": "real_database_tool", "passed": True, "answer": answer})
    print("PASS real database tool through original LangGraph agent", flush=True)
    second = db_agent.invoke({"messages": [{"role": "user", "content": "What is the tracking number for that same order?"}]}, session)
    followup = second["messages"][-1].content
    assert tracking in followup, followup
    results["checks"].append({"name": "conversation_memory", "passed": True, "answer": followup})
    print("PASS follow-up conversation memory", flush=True)

    supervisor = create_supervisor_agent(create_db_agent(), create_docs_agent())
    result = supervisor.invoke({"messages": [{"role": "user", "content":
        f"Please check order {order_id}'s status, and also explain your laptop return policy."}]},
        {"configurable": {"thread_id": uuid.uuid4().hex}, "callbacks": [trace], "recursion_limit": 20})
    final = result["messages"][-1].content
    names = {t["name"] for t in trace.tools}
    assert {"database_specialist", "documentation_specialist", "search_policy_docs"} <= names, names
    assert status.lower() in final.lower() and "30" in final and "14" in final, final
    results["checks"].append({"name": "supervisor_and_local_rag", "passed": True, "answer": final})
    print("PASS supervisor delegation and local document retrieval", flush=True)
    results.update(trace.summary())
    results["elapsed_seconds"] = round(time.monotonic() - started, 2)
    folder = ROOT / "local_results"
    folder.mkdir(exist_ok=True)
    output = folder / "codex-smoke.json"
    output.write_text(json.dumps(results, indent=2))
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
