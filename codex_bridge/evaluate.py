"""Run the original Module 2 dataset/judge locally, without LangSmith hosting."""

import argparse
from datetime import datetime, timezone
import json
import time
import uuid

from codex_bridge.workshop import ROOT, LocalTrace, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", default="8,9,10", help="Example numbers, or 'all' for all 12 cases")
    args = parser.parse_args()
    configure()
    from codex_bridge.launch import ensure_bridge
    ensure_bridge()
    from agents import create_sql_agent, create_supervisor_hitl_agent
    from evaluators import correctness_evaluator
    from langchain_core.runnables import RunnableConfig

    cases = json.loads((ROOT / "workshop_modules/module_2/baseline_dataset.json").read_text())
    ids = None if args.examples == "all" else {int(n) for n in args.examples.split(",")}
    cases = [case for case in cases if ids is None or case["metadata"]["example_number"] in ids]
    if not cases:
        raise SystemExit("No dataset examples matched.")
    # This is the Module 2 SQL-improved variant. Report its identity explicitly.
    agent = create_supervisor_hitl_agent(db_agent=create_sql_agent())
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "agent": "original supervisor HITL + SQL specialist (Module 2 variant)",
              "dataset": "workshop_modules/module_2/baseline_dataset.json",
              "judge": "original correctness_evaluator rubric via Codex",
              "cases": []}
    folder = ROOT / "local_results"
    folder.mkdir(exist_ok=True)
    output = folder / "codex-evaluation.json"
    for case in cases:
        trace, start = LocalTrace(), time.monotonic()
        number = case["metadata"]["example_number"]
        record = {"example_number": number, "question": case["inputs"]["question"],
                  "reference": case["outputs"]["answer"]}
        print(f"Running example {number}: {case['metadata']['category']}", flush=True)
        try:
            config: RunnableConfig = {"configurable": {"thread_id": uuid.uuid4().hex},
                                      "callbacks": [trace], "recursion_limit": 40}
            state = agent.invoke({"messages": [{"role": "user", "content": record["question"]}]}, config)
            if state.get("__interrupt__"):
                raise RuntimeError("Agent requested human input; this example did not complete.")
            record["answer"] = state["messages"][-1].content
            # The evaluator itself also uses the proxy; no hosted Client.evaluate call.
            record["evaluation"] = correctness_evaluator(
                case["inputs"], {"answer": record["answer"]}, case["outputs"])
            record["status"] = "completed"
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500])
        record.update(trace.summary())
        record["elapsed_seconds"] = round(time.monotonic() - start, 2)
        report["cases"].append(record)
        report["summary"] = {"total": len(report["cases"]),
                             "completed": sum(c["status"] == "completed" for c in report["cases"]),
                             "passed": sum(c.get("evaluation", {}).get("score") is True for c in report["cases"]),
                             "errors": sum(c["status"] == "error" for c in report["cases"])}
        output.write_text(json.dumps(report, indent=2))
        print(f"Example {number}: {record['status']}; score={record.get('evaluation', {}).get('score')}", flush=True)
    print(json.dumps(report["summary"]), flush=True)
    print(f"Saved {output}", flush=True)
    if report["summary"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
