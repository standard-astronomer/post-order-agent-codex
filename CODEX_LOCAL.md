# Run the workshop with your existing Codex subscription

Follow [Run locally with Codex](README.md#run-locally-with-codex) for a fresh
checkout. The first cell of `local_codex_workshop.ipynb` starts the adapter. If
you want to open an original workshop notebook first, run
`uv run --frozen python -m codex_bridge.launch` from the repository root before
starting Jupyter. Restart the notebook kernel after changing `.env`.

The original agents, LangGraph graphs, memory, database tools, document search,
and Module 2 correctness rubric are unchanged. Only `.env` routes model requests
to the new adapter. `OPENAI_API_KEY` holds a generated **local adapter token**;
it is not an OpenAI API key and cannot spend API credits. It stays in the
Git-ignored, owner-readable `.env`. Never paste the token into an external service.

## What runs

```text
Original LangChain/OpenAI client
    → http://127.0.0.1:8766/v1/chat/completions
    → codex exec using the existing ChatGPT login
    → actual model gpt-6.2-sol
```

`workshop-local` is an explicit adapter alias for `CODEX_BRIDGE_MODEL` in `.env`.
Responses identify the actual model. Other model names are rejected rather than
silently substituted. Codex is forced to use ChatGPT authentication; provider API
credentials and the local base URL are removed from its child environment. No
API billing fallback exists. Your Codex usage limits still apply.

The adapter is a small compatibility layer, not a complete implementation of the
OpenAI API. It uses Codex's documented JSON output schema to produce a next-message
envelope. It validates function names and arguments, and returns normal tool calls
to LangGraph. **LangGraph executes the tools and owns conversation memory.** The
Codex subprocess gets the complete message history for each request and runs
ephemerally with its coding, app, browser, and shell tools disabled.

Supported: text Chat Completions, function calling (including forced choice),
JSON schema/object outputs, synchronous/asynchronous OpenAI clients, and buffered
SSE streaming. Streaming returns chunks after generation completes, not live
token-by-token output. JSON-schema responses are generated inside a JSON-string
envelope, then validated against the exact caller schema. This preserves optional
fields and TypedDict schemas without silently changing them to Codex's stricter
schema dialect. Invalid outputs return an error. The legacy `temperature=0` value is accepted as a documented
no-op; Codex controls sampling. Other unsupported sampling controls fail explicitly.

Local embeddings reuse the downloaded Hugging Face model. The adapter does not
provide an embeddings endpoint. It binds only to loopback, checks a local bearer
token, rejects browser-origin requests, and does not log request bodies or keys.

## Checks and evaluations

From this project, with the workshop's `uv` on PATH:

```sh
uv run --frozen python -m codex_bridge.smoke
uv run --frozen python -m codex_bridge.evaluate --examples 8,9,10
uv run --frozen python -m codex_bridge.evaluate --examples all
uv run --frozen python -m unittest discover -s tests -p test_codex_bridge.py -v
```

The notebook runs the evaluation command with its own Python interpreter.

Results are in `local_results/codex-smoke.json` and
`local_results/codex-evaluation.json`. The evaluator uses the original 12-example
Module 2 dataset, the SQL-improved supervisor/HITL agent, and the original
correctness rubric. Its default three-example subset covers policy retrieval,
combined product/warranty questions, and verified account lookup. It records
failures separately from scores and never treats an interrupted run as successful.
Agent token totals in the evaluation report exclude the separate judge call;
the smoke report counts all its instrumented calls. These small checks are not
a production accuracy estimate, and using the same model as agent and judge can
produce correlated errors.

## Optional LangSmith tracing

The local walkthrough and local eval command work without LangSmith. To send
traces to your own workspace, register an agent in LangSmith and set these
variables in `.env`. Use the agent ID shown in LangSmith and add the workspace
ID if the key needs an explicit workspace.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your-langsmith-key>
LANGSMITH_AGENT_ID=<your-langsmith-agent-id>
LANGSMITH_AGENT_ENVIRONMENT=local
# LANGSMITH_WORKSPACE_ID=<your-workspace-id>
```

If you previously set `LANGSMITH_PROJECT`, remove it when using the agent ID
and environment. Hosted experiments in the original Module 2 notebooks need
permission to create datasets and log results. Use `max_concurrency=1` for
those experiments with this adapter. The standalone tool-count demo in
Module 2 Section 1 names the upstream tracing project. You can skip that demo
or point it at your own tracing project.

## Scope and limits

- Module 1's core model calls can use the adapter without agent-code changes.
- The original Module 2 `Client.evaluate` and hosted dataset cells still need
  LangSmith. Use the local evaluator above to work without that service.
- Modules 3–6 deployment, Jev, provider-hosted search/tool-search, Harbor, and
  pinned-model comparisons are not made local by this adapter. They remain outside
  the verified path. A hardcoded model or `/responses` request fails clearly.
- Do not expose this personal learning adapter as a public service.
- Each model call starts Codex, resends the conversation, and adds Codex runtime
  overhead. This is slower and can consume more of your allowance than an ordinary
  API request. Run evaluations serially; the server serializes model execution.
- This is an adapted model environment, so old workshop accuracy numbers are not
  directly comparable. Keep fresh evaluation baselines.

Use `uv run --frozen python -m codex_bridge.server` to run the adapter in the
foreground, then stop it with Ctrl-C. The automatic launcher records its PID
and startup log under `.codex-workshop/` in the checkout.
Stopping Jupyter does not stop the detached adapter. Restart it after editing
adapter source or `CODEX_BRIDGE_MODEL`.

Protocol references: [Codex non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode),
[Codex configuration](https://learn.chatgpt.com/docs/config-file/config-reference).
