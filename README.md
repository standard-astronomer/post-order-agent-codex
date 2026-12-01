# Post-order Agent Workshop with Codex CLI

A customer support agent system featuring:
- **Multi-agent architecture** with specialized Database and Documents agents coordinated by a Supervisor
- **Human-in-the-loop (HITL)** customer verification with LangGraph primitives
- **Evaluation-driven development** using offline evaluation to identify and fix bottlenecks
- **Production deployment** to LangSmith with online evaluation and data flywheels for continuous improvement

This is an updated, independently maintained version of LangChain's
[LangSmith Agent Lifecycle Workshop](https://github.com/langchain-ai/langsmith-agent-lifecycle-workshop),
based on upstream commit [`315d137`](https://github.com/langchain-ai/langsmith-agent-lifecycle-workshop/commit/315d13799867faaeaaf4dfc35dba30ea3467a952).
The original TechHub agents, notebooks, synthetic data, and evaluation rubric are
included under the [Apache 2.0 license](LICENSE).

This version adds 
- Evals to handle scenarios where the user doesn't remember there Order ID
- Evals to asks for details across orders placed over a year or more, and
- Request refunds for ambiguous cases where a real agent intervention is required.

This version also adds a local adapter so you can use your **Codex CLI
signed in with an eligible ChatGPT subscription**. The adapter invokes
`codex exec` with your existing ChatGPT login. Model calls use the Codex
allowance on that account. The core local path requires no separate OpenAI API
key. LangGraph still runs the tools and manages conversation state.

## Run locally with Codex

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the
[Codex CLI](https://learn.chatgpt.com/docs/cli), then sign in to Codex with ChatGPT
and check that `codex login status` reports that you are signed in with ChatGPT.

```bash
git clone https://github.com/standard-astronomer/post-order-agent-codex-workshop.git
cd post-order-agent-codex-workshop
uv sync --frozen
uv run --frozen python -m codex_bridge.setup
uv run --frozen python -m data.data_generation.build_vectorstore
uv run --frozen jupyter lab local_codex_workshop.ipynb
```

The first code cell starts the local adapter. The first vector store build
downloads the Hugging Face embedding model. The setup command defaults to
`gpt-6.2-sol`; use `--model <model-id>` if your Codex account uses another model.

- **Start here:** [Local Codex walkthrough](local_codex_workshop.ipynb), covering order lookup, memory, document search, traces, and evaluations.
- **Original lessons:** [Module 1 notebooks](workshop_modules/module_1) and [Module 2 baseline evaluation](workshop_modules/module_2/section_1_baseline_evaluation.ipynb).
- **Setup details, optional LangSmith tracing, and supported features:** [Local Codex guide](CODEX_LOCAL.md).

Local evaluations work without LangSmith. The original hosted experiments and
deployment exercises use separate LangSmith setup. Codex usage limits apply.

A customer support agent system featuring:
- **Multi-agent architecture** with specialized Database and Documents agents coordinated by a Supervisor
- **Human-in-the-loop (HITL)** customer verification with LangGraph primitives
- **Evaluation-driven development** using offline evaluation to identify and fix bottlenecks
- **Production deployment** to LangSmith with online evaluation and data flywheels for continuous improvement

### Embedding Configuration (Optional)

By default, the vectorstore uses **HuggingFace embeddings** (local model, no API key required). If you're in an environment where downloading models from HuggingFace is restricted, you can use **OpenAI embeddings** instead:

```bash
# Add to your .env file:
EMBEDDING_PROVIDER=openai

# Rebuild the vectorstore with OpenAI embeddings
uv run python data/data_generation/build_vectorstore.py
```

### Model access: direct keys or the LLM Gateway

Every module reads its models from `config.py` (Modules 1-4) or `managed_agent/model.py` (Module 6), which pick
whichever path your environment supports. No notebook needs to know which one is active.

| Path | Set in `.env` | Notes |
|---|---|---|
| **Direct provider keys** (default) | `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY` | Simplest. OpenAI only, Anthropic only, or both (cross-provider fallback) |
| **LLM Gateway** | `LANGSMITH_GATEWAY="true"` + `LANGSMITH_GATEWAY_API_KEY` | No provider key on your machine; spend caps and policies apply. `LANGSMITH_API_KEY_GATEWAY` and `LC_GATEWAY_KEY` are accepted as aliases |
| **Gateway env file** (machines IT has provisioned) | `GATEWAY_ENV_FILE=/path/to/gateway_env` | For shells that load provider base URLs + keys only in interactive terminals, which a Jupyter kernel never sees. On LangChain-managed Macs: `/etc/lc_internal/gateway_env` |

Use one path per `.env`: provider keys win if several are set.

**The Gateway key must be workspace-scoped, and its workspace must hold the provider secrets.** The
[LLM Gateway](https://docs.langchain.com/langsmith/llm-gateway) reads provider keys (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `TYPESAFE_API_KEY` for Jev) from the workspace the API key belongs to, and
[organization-scoped keys aren't supported](https://docs.langchain.com/langsmith/llm-gateway-authentication#use-a-workspace-scoped-key).
A `424 Required workspace secret ... is missing` means that workspace lacks the secret; a `403` means the key
lacks `gateway:invoke`. A workspace admin adds the provider secrets and issues a service key (ideally with a
spend cap under **LLM Gateway > Cost Controls**).

**Jev** (Module 4 Section 3, Module 5 Section 4) uses its own key, so a key that only has Jev doesn't break
your model calls: `JEV_API_KEY` (e.g. a workshop key), else `LANGSMITH_API_KEY` aimed at another workspace
with `JEV_WORKSPACE_ID`, else `LC_GATEWAY_KEY` (on LangChain-managed Macs; set `GATEWAY_ENV_FILE` if you start
Jupyter from a terminal), else the Gateway key above. `verify_setup.py` prints which one Jev uses. Without
a working key, the Jev cells skip themselves.

This covers chat models (`langchain-anthropic>=1.5.1` / `langchain-openai>=1.4.1`, already the repo minimums).
If `EMBEDDING_PROVIDER=openai`, embeddings need their own Gateway setup, since `LANGSMITH_GATEWAY` doesn't
cover them:

```bash
OPENAI_API_KEY="<workspace-scoped-langsmith-key>"
OPENAI_BASE_URL="https://gateway.smith.langchain.com/openai/v1"
```

**Check your setup before Module 1:**

```bash
uv run python verify_setup.py              # prints the active path and models, then calls each model once
uv run python verify_setup.py --no-calls   # resolve and print only
```

It prints variable names only, never values, and maps a `424`/`401`/`403` to the fix.

## Continuous Evaluation (CI/CD)

The upstream workshop includes a GitHub Actions regression gate that evaluates PRs
on the Module 2 baseline dataset. In this version the workflows are stored as
examples under `.github/workflow-examples/`. Enable them after configuring the
required credentials if you want to run the CI/CD exercises.

- **See it in code:** [`evals/run_ci_eval.py`](evals/run_ci_eval.py) and [the workflow example](.github/workflow-examples/eval-regression.yml).
- **See it explained:** [`workshop_modules/module_3/section_3_cicd_regression_gate.ipynb`](workshop_modules/module_3/section_3_cicd_regression_gate.ipynb)
- **Demo it live:** run `./scripts/demo_ci_pr.sh` to open a throwaway PR that only touches `evals/DEMO_TRIGGER.md` — no real agent/eval code changes — so you can show the gate triggering and passing (or failing) an audience without needing a real code change every time. Close the PR without merging when you're done.

## Repo Structure

```
langsmith-agent-lifecycle-workshop/
├── workshop_modules/        # Interactive Jupyter notebooks
│   ├── module_1/            # Agent Development (4 sections)
│   ├── module_2/            # Evaluation & Improvement (3 sections + bonus)
│   ├── module_3/            # Deployment & Continuous Improvement (3 sections)
│   ├── module_4/            # Deep Agents 101 (1 section) + 201 harness engineering (2 sections)
│   └── module_6/            # Deploying to production: MDA, runtime, sandboxes (2 sections)
│
├── managed_agent/           # Module 6: the TechHub agent as a Managed Deep Agent (own uv project)
│
├── agents/                  # Reusable agent factory functions
│   ├── db_agent.py          # Database queries (rigid tools)
│   ├── sql_agent.py         # Flexible SQL generation (improved)
│   ├── docs_agent.py        # RAG for product docs & policies
│   ├── supervisor_agent.py  # Multi-agent coordinator
│   └── supervisor_hitl_agent.py  # Full verification + routing system
│
├── tools/                   # Database & document search tools
│   ├── database.py          # 6 DB tools (orders, products, SQL)
│   └── documents.py         # 2 RAG tools (products, policies)
│
├── evaluators/              # Evaluation metrics
│   └── evaluators.py        # Correctness & tool call counters
│
├── evals/                   # CI/CD regression gate
│   ├── run_ci_eval.py       # Runs Module 2 evaluators, gates on threshold
│   └── DEMO_TRIGGER.md      # No-op file for demoing the CI gate via a PR
│
├── deployments/             # Production-ready graph configurations
│   ├── db_agent_graph.py                   # Baseline database agent
│   ├── docs_agent_graph.py                 # RAG documents agent
│   ├── sql_agent_graph.py                  # Improved SQL agent
│   ├── supervisor_agent_graph.py           # Basic supervisor
│   ├── supervisor_hitl_agent_graph.py      # Supervisor with verification
│   └── supervisor_hitl_sql_agent_graph.py  # Complete system (best)
│
├── data/                    # Complete dataset & generation scripts
│   ├── structured/          # SQLite DB + JSON files
│   ├── documents/           # Markdown docs for RAG
│   ├── vector_stores/       # Pre-built vectorstore
│   └── data_generation/     # Scripts to regenerate data
│
├── scripts/                 # Maintenance & demo scripts
│   └── demo_ci_pr.sh        # Opens a throwaway PR to demo the eval gate
│
├── .github/workflow-examples/ # Upstream CI/CD examples
│   ├── eval-regression.yml  # Eval Regression Gate (this section)
│   └── simulate_traffic.yml # Simulated production traffic for demos
│
├── config.py                # Workshop-wide configuration
├── langgraph.json           # LangGraph deployment config
└── pyproject.toml           # Dependencies
```


## Dataset Overview

The **TechHub dataset** is a high-quality synthetic e-commerce dataset:
- **50 customers** across consumer, corporate, and home office segments
- **25 products** (laptops, monitors, keyboards, audio, accessories)
- **250 orders** spanning 2 years with realistic patterns
- **439 order items** with product affinity patterns
- **SQLite database** (156 KB) with full schema and indexes
- **30 documents** (25 product specs + 5 policies) for RAG

All data is ready to use! See `data/data_generation/README.md` for details.

## Additional Resources

### Documentation
- **Data Generation Guide:** `data/data_generation/README.md` - Complete dataset documentation
- **Database Schema:** `data/structured/SCHEMA.md` - Full schema reference
- **RAG Documents:** `data/documents/DOCUMENTS_OVERVIEW.md` - Document corpus guide
- **Agent Architecture:** `agents/README.md` - Agent factory patterns
