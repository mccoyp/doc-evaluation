# Doc-Reading Agent Evaluation (Azure AI Foundry)

Evaluates an AI agent's ability to read, navigate, and answer questions about documentation in a GitHub repository (Azure SDK for Python).

## What It Does

1. **Agent** (`scripts/agent.py`) — Creates a Foundry agent with `read_doc` and `list_docs` tools that read files from a local repo clone.
2. **Dataset** (`data/eval_dataset.jsonl`) — Curated queries covering installation, authentication, changelogs, migration guides, testing, and contributing docs.
3. **Evaluation** (`scripts/evaluate.py`) — Runs the agent on every query, then scores responses with Foundry's `IntentResolutionEvaluator` and `TaskAdherenceEvaluator`.

## Prerequisites

- Python 3.8+
- Azure subscription with an AI Foundry project
- A deployed model (e.g. `gpt-4o`)
- A local clone of the target repo (defaults to `azure-sdk-for-python`)

## Setup

```bash
cd doc-eval-foundry
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your Foundry endpoint, model deployment, and repo path
```

## Usage

### Interactive Agent

```bash
python scripts/agent.py
```

Ask documentation questions interactively. The agent will use its tools to read files and answer.

### Run Evaluation

```bash
# Full run: create agent, generate responses, evaluate
python scripts/evaluate.py

# Re-evaluate existing responses (skip agent inference)
python scripts/evaluate.py --skip-agent
```

Results are written to `data/results/` and linked to the Foundry portal.

## Evaluation Metrics

| Metric | What It Measures | Scale |
|---|---|---|
| **Intent Resolution** | Did the agent understand what the user was asking? | 1–5 |
| **Task Adherence** | Did the response actually answer the question using the docs? | 1–5 |

Scores ≥ 3 are passing by default.

## Customizing the Dataset

Add rows to `data/eval_dataset.jsonl` — one JSON object per line:

```json
{"query": "Your question", "expected_topic": "category", "doc_path": "path/in/repo.md", "ground_truth": "Expected answer summary"}
```
