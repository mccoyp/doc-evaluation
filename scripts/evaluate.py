"""
Evaluate the doc-reading agent using Azure AI Foundry evaluators.

Runs the agent against every entry in the evaluation dataset and scores
the responses with IntentResolutionEvaluator and TaskAdherenceEvaluator.
"""

import json
import os
from pathlib import Path

from azure.ai.evaluation import (
    AzureOpenAIModelConfiguration,
    IntentResolutionEvaluator,
    TaskAdherenceEvaluator,
    evaluate,
)
from dotenv import load_dotenv

from agent import (
    create_doc_agent,
    get_agents_client,
    query_agent,
)

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EVAL_DATASET = DATA_DIR / "eval_dataset.jsonl"
EVAL_INPUT = DATA_DIR / "eval_input.jsonl"
OUTPUT_DIR = DATA_DIR / "results"


def generate_agent_responses():
    """Run the agent on each eval query and write input for the evaluators."""
    client = get_agents_client()
    agent = create_doc_agent(client)
    print(f"Agent created: {agent.name} (ID: {agent.id})")

    rows = []
    with open(EVAL_DATASET) as f:
        entries = [json.loads(line) for line in f if line.strip()]

    try:
        for i, entry in enumerate(entries, 1):
            query = entry["query"]
            print(f"[{i}/{len(entries)}] {query}")
            response = query_agent(client, agent, query)
            rows.append(
                {
                    "query": query,
                    "response": response,
                    "ground_truth": entry.get("ground_truth", ""),
                    "expected_topic": entry.get("expected_topic", ""),
                }
            )
    finally:
        client.delete_agent(agent.id)
        print("Agent cleaned up.")

    EVAL_INPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_INPUT, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} rows to {EVAL_INPUT}")
    return EVAL_INPUT


def run_evaluation(data_path: Path):
    """Run batch evaluation on previously generated agent responses."""
    openai_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    openai_deployment = os.environ["AZURE_OPENAI_DEPLOYMENT"]
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")

    model_config = AzureOpenAIModelConfiguration(
        azure_endpoint=openai_endpoint,
        azure_deployment=openai_deployment,
        api_key=api_key,
    )

    evaluators = {
        "intent_resolution": IntentResolutionEvaluator(model_config=model_config),
        "task_adherence": TaskAdherenceEvaluator(model_config=model_config),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = evaluate(
        data=str(data_path),
        evaluators=evaluators,
        output_path=str(OUTPUT_DIR),
    )

    print("\n=== Evaluation Results ===")
    for metric, value in result.get("metrics", {}).items():
        print(f"  {metric}: {value}")
    if "studio_url" in result:
        print(f"\nView in Foundry portal: {result['studio_url']}")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the doc-reading agent")
    parser.add_argument(
        "--skip-agent",
        action="store_true",
        help="Skip agent inference; use existing eval_input.jsonl",
    )
    args = parser.parse_args()

    if args.skip_agent:
        if not EVAL_INPUT.exists():
            raise FileNotFoundError(
                f"{EVAL_INPUT} not found. Run without --skip-agent first."
            )
        data = EVAL_INPUT
    else:
        data = generate_agent_responses()

    run_evaluation(data)
