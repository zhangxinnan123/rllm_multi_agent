"""Pure inference runner for the orchestrator–subagent workflow.

Mirrors examples/solver_judge/run_solver_judge_flow.py.

Usage:
    # Start retrieval server first:
    bash examples/search/retrieval/launch_server.sh

    # Start vLLM server:
    vllm serve Qwen/Qwen3-4B --port 30000

    # Run inference:
    python examples/orchestrator_subagent/run.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from transformers import AutoTokenizer

from rllm.data.dataset import DatasetRegistry
from rllm.engine import OpenAIEngine
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine

from workflow import OrchestratorSubAgentWorkflow


def load_data(test_size: int = 100, data_source: str | None = None):
    # Dataset name matches what prepare_data.py registers
    dataset_name = f"qa_{data_source}" if data_source else "qa_all"
    test_dataset = DatasetRegistry.load_dataset(dataset_name, "test")
    if test_dataset is None:
        raise RuntimeError(
            f"Dataset '{dataset_name}' not found. Run:\n"
            f"  python prepare_data.py --source {data_source or ''}"
        )
    data = test_dataset.get_data()
    if test_size and test_size < len(data):
        data = data[:test_size]
    return data


def evaluate_results(episodes):
    if not episodes:
        print("No results.")
        return
    total = len(episodes)
    correct = sum(1 for e in episodes if e.is_correct)
    rewards = [e.metrics.get("reward", 0.0) for e in episodes]
    f1s = [e.metrics.get("f1", 0.0) for e in episodes]
    ems = [e.metrics.get("exact_match", 0.0) for e in episodes]
    avg_reward = sum(rewards) / total
    avg_f1 = sum(f1s) / total
    avg_em = sum(ems) / total
    print(f"Total: {total}")
    print(f"Accuracy (F1>=0.3 or EM): {correct}/{total} = {correct / total:.2%}")
    print(f"Avg reward:               {avg_reward:.4f}")
    print(f"Avg F1:                   {avg_f1:.4f}")
    print(f"Avg EM:                   {avg_em:.2%}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-32B-Instruct")
    base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:30000/v1")
    retrieval_url = os.environ.get("RETRIEVAL_SERVER_URL", "http://127.0.0.1:8010")
    n_parallel = int(os.environ.get("N_PARALLEL", "16"))
    # test_size = int(os.environ.get("TEST_SIZE", "200"))
    test_size = None
    use_think_prompt = os.environ.get("USE_THINK_PROMPT", "1") == "1"
    # DATA_SOURCE options (test split counts):
    #   hotpotqa: 7,405 | nq: 3,610 | triviaqa: 11,313 | popqa: 14,267
    #   2wikimultihopqa: 12,576 | musique: 2,417 | bamboogle: 125
    # Leave unset (or empty) to use all sources combined (dataset name: qa_all)
    data_source = os.environ.get("DATA_SOURCE", "musique") or None

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    rollout_engine = OpenAIEngine(
        model=model_name,
        tokenizer=tokenizer,
        max_prompt_length=8192,
        max_response_length=4096,
        base_url=base_url,
        api_key="EMPTY",
        sampling_params={"temperature": 0.6, "top_p": 0.95},
    )

    engine = AgentWorkflowEngine(
        workflow_cls=OrchestratorSubAgentWorkflow,
        workflow_args={
            "max_rounds": 4,
            "max_searches": 5,
            "retry_limit": 5,
            "retrieval_server_url": retrieval_url,
            "use_think_prompt": use_think_prompt,
        },
        rollout_engine=rollout_engine,
        config=None,
        n_parallel_tasks=n_parallel,
        retry_limit=2,
        raise_on_error=False,
    )

    tasks = load_data(test_size=test_size, data_source=data_source)
    print(f"Loaded {len(tasks)} tasks, running with {n_parallel} parallel workflows...")

    results = asyncio.run(engine.execute_tasks(tasks))

    evaluate_results(results)

    os.makedirs("logs", exist_ok=True)
    with open("logs/orchestrator_subagent_results.json", "w") as f:
        json.dump([e.model_dump(mode="json") for e in results], f, indent=2)
    print("Results saved to logs/orchestrator_subagent_results.json")
