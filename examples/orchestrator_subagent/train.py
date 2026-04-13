"""Train the orchestrator–subagent workflow on HotpotQA."""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import hydra
from omegaconf import DictConfig

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer

from evaluator import hotpotqa_reward
from workflow import OrchestratorSubAgentWorkflow


def make_search_tool():
    """Return a sync search callable that hits the local retrieval server."""
    retrieval_url = os.environ.get("RETRIEVAL_SERVER_URL", "http://127.0.0.1:8000")

    def search(query: str) -> str:
        import requests
        try:
            resp = requests.post(
                f"{retrieval_url}/search",
                json={"query": query, "k": 3},
                timeout=10,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return "\n\n".join(r.get("text", "") for r in results)
        except Exception as e:
            return f"Search error: {e}"

    return search


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(cfg: DictConfig):
    train_dataset = DatasetRegistry.load_dataset("hotpotqa", "train")
    val_dataset = DatasetRegistry.load_dataset("hotpotqa", "test")

    search_tool = make_search_tool()

    workflow_args = {
        "search_tool": search_tool,
        "max_rounds": 4,
        "max_searches": 5,
        "retry_limit": 2,
    }

    trainer = AgentTrainer(
        workflow_class=OrchestratorSubAgentWorkflow,
        workflow_args=workflow_args,
        config=cfg,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
