"""Reward functions for the orchestrator–subagent workflow."""

from __future__ import annotations

import re

from rllm.agents.agent import Episode, Trajectory
from rllm.rewards.reward_fn import search_reward_fn


def extract_answer(trajectory: Trajectory) -> str:
    """Extract <answer>...</answer> from the last orchestrator step."""
    for step in reversed(trajectory.steps):
        match = re.search(r"<answer>(.*?)</answer>", step.model_response, re.DOTALL)
        if match:
            return match.group(1).strip()
    return ""


def hotpotqa_reward(episode: Episode, task: dict) -> None:
    """
    Assign rewards to orchestrator and sub-agent trajectories using search_reward_fn.

    Orchestrator: F1/EM score against gold answer via search_reward_fn
    Sub-agents:   0.1 participation reward if their summary is non-empty
    """
    for traj in episode.trajectories:
        if traj.name == "orchestrator":
            answer = extract_answer(traj)
            reward_output = search_reward_fn(task_info=task, action=answer)
            traj.reward = reward_output.reward
            if traj.steps:
                traj.steps[-1].reward = reward_output.reward
            episode.is_correct = reward_output.is_correct
            # store metrics for reporting
            meta = reward_output.metadata or {}
            episode.metrics.update({
                "reward": reward_output.reward,
                "f1": meta.get("f1_score", 0.0),
                "exact_match": float(meta.get("exact_match", False)),
                "predicted_answer": answer,
                "gold_answer": task.get("answer", ""),
            })

        elif traj.name.startswith("sub_agent"):
            last_response = traj.steps[-1].model_response if traj.steps else ""
            has_summary = bool(re.search(r"<summary>.+</summary>", last_response, re.DOTALL))
            traj.reward = 0.1 if has_summary else 0.0
