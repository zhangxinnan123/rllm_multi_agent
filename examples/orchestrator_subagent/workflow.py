"""Orchestrator–SubAgent Workflow using Qwen3 official tool-calling format.

Both orchestrator and sub-agents are ToolAgent instances.
Tool calls are parsed from the model response via Qwen ToolParser (hermes style).
Tool results are fed back as `role: tool` messages.

Orchestrator tools:
  - delegate_task(tasks: list[str])  → fan-out to N sub-agents
  - (no finish tool) plain-text response with \\boxed{answer} signals termination

Sub-agent tools:
  - local_search(query, top_k)       → dense retrieval (LocalRetrievalTool)
  - (no summarize tool) plain-text response signals sub-agent is done

Episode flow:
  1. Orchestrator receives question
  2. Each round: delegate → parallel sub-agents → summaries fed back as tool result
  3. Orchestrator outputs plain text (no tool call) → auto-wrapped as finish → done
  4. Repeats up to max_rounds; format errors trigger retry up to retry_limit
"""

from __future__ import annotations

import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "search"))

from typing import Any

from rllm.agents.tool_agent import ToolAgent
from rllm.tools.tool_base import Tool, ToolOutput
from rllm.types import Episode
from rllm.workflows.timing_mixin import TimingTrackingMixin
from rllm.workflows.workflow import TerminationEvent, TerminationReason, Workflow

from evaluator import hotpotqa_reward
from local_retrieval_tool import LocalRetrievalTool
from prompts import (
    DELEGATE_TASK_DESCRIPTION,
    FORMAT_CORRECTION_MSG,
    FORCE_SUMMARIZE_MSG,
    ORCHESTRATOR_SYSTEM_PROMPT,
    ORCHESTRATOR_THINK_SYSTEM_PROMPT,
    SUBAGENT_FORMAT_CORRECTION_MSG,
    SUBAGENT_SYSTEM_PROMPT,
    SUBAGENT_THINK_SYSTEM_PROMPT,
)


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

class DelegateTaskTool(Tool):
    """Orchestrator delegates subtasks to parallel sub-agents."""

    def __init__(self, name: str = "delegate_task", **kwargs):
        super().__init__(name=name, description=DELEGATE_TASK_DESCRIPTION)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of self-contained, independent sub-questions.",
                            "minItems": 1,
                            "maxItems": 5,
                        }
                    },
                    "required": ["tasks"],
                },
            },
        }

    def forward(self, tasks: list[str]) -> ToolOutput:
        return ToolOutput(name=self.name, output=json.dumps(tasks))


# ---------------------------------------------------------------------------
# Tool call helpers
# ---------------------------------------------------------------------------

def _get_tool_calls(action: Any) -> list[dict]:
    if isinstance(action, list):
        return action
    return []


def _find_call(tool_calls: list[dict], name: str) -> dict | None:
    for tc in tool_calls:
        if tc.get("function", {}).get("name") == name:
            return tc
    return None


def _parse_args(tool_call: dict) -> dict:
    args = tool_call.get("function", {}).get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return args


def _tool_result_obs(tool_call_id: str, result: str) -> dict:
    """Format a tool result as the observation ToolAgent expects."""
    return {"tool_outputs": {tool_call_id: result}}


def _is_finish(tool_calls: list[dict]) -> bool:
    """True when ToolAgent auto-wrapped a plain-text response as finish."""
    return _find_call(tool_calls, "finish") is not None


def _extract_summary(text: str) -> str:
    """Extract content inside <summary>...</summary>; fall back to stripped text with dirty blocks removed."""
    import re
    m = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # No <summary> tag found — return sentinel instead of dirty fallback text
    return ""


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

class OrchestratorSubAgentWorkflow(TimingTrackingMixin, Workflow):
    """
    Orchestrator–SubAgent multi-agent workflow (Qwen3 tool-calling format).

    Training:
      - orchestrator trajectory  → auto-collected (self.orchestrator is a BaseAgent attr)
      - sub-agent trajectories   → explicitly committed as "sub_agent_r{round}_a{idx}"
      - use grouping_level="trajectory" for per-role advantage computation
    """

    def __init__(
        self,
        max_rounds: int = 5,
        max_searches: int = 5,
        retry_limit: int = 5,
        retrieval_server_url: str | None = None,
        use_think_prompt: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_rounds = max_rounds
        self.max_searches = max_searches
        self.retry_limit = retry_limit

        self.retrieval_server_url = retrieval_server_url
        self._retrieval_tool = LocalRetrievalTool(server_url=retrieval_server_url, max_results=3)

        orchestrator_prompt = (
            ORCHESTRATOR_THINK_SYSTEM_PROMPT if use_think_prompt else ORCHESTRATOR_SYSTEM_PROMPT
        )
        self._subagent_prompt = (
            SUBAGENT_THINK_SYSTEM_PROMPT if use_think_prompt else SUBAGENT_SYSTEM_PROMPT
        )
        # auto-discovered by Workflow.collect_trajectories() and reset()
        self.orchestrator = ToolAgent(
            system_prompt=orchestrator_prompt,
            tool_map={"delegate_task": DelegateTaskTool},
            parser_name="qwen",
        )
        self.orchestrator.trajectory.name = "orchestrator"

    def _make_subagent(self) -> ToolAgent:
        from functools import partial
        tool_cls = partial(LocalRetrievalTool, server_url=self.retrieval_server_url, max_results=3)
        return ToolAgent(
            system_prompt=self._subagent_prompt,
            tool_map={"local_search": tool_cls},
            parser_name="qwen",
        )

    async def run(self, task: dict, uid: str, **kwargs) -> Episode | None:
        try:
            return await self._run(task, uid, **kwargs)
        except TerminationEvent:
            raise
        except Exception:
            import traceback
            traceback.print_exc()
            raise

    async def _run(self, task: dict, uid: str, **kwargs) -> Episode | None:
        _, info = await self.timed_env_call(self.reset, task=task, uid=uid)

        question = task.get("question", "")
        self.orchestrator.update_from_env({"question": question}, 0.0, False, info)

        for round_idx in range(self.max_rounds):
            tool_calls, _ = await self._orchestrator_turn(uid, **kwargs)

            # plain-text response → auto-wrapped as finish → episode done
            if _is_finish(tool_calls):
                raise TerminationEvent(TerminationReason.ENV_DONE)

            # delegate_task → fan-out sub-agents
            delegate_call = _find_call(tool_calls, "delegate_task")
            if delegate_call:
                tasks = _parse_args(delegate_call).get("tasks", [])
                summaries = await self._run_subagents_parallel(tasks, round_idx, uid, **kwargs)
                combined = "\n\n".join(
                    f"[Sub-agent {i + 1}] Query: {t}\nSummary: {s}"
                    for i, (t, s) in enumerate(zip(tasks, summaries))
                )
                self.orchestrator.update_from_env(
                    _tool_result_obs(delegate_call["id"], combined), 0.0, False, {}
                )
                continue

            raise TerminationEvent(TerminationReason.MAX_TURNS_EXCEEDED)

        raise TerminationEvent(TerminationReason.MAX_TURNS_EXCEEDED)

    # ------------------------------------------------------------------
    # Orchestrator turn
    # ------------------------------------------------------------------

    async def _orchestrator_turn(self, uid: str, **kwargs) -> tuple[list[dict], Any]:
        for attempt in range(self.retry_limit + 1):
            output = await self.timed_llm_call(
                self.orchestrator.chat_completions,
                application_id=uid,
                **kwargs,
            )
            action = self.orchestrator.update_from_model(output.text)
            tool_calls = _get_tool_calls(action.action)

            if _find_call(tool_calls, "delegate_task") or _is_finish(tool_calls):
                return tool_calls, action

            if attempt < self.retry_limit:
                self.orchestrator.update_from_env(FORMAT_CORRECTION_MSG, 0.0, False, {})

        return [], action

    # ------------------------------------------------------------------
    # Sub-agent fan-out
    # ------------------------------------------------------------------

    async def _run_subagents_parallel(
        self, tasks: list[str], round_idx: int, uid: str, **kwargs
    ) -> list[str]:
        coros = [
            self._run_one_subagent(task=t, round_idx=round_idx, agent_idx=i, uid=uid, **kwargs)
            for i, t in enumerate(tasks)
        ]
        return await asyncio.gather(*coros)

    async def _run_one_subagent(
        self, task: str, round_idx: int, agent_idx: int, uid: str, **kwargs
    ) -> str:
        agent = self._make_subagent()
        agent.update_from_env({"question": task}, 0.0, False, {})
        summary = ""
        searches_used = 0
        corrections = 0
        max_corrections = self.retry_limit + 1

        # Phase 1: search loop — nudge on bad format (up to max_corrections), stop when search budget exhausted
        while searches_used < self.max_searches:
            tool_calls, _ = await self._subagent_turn(agent, uid, **kwargs)

            if _is_finish(tool_calls):
                raw = _parse_args(_find_call(tool_calls, "finish")).get("response", "")
                extracted = _extract_summary(raw)
                if extracted:
                    summary = extracted
                    break
                # finish with no <summary> — parser auto-wrapped a malformed tool call; treat as bad format
                corrections += 1
                if corrections >= max_corrections:
                    break
                agent.update_from_env(SUBAGENT_FORMAT_CORRECTION_MSG, 0.0, False, {})
                continue

            if search_call := _find_call(tool_calls, "local_search"):
                args = _parse_args(search_call)
                result = await self.run_in_executor(
                    self._retrieval_tool.forward,
                    args.get("query", ""),
                    args.get("top_k", 3),
                )
                agent.update_from_env(
                    _tool_result_obs(search_call["id"], result.to_string()),
                    0.0, False, {}
                )
                searches_used += 1
                corrections = 0  # reset correction counter after a valid action
            else:
                # neither finish nor search — nudge without consuming a search slot
                corrections += 1
                if corrections >= max_corrections:
                    break  # too many bad formats; move to Phase 2
                agent.update_from_env(SUBAGENT_FORMAT_CORRECTION_MSG, 0.0, False, {})

        # Phase 2: search budget exhausted but no summary yet — force conclude
        for _ in range(self.retry_limit + 1):
            if summary:
                break
            agent.update_from_env(FORCE_SUMMARIZE_MSG, 0.0, False, {})
            tool_calls, _ = await self._subagent_turn(agent, uid, **kwargs)
            if _is_finish(tool_calls):
                raw = _parse_args(_find_call(tool_calls, "finish")).get("response", "")
                summary = _extract_summary(raw)

        # Final fallback: model never produced a valid summary
        if not summary:
            summary = "INSUFFICIENT INFORMATION: sub-agent failed to produce a summary after exhausting all retries."

        self.commit(name=f"sub_agent_r{round_idx}_a{agent_idx}", agent=agent)
        return summary

    async def _subagent_turn(self, agent: ToolAgent, uid: str, **kwargs) -> tuple[list[dict], Any]:
        output = await self.timed_llm_call(
            agent.chat_completions,
            application_id=uid,
            **kwargs,
        )
        action = agent.update_from_model(output.text)
        tool_calls = _get_tool_calls(action.action)
        return tool_calls, action

    def postprocess_episode(self, episode, termination_reason=None, error=None):
        episode = super().postprocess_episode(episode, termination_reason, error)
        if error is None:
            hotpotqa_reward(episode, self.task or {})
        return episode

    def reset(self, task: dict | None = None, uid: str | None = None):
        super().reset(task, uid)
        self.orchestrator.trajectory.name = "orchestrator"
        return {}, {}
