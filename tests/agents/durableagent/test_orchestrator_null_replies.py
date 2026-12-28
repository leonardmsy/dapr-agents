#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""An orchestration completes when a worker or the summary gives no text."""

import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from dapr_agents.agents.configs import AgentExecutionConfig, OrchestrationMode
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.types import AgentError

PLAN = [{"step": 1, "description": "d", "status": "not_started", "substeps": None}]
MODEL_REPLIES = {
    "IterablePlanStep": json.dumps({"objects": PLAN}),
    "NextStep": json.dumps(
        {"next_agent": "worker", "instruction": "go", "step": 1, "substep": None}
    ),
    "ProgressCheckOutput": "{}",
    None: "the summary",
}


def _orchestrator(mode: OrchestrationMode) -> DurableAgent:
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        return DurableAgent(
            name="Boss",
            llm=OpenAIChatClient(),
            execution=AgentExecutionConfig(max_iterations=1, orchestration_mode=mode),
        )


def _run_with_worker_reply(
    agent: DurableAgent, reply: Dict[str, Any], *, current_body: bool = True
) -> Dict[str, Any]:
    """Run the orchestration to its end and return its final message."""
    team = {"worker": {"agent": {"appid": "app", "name": "worker"}}}

    def call_activity(activity: Any, *, input: Any = None, retry_policy: Any = None):
        name = str(activity).rsplit(".", 1)[-1]
        if name == "get_team_members":
            return {"formatted": "- worker", "metadata": team}
        if name == "call_llm":
            content = MODEL_REPLIES[input.get("response_format")]
            return {"role": "assistant", "content": content, "id": "m"}
        if name == "validate_step":
            return True
        if name == "evaluate_progress":
            return {"plan": PLAN, "verdict": "completed"}
        activities_run_for_real = {
            "initialize_orchestration": agent.initialize_orchestration,
            "select_next_task": agent.select_next_task,
            "handle_response": agent.handle_response,
            "check_completion": agent.check_completion,
            "finalize_orchestration": agent.finalize_orchestration,
        }
        if name in activities_run_for_real:
            return activities_run_for_real[name](MagicMock(), input)
        return None

    ctx = MagicMock()
    ctx.instance_id = "run-1"
    ctx.is_replaying = False
    ctx.is_patched.return_value = current_body
    ctx.current_utc_datetime.isoformat.return_value = "2026-12-28T00:00:00"
    ctx.call_activity.side_effect = call_activity
    ctx.call_child_workflow.return_value = reply

    workflow = agent.orchestration_workflow(ctx, {"task": "t", "instance_id": "run-1"})
    value = None
    while True:
        try:
            value = workflow.send(value)
        except StopIteration as stop:
            return stop.value


@pytest.mark.parametrize("current_body", [True, False])
def test_agent_mode_completes_after_a_reply_without_text(current_body):
    result = _run_with_worker_reply(
        _orchestrator(OrchestrationMode.AGENT),
        {"role": "assistant", "content": None},
        current_body=current_body,
    )

    assert result["content"] == "the summary"


@pytest.mark.parametrize(
    "mode", [OrchestrationMode.ROUNDROBIN, OrchestrationMode.RANDOM]
)
def test_missing_text_is_not_reported_as_the_word_none(mode):
    result = _run_with_worker_reply(
        _orchestrator(mode), {"role": "assistant", "name": "worker", "content": None}
    )

    assert "None" not in result["content"]


@pytest.mark.parametrize("current_body", [True, False])
def test_missing_summary_falls_back_to_a_default_answer(current_body, monkeypatch):
    monkeypatch.setitem(MODEL_REPLIES, None, None)

    result = _run_with_worker_reply(
        _orchestrator(OrchestrationMode.AGENT),
        {"content": "done"},
        current_body=current_body,
    )

    assert result["content"] == "Orchestration completed."


def test_worker_error_still_stops_the_orchestration():
    with pytest.raises(AgentError, match="Error: no quota"):
        _run_with_worker_reply(
            _orchestrator(OrchestrationMode.AGENT), {"content": "Error: no quota"}
        )
