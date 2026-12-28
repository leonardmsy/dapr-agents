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

"""Tool calls are recorded under the registered tool name, in the declared shape.

Tool lookup ignores case, spaces and underscores, so the model can reach a tool
under another spelling. Running a tool also accepts arguments that are wrapped in
``kwargs``. A ``before_tool_call`` gate on ``step_name`` or ``payload`` must still
catch such a call, in both workflow bodies.
"""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch

import pytest

from dapr_agents import tool
from dapr_agents.agents.configs import AgentStateConfig
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.hooks import (
    Deny,
    HookDecision,
    Hooks,
    Mutate,
    Proceed,
    RequireApproval,
    ToolHookContext,
)
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.workflow.tool_context import WorkflowContextInjectedTool
from dapr_agents.types import AssistantMessage, LLMChatCandidate, LLMChatResponse

RESPELLED_NAMES = ["DeleteOldData", "deleteOldData", "Delete Old Data"]

SALES = '{"dataset": "sales-2023"}'
WRAPPED_SALES = '{"kwargs": {"dataset": "sales-2023"}}'
TWICE_WRAPPED_SALES = '{"kwargs": {"kwargs": {"dataset": "sales-2023"}}}'

both_workflow_bodies = pytest.mark.parametrize(
    "history_path", [True, False], ids=["history", "legacy"]
)


@tool
def delete_old_data(dataset: str) -> str:
    """Permanently delete a dataset by name."""
    return f"deleted {dataset}"


@tool
def purge(**kwargs: Any) -> str:
    """Purge what the arguments name."""
    return f"purged {kwargs}"


def _assistant_message(tool_name: str, arguments: str = SALES) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": tool_name, "arguments": arguments},
            }
        ],
    }


def _model_calling(tool_name: str, arguments: str) -> Mock:
    message = AssistantMessage(**_assistant_message(tool_name, arguments))
    llm = Mock(
        spec=OpenAIChatClient, prompt_template=None, provider="p", api="a", model="m"
    )
    llm.generate.return_value = LLMChatResponse(
        results=[LLMChatCandidate(message=message, finish_reason="tool_calls")]
    )
    return llm


def _agent(
    tool_name: str, hooks: Optional[Hooks] = None, arguments: str = SALES
) -> DurableAgent:
    """An agent with both tools whose model calls ``tool_name``."""
    return DurableAgent(
        name="Gated",
        role="Tester",
        goal="Test",
        instructions=["Be brief"],
        llm=_model_calling(tool_name, arguments),
        state=AgentStateConfig(store=StateStoreService(store_name="s")),
        tools=[delete_old_data, purge],
        hooks=hooks,
    )


def _gate(decision: HookDecision) -> Hooks:
    def gate(ctx: ToolHookContext) -> HookDecision:
        return decision if ctx.step_name == "delete_old_data" else Proceed()

    return Hooks(before_tool_call=[gate])


def _workflow_ctx(history_path: bool) -> MagicMock:
    ctx = MagicMock(instance_id="wf-1", is_replaying=False)
    ctx.is_patched.return_value = history_path
    ctx.current_utc_datetime.isoformat.return_value = "2026-10-27T00:00:00"
    ctx.call_activity.side_effect = lambda name, **kwargs: (name, kwargs["input"])
    return ctx


def _run_first_turn(
    agent: DurableAgent,
    history_path: bool = True,
    recorded_reply: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run the workflow through its first tool call, calling the model for real.

    ``recorded_reply`` replays a model reply from the workflow history instead.
    Returns the input of each step reached, by activity name.
    """
    steps: Dict[str, Any] = {}
    workflow = agent.agent_workflow(_workflow_ctx(history_path), {"task": "clean up"})
    with (
        patch.object(agent._infra, "get_state", return_value=MagicMock(messages=[])),
        patch.object(agent, "save_state"),
        patch("dapr.ext.workflow.when_any", return_value=("wait_for_approval", None)),
        patch("dapr.ext.workflow.when_all", side_effect=lambda tasks: tasks[0]),
    ):
        name, step_input = next(workflow)
        while True:
            step = name.rsplit(".", 1)[-1]
            turn_is_over = step in steps and step == "call_llm"
            steps[step] = step_input
            if turn_is_over or step in (
                "run_tool",
                "save_tool_results",
                "wait_for_approval",
            ):
                return steps
            result = None
            if step == "call_llm":
                result = recorded_reply or agent.call_llm(MagicMock(), step_input)
            name, step_input = workflow.send(result)


@both_workflow_bodies
@pytest.mark.parametrize("tool_name", RESPELLED_NAMES)
def test_deny_gate_blocks_a_respelled_tool_call(tool_name, history_path):
    agent = _agent(tool_name, _gate(Deny(reason="policy")))

    assert "run_tool" not in _run_first_turn(agent, history_path)


@both_workflow_bodies
def test_approval_gate_pauses_a_respelled_tool_call(history_path):
    agent = _agent("DeleteOldData", _gate(RequireApproval(timeout_seconds=5)))

    steps = _run_first_turn(agent, history_path)

    assert "wait_for_approval" in steps
    event = steps["publish_approval_request"]["event"]
    assert event["step_name"] == "delete_old_data"


@both_workflow_bodies
def test_name_set_by_an_after_llm_hook_is_registered_too(history_path):
    def respell(_ctx: Any, _message: Dict[str, Any]) -> Mutate:
        return Mutate(payload=_assistant_message("DeleteOldData"))

    agent = _agent("delete_old_data", Hooks(after_llm_call=[respell]))

    steps = _run_first_turn(agent, history_path)

    assert steps["run_tool"]["tool_call"]["function"]["name"] == "delete_old_data"


def test_name_that_matches_no_tool_is_kept():
    seen: List[str] = []

    def record(ctx: ToolHookContext) -> HookDecision:
        seen.append(ctx.step_name)
        return Deny()

    _run_first_turn(_agent("drop_table", Hooks(before_tool_call=[record])))

    assert seen == ["drop_table"]


def test_reply_recorded_before_the_rename_replays_the_same_decision():
    """A run in flight across the upgrade must schedule the activities it did before."""
    agent = _agent("DeleteOldData", _gate(Deny()))

    steps = _run_first_turn(agent, recorded_reply=_assistant_message("DeleteOldData"))

    assert "run_tool" in steps


def _gate_on_sales(decision: HookDecision) -> Hooks:
    """Gate one dataset, reading the arguments where the tool's schema puts them."""

    def gate(ctx: ToolHookContext) -> HookDecision:
        takes_kwargs = ctx.step_name == "purge"
        arguments = ctx.payload.get("kwargs", {}) if takes_kwargs else ctx.payload
        return decision if arguments.get("dataset") == "sales-2023" else Proceed()

    return Hooks(before_tool_call=[gate])


@both_workflow_bodies
@pytest.mark.parametrize(
    "tool_name, arguments",
    [
        ("delete_old_data", WRAPPED_SALES),
        ("delete_old_data", TWICE_WRAPPED_SALES),
        ("purge", SALES),
        ("purge", TWICE_WRAPPED_SALES),
        ("purge", '{"kwargs": {"kwargs": {"dataset": "sales-2023"}, "x": 1}}'),
    ],
)
def test_gate_on_an_argument_catches_every_shape(tool_name, arguments, history_path):
    agent = _agent(tool_name, _gate_on_sales(Deny()), arguments)

    assert "run_tool" not in _run_first_turn(agent, history_path)


def test_approver_sees_the_declared_arguments():
    gate = _gate_on_sales(RequireApproval(timeout_seconds=5))

    steps = _run_first_turn(_agent("delete_old_data", gate, WRAPPED_SALES))

    event = steps["publish_approval_request"]["event"]
    assert event["tool_arguments"] == {"dataset": "sales-2023"}


@pytest.mark.parametrize(
    "tool_name, arguments",
    [
        ("delete_old_data", '{ "dataset":"sales-2023" }'),
        ("purge", '{ "kwargs":{"dataset":"sales-2023"} }'),
        ("delete_old_data", '["sales-2023"]'),
    ],
    ids=["flat", "kwargs schema", "not an object"],
)
def test_arguments_with_nothing_to_unwrap_are_recorded_as_written(tool_name, arguments):
    steps = _run_first_turn(_agent(tool_name, arguments=arguments))

    tool_call = steps["run_tool"]["tool_call"]
    assert tool_call["function"]["arguments"] == arguments


def test_workflow_tool_arguments_are_recorded_as_written():
    helper = WorkflowContextInjectedTool(
        name="helper", description="Ask a helper.", func=lambda ctx, **kwargs: None
    )
    agent = _agent("helper")
    agent.tool_executor.register_tool(helper)
    message = _assistant_message("helper", WRAPPED_SALES)

    agent._normalize_tool_calls(message)

    assert message == _assistant_message("helper", WRAPPED_SALES)


def test_invalid_json_from_an_after_llm_hook_is_kept():
    def cut_off(_ctx: Any, _message: Dict[str, Any]) -> Mutate:
        return Mutate(payload=_assistant_message("delete_old_data", '{"dataset": '))

    steps = _run_first_turn(_agent("delete_old_data", Hooks(after_llm_call=[cut_off])))

    tool_call = steps["run_tool"]["tool_call"]
    assert tool_call["function"]["arguments"] == '{"dataset": '


def test_wrapped_arguments_recorded_before_the_change_replay_the_same_decision():
    agent = _agent("delete_old_data", _gate_on_sales(Deny()))
    recorded = _assistant_message("delete_old_data", WRAPPED_SALES)

    assert "run_tool" in _run_first_turn(agent, recorded_reply=recorded)
