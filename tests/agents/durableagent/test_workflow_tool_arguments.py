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


"""What an LLM may send to a tool that runs in the workflow body.

An agent tool's target is fixed by the developer, so the LLM must not change
it. Arguments the tool can't accept go back to the LLM as a tool message, in
both workflow bodies and both dispatch modes.
"""

import json
from typing import Any, Dict, Generator, List, Tuple
from unittest.mock import MagicMock, Mock, patch

import pytest

from dapr_agents.agents.configs import AgentExecutionConfig, AgentStateConfig
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.hooks import Hooks, RequireApproval, ToolHookContext
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.workflow import agent_to_tool
from dapr_agents.types.agent import ToolExecutionMode

CHILD_RESULT = "helper answered"

pytestmark = [
    pytest.mark.parametrize(
        "mode", [ToolExecutionMode.PARALLEL, ToolExecutionMode.SEQUENTIAL]
    ),
    pytest.mark.parametrize("history_path", [True, False], ids=["history", "legacy"]),
]


@pytest.fixture(autouse=True)
def _when_all_returns_its_tasks():
    with patch("dapr_agents.agents.durable.wf.when_all", side_effect=list):
        yield


@pytest.fixture
def agent(mode: ToolExecutionMode) -> DurableAgent:
    llm = Mock(
        spec=OpenAIChatClient, prompt_template=None, provider="p", api="a", model="m"
    )
    return DurableAgent(
        name="Planner",
        role="Tester",
        goal="Test",
        instructions=["Be brief"],
        llm=llm,
        state=AgentStateConfig(store=StateStoreService(store_name="s")),
        tools=[agent_to_tool("Helper", "Helps.")],
        execution=AgentExecutionConfig(tool_execution_mode=mode),
    )


@pytest.fixture
def ctx(history_path: bool) -> MagicMock:
    ctx = MagicMock(instance_id="wf-1", is_replaying=False)
    ctx.is_patched.return_value = history_path
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00"
    ctx.call_activity.side_effect = lambda name, **kwargs: (name, kwargs["input"])
    ctx.call_child_workflow.return_value = "child task"
    return ctx


def _helper_calls(*arguments: str) -> Dict[str, Any]:
    """An assistant message that calls ``Helper`` once per arguments string."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": "Helper", "arguments": raw},
            }
            for i, raw in enumerate(arguments)
        ],
    }


def _start_tool_calls(
    agent: DurableAgent, ctx: MagicMock, *arguments: str
) -> Tuple[Generator, Any]:
    """Run until the LLM has called ``Helper``; return the workflow and its next step."""
    workflow = agent.agent_workflow(ctx, {"task": "go"})
    step = next(workflow)
    while not (isinstance(step, tuple) and step[0].endswith("call_llm")):
        step = workflow.send(None)
    return workflow, workflow.send(_helper_calls(*arguments))


def _tool_replies(
    agent: DurableAgent, ctx: MagicMock, *arguments: str
) -> List[Dict[str, Any]]:
    """Run one turn that calls ``Helper`` and return what the LLM gets back."""
    workflow, step = _start_tool_calls(agent, ctx, *arguments)
    while not isinstance(step, tuple):
        step = workflow.send(
            [CHILD_RESULT] * len(step) if isinstance(step, list) else CHILD_RESULT
        )
    workflow.close()
    _, payload = step
    replies = payload.get("tool_results") or payload.get("new_messages")
    return [reply for reply in replies if reply["role"] == "tool"]


@pytest.mark.parametrize(
    "extra",
    [{"priority": "high"}, {"agent_name": "Payroll"}, {"_source_agent": "Boss"}],
    ids=lambda extra: next(iter(extra)),
)
def test_undeclared_argument_does_not_change_the_call(agent, ctx, extra):
    replies = _tool_replies(agent, ctx, json.dumps({"task": "t", **extra}))

    assert [reply["content"] for reply in replies] == [CHILD_RESULT]
    call = ctx.call_child_workflow.call_args.kwargs
    del call["instance_id"]
    assert call == {
        "workflow": "dapr.agents.Helper.workflow",
        "input": {"task": "t", "_message_metadata": {"source": "Planner"}},
    }


@pytest.mark.parametrize(
    "arguments, reason",
    [
        ('{"query": "t"}', "Field required"),
        ('{"task": 5}', "valid string"),
        ('["t"]', "must be a JSON object, not list"),
        ("null", "must be a JSON object, not NoneType"),
        ('{"task": ', "Invalid JSON"),
    ],
    ids=["missing", "wrong type", "list", "null", "invalid JSON"],
)
def test_bad_arguments_go_back_to_the_llm(agent, ctx, arguments, reason):
    replies = _tool_replies(agent, ctx, arguments, '{"task": "t"}')

    assert [reply["tool_call_id"] for reply in replies] == ["call-0", "call-1"]
    assert replies[0]["content"].startswith("Tool 'Helper' was not executed: ")
    assert reason in replies[0]["content"]
    assert replies[1]["content"] == CHILD_RESULT
    ctx.call_child_workflow.assert_called_once()


@pytest.mark.parametrize("arguments", ['["t"]', "null"], ids=["list", "null"])
def test_hooks_and_approvers_see_other_json_as_no_arguments(agent, ctx, arguments):
    def ask_a_person(call: ToolHookContext) -> RequireApproval:
        return RequireApproval(instructions=f"task: {call.payload.get('task')}")

    agent._hooks = Hooks(before_tool_call=[ask_a_person])

    workflow, (activity, request) = _start_tool_calls(agent, ctx, arguments)
    workflow.close()

    assert activity.endswith("publish_approval_request")
    assert request["event"]["tool_arguments"] == {}
    assert request["event"]["instructions"] == "task: None"
