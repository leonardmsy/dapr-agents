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

"""With final_answer_at_max_iterations, the last iteration answers without tools."""

import pytest

from dapr_agents.agents.configs import AgentExecutionConfig
from dapr_agents.agents.constants import FINAL_ANSWER_PROMPT
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.hooks import Hooks
from dapr_agents.types import AssistantMessage, ToolChoice
from tests.agents.durableagent.test_conversation_history import (
    _agent,
    _response,
    _ScriptedLLM,
    _Sidecar,
    _tool_call_turn,
)
from tests.agents.durableagent.test_durable_executor import (  # noqa: F401
    patch_dapr_check,
    setup_env,
)

pytestmark = pytest.mark.usefixtures("history_path_only")

STEP_LIMIT_NOTICE = "I reached the maximum number of reasoning steps"


def _answering_agent(llm: _ScriptedLLM, max_iterations: int) -> DurableAgent:
    agent = _agent(llm, max_iterations=max_iterations)
    agent.execution.final_answer_at_max_iterations = True
    return agent


def _tool_choices(llm: _ScriptedLLM) -> list:
    return [
        call.kwargs.get("tool_choice")
        for call in llm.mock.generate.call_args_list
        if "response_format" not in call.kwargs
    ]


def _last_prompt_text(llm: _ScriptedLLM) -> str:
    return llm.prompts[-1][-1]["content"]


def test_last_iteration_asks_for_an_answer_instead_of_tools():
    answer = _response(AssistantMessage(content="so far: 5"))
    llm = _ScriptedLLM([_tool_call_turn("c1"), _tool_call_turn("c2"), answer])

    result = _Sidecar(_answering_agent(llm, max_iterations=3)).run("add")

    assert result["content"] == "so far: 5"
    assert _tool_choices(llm) == [ToolChoice.AUTO, ToolChoice.AUTO, ToolChoice.NONE]
    assert _last_prompt_text(llm) == FINAL_ANSWER_PROMPT
    assert FINAL_ANSWER_PROMPT not in str(llm.prompts[:-1])


def test_tools_stay_in_the_last_request():
    llm = _ScriptedLLM(
        [_tool_call_turn("c1"), _response(AssistantMessage(content="5"))]
    )

    _Sidecar(_answering_agent(llm, max_iterations=2)).run("add")

    first, last = llm.mock.generate.call_args_list[:2]
    assert last.kwargs["tools"] == first.kwargs["tools"]


def test_request_for_an_answer_is_not_saved_in_the_conversation():
    llm = _ScriptedLLM(
        [_tool_call_turn("c1"), _response(AssistantMessage(content="5"))]
    )
    sidecar = _Sidecar(_answering_agent(llm, max_iterations=2))

    sidecar.run("add")

    assert FINAL_ANSWER_PROMPT not in str(sidecar.inputs)


def test_hooks_do_not_mistake_the_request_for_the_users_words():
    llm = _ScriptedLLM(
        [_tool_call_turn("c1"), _response(AssistantMessage(content="5"))]
    )
    agent = _answering_agent(llm, max_iterations=2)
    seen_by_hook = []
    agent._hooks = Hooks(
        before_llm_call=[lambda ctx: seen_by_hook.append(list(ctx.payload["messages"]))]
    )

    _Sidecar(agent).run("add")

    assert FINAL_ANSWER_PROMPT not in str(seen_by_hook)
    assert _last_prompt_text(llm) == FINAL_ANSWER_PROMPT


def test_run_that_ends_early_never_gets_the_request():
    llm = _ScriptedLLM(
        [_tool_call_turn("c1"), _response(AssistantMessage(content="5"))]
    )

    _Sidecar(_answering_agent(llm, max_iterations=8)).run("add")

    assert ToolChoice.NONE not in _tool_choices(llm)
    assert FINAL_ANSWER_PROMPT not in str(llm.prompts)


def test_agent_without_tools_gets_no_request():
    llm = _ScriptedLLM([_response(AssistantMessage(content="hello"))])
    agent = _answering_agent(llm, max_iterations=1)
    agent.tool_executor = type(agent.tool_executor)(tools=[])

    _Sidecar(agent).run("greet")

    assert _tool_choices(llm) == [None]
    assert FINAL_ANSWER_PROMPT not in str(llm.prompts)


def test_model_that_still_asks_for_a_tool_ends_with_the_step_limit_notice():
    llm = _ScriptedLLM([_tool_call_turn("c1"), _tool_call_turn("c2")])

    result = _Sidecar(_answering_agent(llm, max_iterations=2)).run("add")

    assert STEP_LIMIT_NOTICE in result["content"]


def test_off_by_default():
    llm = _ScriptedLLM([_tool_call_turn("c1"), _tool_call_turn("c2")])

    result = _Sidecar(_agent(llm, max_iterations=2)).run("add")

    assert STEP_LIMIT_NOTICE in result["content"]
    assert ToolChoice.NONE not in _tool_choices(llm)


@pytest.mark.parametrize("value", [True, False])
def test_setting_survives_config_resolution(value):
    resolved = AgentExecutionConfig._resolve_config(
        config=AgentExecutionConfig(final_answer_at_max_iterations=value),
        runtime_config={"max_iterations": 5},
    )

    assert resolved.final_answer_at_max_iterations is value
