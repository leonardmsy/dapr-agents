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
"""Tests for the system prompt that agents build from their profile."""

import json
from datetime import datetime
from unittest.mock import patch

import pytest

from dapr_agents.agents.prompting import (
    PromptingAgentBase,
    PromptSpec,
    PromptTemplateFactory,
)


def _system_prompt(helper: PromptingAgentBase) -> str:
    return helper.build_initial_messages(chat_history=[])[0]["content"]


@pytest.mark.parametrize("template_format", ["jinja2", "f-string"])
def test_system_prompt_states_who_the_agent_is(template_format: str) -> None:
    helper = PromptingAgentBase(
        name="Ada",
        role="a mathematician",
        goal="to prove theorems",
        template_format=template_format,
    )

    prompt = _system_prompt(helper)

    assert "Your name is Ada." in prompt
    assert "You are a mathematician." in prompt
    assert "Your goal is to prove theorems." in prompt


@pytest.mark.parametrize("template_format", ["jinja2", "f-string"])
def test_system_prompt_states_the_date_of_the_request(template_format: str) -> None:
    helper = PromptingAgentBase(template_format=template_format)

    with patch("dapr_agents.agents.prompting.datetime") as clock:
        clock.now.return_value = datetime(2030, 1, 2)
        prompt = _system_prompt(helper)

    assert prompt.startswith("# Today's date is: January 02, 2030\n")


def test_dumped_template_has_the_date_as_text() -> None:
    template = PromptingAgentBase().prompt_template

    with patch("dapr_agents.agents.prompting.datetime") as clock:
        clock.now.return_value = datetime(2030, 1, 2)
        dump = json.loads(template.model_dump_json())

    assert dump["pre_filled_variables"]["current_date"] == "January 02, 2030"


@pytest.mark.parametrize(
    ("spec_format", "template_format"), [("f-string", "jinja2"), ("jinja2", "f-string")]
)
def test_build_can_override_the_template_format_of_the_spec(
    spec_format: str, template_format: str
) -> None:
    template = PromptTemplateFactory.build(
        PromptSpec(template_format=spec_format), template_format=template_format
    )

    system_message = template.format_prompt(name="Ada", role="a poet", goal="to rhyme")

    assert "Your name is Ada." in system_message[0]["content"]


def test_custom_system_prompt_gets_no_date_line() -> None:
    helper = PromptingAgentBase(system_prompt="Answer in French.")
    assert _system_prompt(helper) == "Answer in French."
