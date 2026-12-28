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
"""How a request's response_format combines with the parameters of a Prompty file."""

from typing import Any
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from dapr_agents.llm.huggingface import HFHubChatClient
from dapr_agents.llm.openai import OpenAIChatClient

FILE_RESPONSE_FORMATS = [
    pytest.param("temperature: 0.2", id="not-in-file"),
    pytest.param("response_format: {type: json_object}", id="in-file"),
]


class Dog(BaseModel):
    name: str


def _prompty(provider: str, parameters: str) -> str:
    return f"""---
name: Dogs
model:
  api: chat
  configuration:
    type: {provider}
    name: test-model
    api_key: test-key
  parameters:
    {parameters}
---
user:
Name a dog.
"""


def _reply(**message: Any) -> ChatCompletion:
    choice = {
        "index": 0,
        "message": {"role": "assistant", **message},
        "finish_reason": "stop",
    }
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 12345,
            "model": "test-model",
            "choices": [choice],
        }
    )


def _function_call_reply() -> ChatCompletion:
    function = {"name": "Dog", "arguments": '{"name": "Rex"}'}
    return _reply(
        tool_calls=[{"id": "call_1", "type": "function", "function": function}]
    )


@pytest.mark.parametrize("parameters", FILE_RESPONSE_FORMATS)
def test_openai_json_mode_uses_the_format_of_the_request(parameters: str) -> None:
    client = OpenAIChatClient.from_prompty(_prompty("openai", parameters))

    with patch.object(client.client.chat.completions, "create") as create:
        create.return_value = _reply(content='{"name": "Rex"}')
        dog = client.generate("Name a dog.", response_format=Dog)

    assert dog == Dog(name="Rex")
    assert create.call_args.kwargs["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("parameters", FILE_RESPONSE_FORMATS)
def test_openai_function_call_mode_sends_no_response_format(parameters: str) -> None:
    client = OpenAIChatClient.from_prompty(_prompty("openai", parameters))

    with patch.object(client.client.chat.completions, "create") as create:
        create.return_value = _function_call_reply()
        dog = client.generate(
            "Name a dog.", response_format=Dog, structured_mode="function_call"
        )

    assert dog == Dog(name="Rex")
    assert "response_format" not in create.call_args.kwargs


def test_huggingface_accepts_a_response_format() -> None:
    client = HFHubChatClient.from_prompty(_prompty("huggingface", "temperature: 0.2"))

    with patch.object(client.client, "chat_completion") as create:
        create.return_value = _function_call_reply()
        dog = client.generate(
            "Name a dog.", response_format=Dog, structured_mode="function_call"
        )

    assert dog == Dog(name="Rex")
    assert "response_format" not in create.call_args.kwargs


def test_format_in_the_file_stays_the_default() -> None:
    client = OpenAIChatClient.from_prompty(
        _prompty("openai", "response_format: {type: json_object}")
    )

    with patch.object(client.client.chat.completions, "create") as create:
        create.return_value = _reply(content="{}")
        client.generate("Name a dog.")

    assert create.call_args.kwargs["response_format"] == {"type": "json_object"}
