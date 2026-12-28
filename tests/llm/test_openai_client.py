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

"""The OpenAI clients build their SDK client with the timeout type the installed SDK accepts.

From openai 3 on, the SDK's HTTP client is HTTPX2, and it rejects an ``httpx.Timeout`` with a
``TypeError``. ``openai.Timeout`` is the timeout type of whichever SDK version is installed.
"""

from typing import Any, Optional, Union
from unittest.mock import patch

import openai
import pytest
from openai.types.chat import ChatCompletion

from dapr_agents.llm.openai.chat import OpenAIChatClient
from dapr_agents.llm.openai.client.azure import AzureOpenAIClient
from dapr_agents.llm.openai.client.openai import OpenAIClient
from dapr_agents.llm.utils import HTTPHelper

TIMEOUTS = [
    (30, openai.Timeout(30)),
    (12.5, openai.Timeout(12.5)),
    ({"timeout": 60, "connect": 5}, openai.Timeout(60, connect=5)),
]


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_configure_timeout_builds_the_sdk_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    configured = HTTPHelper.configure_timeout(timeout)
    assert isinstance(configured, openai.Timeout)
    assert configured == expected


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_openai_client_builds_with_the_configured_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    client = OpenAIClient(api_key="test-key", timeout=timeout).get_client()
    assert client.timeout == expected


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_azure_openai_client_builds_with_the_configured_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    client = AzureOpenAIClient(
        api_key="test-key",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="gpt-deployment",
        api_version="2024-10-21",
        timeout=timeout,
    ).get_client()
    assert client.timeout == expected


def _timeout_sent_with_request(client: OpenAIChatClient, **request_options: Any) -> Any:
    reply = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 12345,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    with patch.object(
        client.client.chat.completions, "create", return_value=reply
    ) as create:
        client.generate("Hi", **request_options)
    return create.call_args.kwargs["timeout"]


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_chat_request_uses_the_client_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    client = OpenAIChatClient(api_key="test-key", timeout=timeout)
    assert openai.Timeout(_timeout_sent_with_request(client)) == expected


@pytest.mark.parametrize(
    ("timeout", "expected"), [*TIMEOUTS, (None, openai.Timeout(None))]
)
def test_chat_request_timeout_overrides_the_client_timeout(
    timeout: Optional[Union[int, float, dict[str, Any]]], expected: openai.Timeout
) -> None:
    client = OpenAIChatClient(api_key="test-key", timeout=99)
    sent_timeout = _timeout_sent_with_request(client, timeout=timeout)
    assert openai.Timeout(sent_timeout) == expected
