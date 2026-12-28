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
"""A key read from a file or a secret often ends in a newline, which HTTP headers reject."""

from typing import Any, Type

import pytest

from dapr_agents.llm.anthropic import AnthropicChatClient
from dapr_agents.llm.atlara import AtlaraChatClient
from dapr_agents.llm.atlascloud import AtlasCloudChatClient
from dapr_agents.llm.base import LLMClientBase
from dapr_agents.llm.huggingface import HFHubChatClient
from dapr_agents.llm.iflytek import IFlytekChatClient
from dapr_agents.llm.litellm import LiteLLMChatClient
from dapr_agents.llm.mistral import MistralChatClient
from dapr_agents.llm.nvidia import NVIDIAChatClient
from dapr_agents.llm.openai import OpenAIChatClient

AZURE_OPTIONS = {
    "azure_endpoint": "https://example.openai.azure.com",
    "azure_deployment": "gpt-deployment",
    "api_version": "2024-10-21",
}

CLIENTS = [
    pytest.param(OpenAIChatClient, "OPENAI_API_KEY", {}, id="openai"),
    pytest.param(OpenAIChatClient, "AZURE_OPENAI_API_KEY", AZURE_OPTIONS, id="azure"),
    pytest.param(AnthropicChatClient, "ANTHROPIC_API_KEY", {}, id="anthropic"),
    pytest.param(MistralChatClient, "MISTRAL_API_KEY", {}, id="mistral"),
    pytest.param(HFHubChatClient, "HUGGINGFACE_API_KEY", {"model": "m"}, id="hf"),
    pytest.param(LiteLLMChatClient, "LITELLM_API_KEY", {}, id="litellm"),
    pytest.param(NVIDIAChatClient, "NVIDIA_API_KEY", {}, id="nvidia"),
    pytest.param(IFlytekChatClient, "IFLYTEK_API_KEY", {}, id="iflytek"),
    pytest.param(AtlasCloudChatClient, "ATLASCLOUD_API_KEY", {}, id="atlascloud"),
    pytest.param(AtlaraChatClient, "ATLARA_API_KEY", {}, id="atlara"),
]


def _key_used_for_requests(client: LLMClientBase) -> str:
    if isinstance(client, HFHubChatClient):
        return client.client.token
    if isinstance(client, MistralChatClient):
        return client.client.sdk_configuration.security.api_key
    if isinstance(client, LiteLLMChatClient):
        return client.config.api_key
    return client.client.api_key


@pytest.mark.parametrize(("client_class", "variable", "options"), CLIENTS)
def test_whitespace_around_an_explicit_key_is_ignored(
    client_class: Type[LLMClientBase], variable: str, options: dict[str, Any]
) -> None:
    client = client_class(api_key=" test-key\n", **options)
    assert _key_used_for_requests(client) == "test-key"


@pytest.mark.parametrize(("client_class", "variable", "options"), CLIENTS)
def test_whitespace_around_a_key_from_the_environment_is_ignored(
    client_class: Type[LLMClientBase],
    variable: str,
    options: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(variable, "test-key\n")
    client = client_class(**options)
    assert _key_used_for_requests(client) == "test-key"


def test_whitespace_around_an_azure_ad_token_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "test-token\n")
    client = OpenAIChatClient(**AZURE_OPTIONS)
    assert client.client._azure_ad_token == "test-token"


def test_a_blank_azure_key_does_not_hide_the_ad_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "\n")
    client = OpenAIChatClient(azure_ad_token="test-token", **AZURE_OPTIONS)
    assert client.client._azure_ad_token == "test-token"


def test_whitespace_around_a_replaced_key_is_ignored() -> None:
    client = OpenAIChatClient(api_key="old-key")
    client.api_key = "new-key\n"
    client.refresh_client()
    assert client.client.api_key == "new-key"
