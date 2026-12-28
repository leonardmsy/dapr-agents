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

import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock

import pytest

from dapr_agents.document.embedder.base import EmbedderBase
from dapr_agents.storage.vectorstores.chroma import ChromaVectorStore


class PlainEmbedder(EmbedderBase):
    """Embedder with nothing written for Chroma, like OpenAIEmbedder."""

    def embed(self, input: List[str]) -> List[Any]:
        return [["document", text] for text in input]

    def __call__(self, input: List[str]) -> List[Any]:
        return self.embed(input)


class QueryEmbedder(PlainEmbedder):
    """Embedder that treats queries and documents differently, like NVIDIAEmbedder."""

    def embed_query(self, input: List[str]) -> List[Any]:
        return [["query", text] for text in input]

    def __call__(self, input: List[str], query: bool = False) -> List[Any]:
        return self.embed_query(input) if query else self.embed(input)


class NamedEmbedder(PlainEmbedder):
    """Embedder that chooses its Chroma name, like SentenceTransformerEmbedder."""

    def name(self) -> str:
        return "my-embedder"


@pytest.fixture
def chroma_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the optional `chromadb` package and return the client it creates."""
    client = MagicMock()
    chromadb_module = ModuleType("chromadb")
    chromadb_module.Client = lambda settings: client
    config_module = ModuleType("chromadb.config")
    config_module.Settings = SimpleNamespace
    monkeypatch.setitem(sys.modules, "chromadb", chromadb_module)
    monkeypatch.setitem(sys.modules, "chromadb.config", config_module)
    return client


def _embedding_function_for(embedder: EmbedderBase, chroma_client: MagicMock) -> Any:
    """Return the embedding function that the store hands to Chroma."""
    ChromaVectorStore(embedding_function=embedder)
    return chroma_client.get_or_create_collection.call_args.kwargs["embedding_function"]


@pytest.mark.parametrize("embedder_class", [PlainEmbedder, QueryEmbedder])
def test_call_signature_is_the_one_chroma_requires(
    embedder_class: type, chroma_client: MagicMock
) -> None:
    embedding_function = _embedding_function_for(embedder_class(), chroma_client)

    signature = inspect.signature(type(embedding_function).__call__)

    assert list(signature.parameters) == ["self", "input"]


def test_documents_use_the_embedder(chroma_client: MagicMock) -> None:
    embedding_function = _embedding_function_for(QueryEmbedder(), chroma_client)

    assert embedding_function(input=["cats"]) == [["document", "cats"]]


def test_queries_use_the_embedders_query_embedding(chroma_client: MagicMock) -> None:
    embedding_function = _embedding_function_for(QueryEmbedder(), chroma_client)

    assert embedding_function.embed_query(input=["cats"]) == [["query", "cats"]]


def test_queries_fall_back_to_the_document_embedding(chroma_client: MagicMock) -> None:
    embedding_function = _embedding_function_for(PlainEmbedder(), chroma_client)

    assert embedding_function.embed_query(input=["cats"]) == [["document", "cats"]]


def test_name_defaults_to_the_embedder_class(chroma_client: MagicMock) -> None:
    embedding_function = _embedding_function_for(PlainEmbedder(), chroma_client)

    assert embedding_function.name() == "PlainEmbedder"


def test_name_keeps_the_one_the_embedder_chose(chroma_client: MagicMock) -> None:
    embedding_function = _embedding_function_for(NamedEmbedder(), chroma_client)

    assert embedding_function.name() == "my-embedder"
