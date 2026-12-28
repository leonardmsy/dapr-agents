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

import sys
from pathlib import Path
from types import ModuleType
from typing import Iterator, List

import pytest

from dapr_agents.document.reader.pdf.pymupdf import PyMuPDFReader


class FakePage:
    def __init__(self, text: str) -> None:
        self._text = text

    def get_text(self) -> str:
        return self._text


class FakePdf:
    """Behaves like `pymupdf.Document`, where `pages` is a method."""

    def __init__(self, texts: List[str]) -> None:
        self._pages = [FakePage(text) for text in texts]
        self.closed = False

    def __len__(self) -> int:
        return len(self._pages)

    def __iter__(self) -> Iterator[FakePage]:
        return self.pages()

    def pages(self) -> Iterator[FakePage]:
        return iter(self._pages)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def two_page_pdf(monkeypatch: pytest.MonkeyPatch) -> FakePdf:
    """Replace the optional `pymupdf` package with one that opens a fake PDF."""
    pdf = FakePdf(["  page one\n", "page two"])
    fake_pymupdf = ModuleType("pymupdf")
    fake_pymupdf.open = lambda path: pdf
    monkeypatch.setitem(sys.modules, "pymupdf", fake_pymupdf)
    return pdf


def test_load_returns_one_document_per_page(two_page_pdf: FakePdf) -> None:
    documents = PyMuPDFReader().load(Path("two.pdf"))

    assert [document.text for document in documents] == ["page one", "page two"]
    assert [document.metadata for document in documents] == [
        {"file_path": "two.pdf", "page_number": 1, "total_pages": 2},
        {"file_path": "two.pdf", "page_number": 2, "total_pages": 2},
    ]


def test_load_adds_the_additional_metadata(two_page_pdf: FakePdf) -> None:
    documents = PyMuPDFReader().load(Path("two.pdf"), {"source": "upload"})

    assert [document.metadata["source"] for document in documents] == [
        "upload",
        "upload",
    ]


def test_load_closes_the_pdf(two_page_pdf: FakePdf) -> None:
    PyMuPDFReader().load(Path("two.pdf"))

    assert two_page_pdf.closed
