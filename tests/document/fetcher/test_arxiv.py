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
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator, List
from unittest.mock import MagicMock

import pytest
import requests

from dapr_agents.document.fetcher.arxiv import ArxivFetcher


class TestArxivFetcherFormatDate:
    """Unit tests for ArxivFetcher._format_date (no network)."""

    def test_yyyymmdd_string_is_padded_to_twelve_digits(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date("20240101") == "202401010000"

    def test_yyyymmddhhmm_string_is_returned_unchanged(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date("202401011200") == "202401011200"

    def test_datetime_object_is_formatted_to_twelve_digits(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date(datetime(2024, 1, 1, 12, 0)) == "202401011200"

    def test_invalid_string_format_raises(self):
        fetcher = ArxivFetcher()
        with pytest.raises(ValueError, match="Invalid date format"):
            fetcher._format_date("invalid_date")

    def test_invalid_calendar_date_raises(self):
        fetcher = ArxivFetcher()
        with pytest.raises(ValueError, match="Invalid date value"):
            fetcher._format_date("20241332")


class FakeResult:
    """An arXiv result with only what arxiv 4 provides: it can't download itself."""

    def __init__(self, entry_id: str, title: str, pdf_url: str | None) -> None:
        self.entry_id = entry_id
        self.title = title
        self.pdf_url = pdf_url
        self.summary = "An abstract."
        self.authors = [SimpleNamespace(name="Ada Lovelace")]
        self.published = self.updated = datetime(2017, 6, 12)
        self.primary_category = "cs.CL"
        self.categories = ["cs.CL"]

    def get_short_id(self) -> str:
        return self.entry_id.split("arxiv.org/abs/")[-1]


ATTENTION = FakeResult(
    entry_id="http://arxiv.org/abs/1706.03762v7",
    title="Attention Is All You Need",
    pdf_url="https://arxiv.org/pdf/1706.03762v7",
)


@pytest.fixture
def arxiv_results(monkeypatch: pytest.MonkeyPatch) -> List[FakeResult]:
    """Replace the optional `arxiv` package with one shaped like arxiv 4.

    Every search returns the results in this list.
    """
    results = [ATTENTION]

    class FakeClient:
        def results(self, search: Any) -> Iterator[FakeResult]:
            return iter(results)

    fake_arxiv = ModuleType("arxiv")
    fake_arxiv.Client = FakeClient
    fake_arxiv.Search = SimpleNamespace
    fake_arxiv.SortCriterion = SimpleNamespace(SubmittedDate="submittedDate")
    fake_arxiv.SortOrder = SimpleNamespace(Descending="descending")
    monkeypatch.setitem(sys.modules, "arxiv", fake_arxiv)
    return results


@pytest.fixture
def pdf_response(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Answer every download with a small PDF and return the response."""
    response = MagicMock(content=b"%PDF-1.4")
    monkeypatch.setattr(requests, "get", MagicMock(return_value=response))
    return response


@pytest.mark.usefixtures("arxiv_results")
class TestArxivFetcherSearch:
    def test_search_returns_a_document_per_result(self) -> None:
        documents = ArxivFetcher().search("transformers")

        assert [document.metadata["title"] for document in documents] == [
            "Attention Is All You Need"
        ]

    def test_search_by_id_returns_the_paper(self) -> None:
        document = ArxivFetcher().search_by_id("1706.03762")

        assert document.metadata["title"] == "Attention Is All You Need"

    def test_search_by_id_returns_none_for_an_unknown_id(
        self, arxiv_results: List[FakeResult]
    ) -> None:
        arxiv_results.clear()

        assert ArxivFetcher().search_by_id("9999.99999") is None


@pytest.mark.usefixtures("arxiv_results", "pdf_response")
class TestArxivFetcherDownload:
    def test_download_saves_the_pdf(self, tmp_path: Path) -> None:
        [metadata] = ArxivFetcher().search("x", download=True, dirpath=tmp_path)

        pdf = tmp_path / "1706.03762v7.Attention_Is_All_You_Need.pdf"
        assert metadata["file_path"] == str(pdf)
        assert pdf.read_bytes() == b"%PDF-1.4"

    def test_download_uses_the_host_for_programs(self, tmp_path: Path) -> None:
        ArxivFetcher().search("x", download=True, dirpath=tmp_path)

        assert requests.get.call_args.args == (
            "https://export.arxiv.org/pdf/1706.03762v7",
        )

    def test_download_accepts_old_style_ids(
        self, tmp_path: Path, arxiv_results: List[FakeResult]
    ) -> None:
        arxiv_results[:] = [
            FakeResult(
                entry_id="http://arxiv.org/abs/quant-ph/0201082v1",
                title="Quantum Computers",
                pdf_url="https://arxiv.org/pdf/quant-ph/0201082v1",
            )
        ]

        ArxivFetcher().search("x", download=True, dirpath=tmp_path)

        assert (tmp_path / "quant-ph_0201082v1.Quantum_Computers.pdf").exists()

    def test_failed_download_leaves_no_file(
        self, tmp_path: Path, pdf_response: MagicMock
    ) -> None:
        pdf_response.raise_for_status.side_effect = requests.HTTPError("404")

        [metadata] = ArxivFetcher().search("x", download=True, dirpath=tmp_path)

        assert "file_path" not in metadata
        assert list(tmp_path.iterdir()) == []

    def test_paper_without_a_pdf_is_not_downloaded(
        self, tmp_path: Path, arxiv_results: List[FakeResult]
    ) -> None:
        arxiv_results[:] = [
            FakeResult("http://arxiv.org/abs/1", title="Withdrawn", pdf_url=None)
        ]

        [metadata] = ArxivFetcher().search("x", download=True, dirpath=tmp_path)

        assert "file_path" not in metadata
        requests.get.assert_not_called()
