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

"""Spans emitted when ``AgentRunner`` schedules an agent's workflow.

The runner methods are wrapped with wrapt, as the instrumentor does, because the
wrappers depend on what wrapt passes them (a bound method, without ``self``).
"""

import asyncio
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import MagicMock

import pytest
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode, format_span_id
from wrapt import FunctionWrapper

from dapr_agents.observability.context_storage import get_workflow_context
from dapr_agents.observability.wrappers.workflow import (
    WorkflowMonitorWrapper,
    WorkflowRunWrapper,
)
from dapr_agents.workflow.decorators import workflow_entry
from dapr_agents.workflow.runners.agent import AgentRunner
from dapr_agents.workflow.runners.base import WorkflowRunner

INSTANCE_ID = "agent-runner-spans-1"
PAYLOAD = {"task": "Weather in Paris?"}


class _Agent:
    name = "Weather"
    profile = SimpleNamespace(role="Forecaster", goal="Report the weather")
    agent_workflow_name = "dapr.agents.Weather.workflow"

    @workflow_entry
    def agent_workflow(self, ctx: Any, message: Any) -> None:
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _clean_otel_context() -> Iterator[None]:
    token = context_api.attach(context_api.Context())
    yield
    context_api.detach(token)


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Collects the spans of ``WorkflowRunner``, instrumented for one test."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    for method, wrapper in (
        ("run_workflow", WorkflowRunWrapper(tracer)),
        ("run_workflow_async", WorkflowMonitorWrapper(tracer)),
    ):
        original = getattr(WorkflowRunner, method)
        monkeypatch.setattr(WorkflowRunner, method, FunctionWrapper(original, wrapper))
    return exporter


@pytest.fixture
def workflow_client() -> MagicMock:
    client = MagicMock()
    client.schedule_new_workflow.return_value = INSTANCE_ID
    client.wait_for_workflow_completion.return_value = SimpleNamespace(
        serialized_output='{"content": "Sunny"}'
    )
    return client


@pytest.fixture
def runner(workflow_client: MagicMock) -> AgentRunner:
    return AgentRunner(wf_client=workflow_client)


def _run_agent(runner: AgentRunner, *, detach: bool) -> Any:
    entry = runner.discover_entry(_Agent())
    return asyncio.run(
        runner.run_workflow_async(
            entry, PAYLOAD, instance_id=INSTANCE_ID, detach=detach
        )
    )


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    (span,) = exporter.get_finished_spans()
    return span


@pytest.mark.parametrize("detach", [False, True])
def test_run_emits_one_span_named_after_the_agent(
    runner: AgentRunner, exporter: InMemorySpanExporter, detach: bool
) -> None:
    _run_agent(runner, detach=detach)

    assert _only_span(exporter).name == "invoke_agent Weather"


@pytest.mark.parametrize("detach", [False, True])
def test_span_describes_the_agent_run(
    runner: AgentRunner, exporter: InMemorySpanExporter, detach: bool
) -> None:
    _run_agent(runner, detach=detach)

    attributes = _only_span(exporter).attributes or {}
    expected = {
        "agent.name": "Weather",
        "agent.role": "Forecaster",
        "agent.goal": "Report the weather",
        "gen_ai.agent.name": "Weather",
        "gen_ai.agent.description": "Report the weather",
        "workflow.name": "dapr.agents.Weather.workflow",
        "workflow.instance_id": INSTANCE_ID,
        "input.value": '{"task": "Weather in Paris?"}',
    }
    assert {key: attributes.get(key) for key in expected} == expected


@pytest.mark.parametrize(
    ("detach", "operation"), [(False, "run_and_wait"), (True, "run")]
)
def test_span_records_whether_the_run_was_awaited(
    runner: AgentRunner,
    exporter: InMemorySpanExporter,
    detach: bool,
    operation: str,
) -> None:
    _run_agent(runner, detach=detach)

    attributes = _only_span(exporter).attributes or {}
    assert attributes["workflow.operation"] == operation


@pytest.mark.parametrize("detach", [False, True])
def test_activities_are_parented_to_the_span(
    runner: AgentRunner, exporter: InMemorySpanExporter, detach: bool
) -> None:
    _run_agent(runner, detach=detach)

    stored = get_workflow_context(f"__workflow_context_{INSTANCE_ID}__") or {}
    span_id = format_span_id(_only_span(exporter).get_span_context().span_id)
    assert stored["traceparent"].split("-")[2] == span_id


def test_scheduling_failure_marks_the_span_as_failed(
    runner: AgentRunner, workflow_client: MagicMock, exporter: InMemorySpanExporter
) -> None:
    workflow_client.schedule_new_workflow.side_effect = ValueError("no such workflow")

    with pytest.raises(ValueError, match="no such workflow"):
        _run_agent(runner, detach=False)

    span = _only_span(exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})["error.type"] == "ValueError"
