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

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from typing import Callable, Iterator
from unittest.mock import ANY, MagicMock, create_autospec, patch

import dapr.ext.workflow as wf
import grpc
import pytest

from dapr_agents.types.exceptions import (
    AgentError,
    DaprRuntimeVersionNotSupportedError,
)
from dapr_agents.workflow.utils import core
from dapr_agents.workflow.utils.core import call_agent, trigger_agent
from tests.conftest import RealDaprWorkflowClient


# ---------------------------------------------------------------------------
# call_agent tests
# ---------------------------------------------------------------------------


def _make_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.call_child_workflow.return_value = MagicMock()
    return ctx


def test_call_agent_constructs_correct_workflow_name():
    ctx = _make_ctx()
    call_agent(ctx, "WeatherAgent", input={"task": "test"}, app_id="weather-agent")
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["workflow"] == "dapr.agents.WeatherAgent.workflow"


def test_call_agent_sanitizes_name():
    ctx = _make_ctx()
    call_agent(ctx, "weather agent", input={}, app_id="weather-agent")
    kwargs = ctx.call_child_workflow.call_args.kwargs
    # Spaces are stripped (invalid per spec), but casing is preserved
    assert kwargs["workflow"] == "dapr.agents.weatheragent.workflow"


def test_call_agent_passes_app_id():
    ctx = _make_ctx()
    call_agent(ctx, "WeatherAgent", input={}, app_id="my-app")
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["app_id"] == "my-app"


def test_call_agent_passes_input():
    ctx = _make_ctx()
    payload = {"task": "What is the weather?"}
    call_agent(ctx, "WeatherAgent", input=payload, app_id="weather-agent")
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["input"] == payload


def test_call_agent_with_instance_id():
    ctx = _make_ctx()
    call_agent(
        ctx, "WeatherAgent", input={}, app_id="weather-agent", instance_id="abc-123"
    )
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["instance_id"] == "abc-123"


def test_call_agent_without_instance_id():
    ctx = _make_ctx()
    call_agent(ctx, "WeatherAgent", input={}, app_id="weather-agent")
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert "instance_id" not in kwargs


def test_call_agent_with_framework():
    ctx = _make_ctx()
    call_agent(
        ctx, "WeatherAgent", input={}, app_id="weather-agent", framework="openai"
    )
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["workflow"] == "dapr.openai.WeatherAgent.workflow"


def test_call_agent_returns_task():
    ctx = _make_ctx()
    task = MagicMock()
    ctx.call_child_workflow.return_value = task
    result = call_agent(ctx, "WeatherAgent", input={}, app_id="weather-agent")
    assert result is task


def test_call_agent_raises_without_app_id_and_no_registry():
    ctx = _make_ctx()
    with pytest.raises(ValueError, match="app_id is required"):
        call_agent(ctx, "WeatherAgent", input={})


def test_call_agent_looks_up_app_id_from_registry():
    ctx = _make_ctx()
    registry = MagicMock()
    registry.get_agents_metadata.return_value = {
        "WeatherAgent": {"agent": {"appid": "weather-agent", "framework": None}}
    }
    call_agent(ctx, "WeatherAgent", input={}, registry=registry)
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["app_id"] == "weather-agent"


def test_call_agent_looks_up_framework_from_registry():
    ctx = _make_ctx()
    registry = MagicMock()
    registry.get_agents_metadata.return_value = {
        "WeatherAgent": {"agent": {"appid": "weather-agent", "framework": "openai"}}
    }
    call_agent(ctx, "WeatherAgent", input={}, registry=registry)
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["workflow"] == "dapr.openai.WeatherAgent.workflow"


def test_call_agent_explicit_app_id_overrides_registry():
    ctx = _make_ctx()
    registry = MagicMock()
    registry.get_agents_metadata.return_value = {
        "WeatherAgent": {"agent": {"appid": "registry-app", "framework": None}}
    }
    call_agent(ctx, "WeatherAgent", input={}, app_id="explicit-app", registry=registry)
    kwargs = ctx.call_child_workflow.call_args.kwargs
    assert kwargs["app_id"] == "explicit-app"


# ---------------------------------------------------------------------------
# trigger_agent tests
# ---------------------------------------------------------------------------


class _SchedulingError(grpc.RpcError):
    def __init__(self, status: grpc.StatusCode) -> None:
        self._status = status

    def code(self) -> grpc.StatusCode:
        return self._status


@pytest.fixture
def workflow_client(monkeypatch) -> MagicMock:
    """The client ``trigger_agent`` opens; its workflow completes immediately."""
    client = create_autospec(RealDaprWorkflowClient, instance=True)
    client.wait_for_workflow_completion.return_value = SimpleNamespace(
        runtime_status=wf.WorkflowStatus.COMPLETED,
        serialized_output='{"answer": "Sunny"}',
        failure_details=None,
    )
    monkeypatch.setattr(wf, "DaprWorkflowClient", lambda **_: client)
    return client


@pytest.fixture
def set_runtime_version(monkeypatch) -> Callable[[str], None]:
    """Make the sidecar report the given Dapr runtime version."""

    def _set(version: str) -> None:
        client = MagicMock()
        metadata = client.__enter__.return_value.get_metadata.return_value
        metadata.extended_metadata = {"daprRuntimeVersion": version}
        monkeypatch.setattr(core, "DaprClient", lambda: client)

    return _set


@pytest.fixture
def unresponsive_sidecar(monkeypatch) -> Iterator[None]:
    """Point the real client at a server that accepts calls but never answers."""
    shutting_down = threading.Event()

    def _never_answer(_request, _context) -> bytes:
        shutting_down.wait()
        return b""

    class _Handler(grpc.GenericRpcHandler):
        def service(self, _handler_call_details):
            return grpc.unary_unary_rpc_method_handler(_never_answer)

    server = grpc.server(ThreadPoolExecutor(max_workers=1), handlers=[_Handler()])
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    monkeypatch.setattr(
        wf,
        "DaprWorkflowClient",
        partial(RealDaprWorkflowClient, host="127.0.0.1", port=str(port)),
    )
    yield
    shutting_down.set()
    server.stop(grace=None)


def test_trigger_agent_schedules_agent_workflow_on_agent_app(workflow_client):
    trigger_agent("WeatherAgent", input={"task": "test"}, app_id="weather-agent")

    workflow_client.schedule_new_workflow.assert_called_once_with(
        workflow="dapr.agents.WeatherAgent.workflow",
        input={"task": "test"},
        instance_id=ANY,
        app_id="weather-agent",
    )


def test_trigger_agent_waits_for_scheduled_run_on_agent_app(workflow_client):
    trigger_agent(
        "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=60
    )

    scheduled = workflow_client.schedule_new_workflow.call_args.kwargs
    workflow_client.wait_for_workflow_completion.assert_called_once_with(
        instance_id=scheduled["instance_id"],
        timeout_in_seconds=60,
        fetch_payloads=True,
        app_id="weather-agent",
    )


def test_trigger_agent_starts_no_local_worker(workflow_client, monkeypatch):
    """Dapr can hand a run to any worker of the caller's app, so a worker started
    for one call could pick up the run of another."""
    start_worker = MagicMock()
    monkeypatch.setattr(wf, "WorkflowRuntime", start_worker)

    trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    start_worker.assert_not_called()


def test_trigger_agent_closes_client_on_success(workflow_client):
    trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    workflow_client.close.assert_called_once_with()


def test_trigger_agent_closes_client_on_exception(workflow_client):
    workflow_client.schedule_new_workflow.side_effect = RuntimeError("no sidecar")

    with pytest.raises(RuntimeError, match="no sidecar"):
        trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    workflow_client.close.assert_called_once_with()


def test_trigger_agent_timeout_logs_warning_and_returns_none(workflow_client):
    workflow_client.wait_for_workflow_completion.side_effect = TimeoutError("timed out")

    with patch("dapr_agents.workflow.utils.core.logger") as mock_logger:
        result = trigger_agent(
            "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=5
        )

    assert result is None
    mock_logger.warning.assert_called_once()


@pytest.mark.timeout(10)
def test_trigger_agent_timeout_covers_scheduling(unresponsive_sidecar):
    result = trigger_agent(
        "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=1
    )

    assert result is None


def test_trigger_agent_returns_none_if_sidecar_cancels_at_the_deadline(
    workflow_client, monkeypatch
):
    clock = SimpleNamespace(monotonic=iter([100.0, 160.0]).__next__)
    monkeypatch.setattr(core, "time", clock)
    workflow_client.schedule_new_workflow.side_effect = _SchedulingError(
        grpc.StatusCode.CANCELLED
    )

    result = trigger_agent(
        "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=60
    )

    assert result is None


def test_trigger_agent_waits_only_for_time_left_after_scheduling(
    workflow_client, monkeypatch
):
    clock = SimpleNamespace(monotonic=iter([100.0, 104.0]).__next__)
    monkeypatch.setattr(core, "time", clock)

    trigger_agent(
        "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=60
    )

    waited = workflow_client.wait_for_workflow_completion.call_args.kwargs
    assert waited["timeout_in_seconds"] == 56


def test_trigger_agent_without_timeout_waits_forever(workflow_client):
    trigger_agent(
        "WeatherAgent", input={}, app_id="weather-agent", timeout_in_seconds=0
    )

    waited = workflow_client.wait_for_workflow_completion.call_args.kwargs
    assert waited["timeout_in_seconds"] == 0


@pytest.mark.parametrize(
    ("status", "timeout_in_seconds"),
    [
        pytest.param(grpc.StatusCode.FAILED_PRECONDITION, 60, id="app-not-running"),
        pytest.param(grpc.StatusCode.DEADLINE_EXCEEDED, 0, id="not-our-timeout"),
        pytest.param(grpc.StatusCode.CANCELLED, 60, id="cancelled-early"),
    ],
)
def test_trigger_agent_raises_scheduling_errors(
    workflow_client, status, timeout_in_seconds
):
    workflow_client.schedule_new_workflow.side_effect = _SchedulingError(status)

    with pytest.raises(_SchedulingError):
        trigger_agent(
            "WeatherAgent",
            input={},
            app_id="weather-agent",
            timeout_in_seconds=timeout_in_seconds,
        )


def test_trigger_agent_returns_serialized_output(workflow_client):
    result = trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    assert result == '{"answer": "Sunny"}'


def test_trigger_agent_raises_when_run_fails(workflow_client):
    workflow_client.wait_for_workflow_completion.return_value = SimpleNamespace(
        runtime_status=SimpleNamespace(name="FAILED"),
        serialized_output=None,
        failure_details=SimpleNamespace(message="model not found"),
    )

    with pytest.raises(AgentError, match="WeatherAgent.*FAILED: model not found"):
        trigger_agent("WeatherAgent", input={}, app_id="weather-agent")


def test_trigger_agent_raises_when_run_is_terminated(workflow_client):
    workflow_client.wait_for_workflow_completion.return_value = SimpleNamespace(
        runtime_status=SimpleNamespace(name="TERMINATED"),
        serialized_output=None,
        failure_details=None,
    )

    with pytest.raises(AgentError, match="TERMINATED: no failure details"):
        trigger_agent("WeatherAgent", input={}, app_id="weather-agent")


def test_trigger_agent_raises_when_run_is_not_found(workflow_client):
    workflow_client.wait_for_workflow_completion.return_value = None

    with pytest.raises(AgentError, match="WeatherAgent.*not found"):
        trigger_agent("WeatherAgent", input={}, app_id="weather-agent")


def test_trigger_agent_raises_without_app_id_and_no_registry():
    with pytest.raises(ValueError, match="app_id is required"):
        trigger_agent("WeatherAgent", input={})


def test_trigger_agent_looks_up_app_id_and_framework_from_registry(workflow_client):
    registry = MagicMock()
    registry.get_agents_metadata.return_value = {
        "WeatherAgent": {"agent": {"appid": "weather-agent", "framework": "openai"}}
    }

    trigger_agent("WeatherAgent", input={}, registry=registry)

    scheduled = workflow_client.schedule_new_workflow.call_args.kwargs
    assert scheduled["workflow"] == "dapr.openai.WeatherAgent.workflow"
    assert scheduled["app_id"] == "weather-agent"


def test_trigger_agent_rejects_runtime_without_cross_app_scheduling(
    workflow_client, set_runtime_version
):
    set_runtime_version("1.18.3")

    with pytest.raises(DaprRuntimeVersionNotSupportedError, match="1.18.3"):
        trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    workflow_client.schedule_new_workflow.assert_not_called()


@pytest.mark.parametrize("version", ["1.19.0", "1.20.1", "edge"])
def test_trigger_agent_accepts_runtime_with_cross_app_scheduling(
    workflow_client, set_runtime_version, version
):
    set_runtime_version(version)

    trigger_agent("WeatherAgent", input={}, app_id="weather-agent")

    workflow_client.schedule_new_workflow.assert_called_once()


# ---------------------------------------------------------------------------
# Root import test
# ---------------------------------------------------------------------------


def test_importable_from_root():
    from dapr_agents import call_agent as ca, trigger_agent as ta  # noqa: F401

    assert callable(ca)
    assert callable(ta)
