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

import asyncio
import inspect
import logging
import math
import signal
import time
import uuid
from contextlib import closing
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, Optional, Type
import dapr.ext.workflow as wf
import grpc
from dapr.clients import DaprClient
from dapr.ext.workflow import DaprWorkflowContext
from dapr.ext.workflow.workflow_state import WorkflowState
from dapr_agents.tool.workflow.agent_tool import agent_workflow_id
from dapr_agents.types.exceptions import (
    AgentError,
    DaprRuntimeVersionNotSupportedError,
)

# Preserve the existing import path for the model helpers in dapr_agents.utils.models.
from dapr_agents.utils.models import (
    is_pydantic_model,
    is_supported_model,
    is_supported_model_instance,
)
from dapr_agents.utils.semver import is_version_supported
from dapr_agents.workflow.utils.default_timeout import DefaultTimeoutInterceptor

logger = logging.getLogger(__name__)


async def wait_for_shutdown() -> None:
    """Block until Ctrl+C or SIGTERM is received."""
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()

    def _set_stop(*_: object) -> None:
        stop.set()

    try:
        loop.add_signal_handler(signal.SIGINT, _set_stop)
        loop.add_signal_handler(signal.SIGTERM, _set_stop)
    except (NotImplementedError, RuntimeError):
        # Windows fallback where add_signal_handler is unavailable
        signal.signal(signal.SIGINT, lambda *_: _set_stop())
        signal.signal(signal.SIGTERM, lambda *_: _set_stop())

    await stop.wait()


def _registry_lookup(agent_name: str, registry: Any) -> Dict[str, Any]:
    """Return the agent's metadata dict from the registry, or {} if not found."""
    try:
        agents = registry.get_agents_metadata(exclude_self=False)
        meta = agents.get(agent_name, {})
        return meta.get("agent", {}) if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _resolve_registry(
    name: str,
    app_id: Optional[str],
    framework: Optional[str],
    registry: Optional[Any],
) -> tuple[Optional[str], Optional[str]]:
    """Look up missing app_id / framework from the registry."""
    if (app_id is None or framework is None) and registry is not None:
        agent_info = _registry_lookup(name, registry)
        if app_id is None:
            app_id = agent_info.get("appid")
        if framework is None:
            framework = agent_info.get("framework")
    return app_id, framework


def call_agent(
    ctx: DaprWorkflowContext,
    name: str,
    input: Any,
    *,
    app_id: Optional[str] = None,
    instance_id: Optional[str] = None,
    framework: Optional[str] = None,
    registry: Optional[Any] = None,
) -> Any:
    """
    Call a DurableAgent's workflow as a child workflow from within another Dapr workflow.

    Must be yielded by the calling workflow:
        result = yield call_agent(ctx, "WeatherAgent", input={...}, app_id="weather-agent")

    If app_id or framework are not provided, they are looked up from the agent registry
    (requires registry to be passed, e.g. an agent's DaprInfra instance).

    Args:
        ctx: The DaprWorkflowContext passed into the calling workflow function.
        name: Name of the target agent (e.g. "WeatherAgent", "weather agent").
        input: Payload to send to the agent.
        app_id: Dapr app ID of the app running the target agent. Looked up from
            registry if not provided.
        instance_id: Optional explicit child workflow instance ID.
        framework: Optional framework name override. Looked up from registry if not
            provided (defaults to "agents" if registry also has no entry).
        registry: Optional registry object (e.g. DaprInfra) used to look up app_id
            and framework when they are not supplied explicitly.

    Returns:
        A Task that must be yielded by the calling workflow.
    """
    app_id, framework = _resolve_registry(name, app_id, framework, registry)

    if app_id is None:
        raise ValueError(
            f"app_id is required for call_agent('{name}') — "
            "provide it directly or pass a registry to look it up."
        )

    workflow_name = agent_workflow_id(name, framework=framework)
    kwargs: Dict[str, Any] = {
        "workflow": workflow_name,
        "input": input,
        "app_id": app_id,
    }
    if instance_id is not None:
        kwargs["instance_id"] = instance_id
    return ctx.call_child_workflow(**kwargs)


def trigger_agent(
    name: str,
    input: Any,
    *,
    app_id: Optional[str] = None,
    timeout_in_seconds: int = 120,
    framework: Optional[str] = None,
    registry: Optional[Any] = None,
) -> Optional[str]:
    """
    Trigger a DurableAgent and block until it completes. No workflow boilerplate needed.

    Schedules the agent's workflow directly on the agent's Dapr app and waits for it.
    The caller only needs the agent name and the Dapr app ID, and runs no workflow
    worker of its own. Safe to call from several threads or replicas at once.

        result = trigger_agent("WeatherAgent", input={...}, app_id="weather-agent")

    If app_id or framework are not provided, they are looked up from the agent registry
    (requires registry to be passed, e.g. an agent's DaprInfra instance).

    Args:
        name: Name of the target agent (e.g. "WeatherAgent").
        input: Payload to send to the agent.
        app_id: Dapr app ID of the app running the target agent. Looked up from
            registry if not provided.
        timeout_in_seconds: How long to wait for completion (default 120s), or 0 to
            wait forever.
        framework: Optional framework name override. Looked up from registry if not
            provided (defaults to "agents" if registry also has no entry).
        registry: Optional registry object (e.g. DaprInfra) used to look up app_id
            and framework when they are not supplied explicitly.

    Returns:
        The serialized output from the agent workflow, or None if it did not finish
        within the timeout.

    Raises:
        AgentError: If the agent's run failed, was terminated or was not found.
        DaprRuntimeVersionNotSupportedError: If the sidecar runs Dapr older than 1.19.
        grpc.RpcError: If Dapr can't start the run, for example because the agent's
            app is not running.
        TimeoutError: If the sidecar doesn't become healthy. This check comes before
            ``timeout_in_seconds`` starts.
    """
    app_id, framework = _resolve_registry(name, app_id, framework, registry)

    if app_id is None:
        raise ValueError(
            f"app_id is required for trigger_agent('{name}') — "
            "provide it directly or pass a registry to look it up."
        )

    workflow_name = agent_workflow_id(name, framework=framework)

    _require_cross_app_scheduling()

    instance_id = uuid.uuid4().hex
    try:
        return _run_on_app(
            app_id, workflow_name, input, instance_id, timeout_in_seconds
        )
    except TimeoutError:
        logger.warning(
            "trigger_agent('%s') timed out after %ds (instance_id=%s). "
            "The workflow may still be running.",
            name,
            timeout_in_seconds,
            instance_id,
        )
        return None


def _require_cross_app_scheduling() -> None:
    """
    Raise if the sidecar can't schedule a workflow on another app.

    Runtimes before 1.19 ignore the target app ID and schedule on the caller's own
    app, where no worker runs the agent, so the call could only time out.
    """
    with DaprClient() as client:
        metadata = client.get_metadata()
    runtime_version = metadata.extended_metadata.get("daprRuntimeVersion")
    if isinstance(runtime_version, str) and not is_version_supported(
        runtime_version, ">=1.19.0"
    ):
        raise DaprRuntimeVersionNotSupportedError(
            f"trigger_agent needs Dapr runtime 1.19 or later, the sidecar runs "
            f"{runtime_version}. Scheduling a workflow on another app needs 1.19."
        )


def _run_on_app(
    app_id: str,
    workflow_name: str,
    input: Any,
    instance_id: str,
    timeout_in_seconds: int,
) -> Optional[str]:
    """
    Run a workflow on another app and return its serialized output.

    Raises TimeoutError if scheduling and running together exceed the timeout. As in
    the Dapr SDK, a timeout of 0 waits forever.
    """
    started_at = time.monotonic()
    with closing(_open_workflow_client(timeout_in_seconds)) as client:
        try:
            client.schedule_new_workflow(
                workflow=workflow_name,
                input=input,
                instance_id=instance_id,
                app_id=app_id,
            )
        except grpc.RpcError as error:
            if _is_timeout(error, timeout_in_seconds, started_at):
                raise TimeoutError("Timed out scheduling the workflow") from error
            raise
        state = client.wait_for_workflow_completion(
            instance_id=instance_id,
            timeout_in_seconds=_remaining_seconds(timeout_in_seconds, started_at),
            fetch_payloads=True,
            app_id=app_id,
        )
    return _completed_output(workflow_name, instance_id, state)


def _completed_output(
    workflow_name: str, instance_id: str, state: Optional[WorkflowState]
) -> Optional[str]:
    """Return the output of a finished run, or raise AgentError if it did not complete."""
    if state is None:
        raise AgentError(f"Run {instance_id} of {workflow_name} was not found.")
    status = state.runtime_status
    if status != wf.WorkflowStatus.COMPLETED:
        details = state.failure_details
        reason = details.message if details else "no failure details"
        raise AgentError(
            f"Run {instance_id} of {workflow_name} ended as {status.name}: {reason}"
        )
    return state.serialized_output


def _is_timeout(
    error: grpc.RpcError, timeout_in_seconds: int, started_at: float
) -> bool:
    """
    Tell whether a scheduling error means that the caller's time ran out.

    The sidecar can cancel the call just before gRPC reports the deadline, so
    CANCELLED counts too once the time is spent. The SDK does the same for its waits.
    """
    if not timeout_in_seconds:
        return False
    if error.code() == grpc.StatusCode.CANCELLED:
        return time.monotonic() - started_at >= timeout_in_seconds
    return error.code() == grpc.StatusCode.DEADLINE_EXCEEDED


def _open_workflow_client(timeout_in_seconds: int) -> wf.DaprWorkflowClient:
    if not timeout_in_seconds:
        return wf.DaprWorkflowClient()
    return wf.DaprWorkflowClient(
        interceptors=[DefaultTimeoutInterceptor(timeout_in_seconds)]
    )


def _remaining_seconds(timeout_in_seconds: int, started_at: float) -> int:
    """Return the whole seconds left, at least 1 because the SDK reads 0 as no timeout."""
    if not timeout_in_seconds:
        return 0
    elapsed = time.monotonic() - started_at
    return max(1, math.ceil(timeout_in_seconds - elapsed))


def is_valid_routable_model(obj: Any) -> bool:
    """Check if a model class can be used for routed messages."""
    return is_dataclass(obj) or is_pydantic_model(obj)


def get_decorated_methods(instance: Any, attribute_name: str) -> Dict[str, Callable]:
    """
    Find all **public** bound methods on `instance` that carry a given decorator attribute.

    This will:
      1. Inspect the class for functions or methods.
      2. Bind them to the instance (so `self` is applied).
      3. Filter in only those where `hasattr(method, attribute_name) is True`.

    Args:
        instance:  Any object whose methods you want to inspect.
        attribute_name:
            The name of the attribute set by your decorator
            (e.g. "_is_task" or "_is_workflow").

    Returns:
        A dict mapping `method_name` → `bound method`.

    Example:
        >>> class A:
        ...     @task
        ...     def foo(self): ...
        ...
        >>> get_decorated_methods(A(), "_is_task")
        {"foo": <bound method A.foo of <A object ...>>}
    """
    discovered: Dict[str, Callable] = {}

    cls = type(instance)
    for name, member in inspect.getmembers(cls, predicate=inspect.isfunction):
        # skip private/protected
        if name.startswith("_"):
            continue

        # bind to instance so that signature(self, ...) works
        try:
            bound = getattr(instance, name)
        except Exception as e:
            logger.warning(f"Could not bind method '{name}': {e}")
            continue

        # pick up only those with our decorator flag
        if hasattr(bound, attribute_name):
            discovered[name] = bound
            logger.debug(f"Discovered decorated method: {name}")

    return discovered


def to_payload(model: Any) -> Dict[str, Any]:
    """
    Convert supported message instances to a JSON-serializable dict.

    Supports:
    - dict: returned as a shallow copy
    - dataclass: converted via asdict()
    - Pydantic v2: model_dump(exclude_none=True)
    - Pydantic v1: dict(exclude_none=True)

    Falls back to dict() if possible, otherwise raises.
    """
    if isinstance(model, dict):
        return dict(model)

    if is_dataclass(model):
        return asdict(model)

    # Pydantic v2
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)

    # Pydantic v1
    if hasattr(model, "dict"):
        return model.dict(exclude_none=True)

    try:
        return dict(model)
    except Exception as e:
        raise TypeError(
            f"Unsupported message payload type for serialization: {type(model)!r}"
        ) from e


def coerce_to_model(model_type: Type[Any], value: Any) -> Any:
    """
    Best-effort coercion of `value` into `model_type` where possible.

    Args:
        model_type: Expected model class/type.
        value: Incoming value.

    Returns:
        Any: Value coerced to `model_type` when feasible; original value otherwise.
    """
    if model_type is Any or model_type is dict:
        return value

    try:
        if isinstance(value, model_type):
            return value
    except TypeError:
        # model_type may be typing constructs (e.g., typing.Dict) that break isinstance
        pass

    if hasattr(model_type, "model_validate"):
        return model_type.model_validate(value)

    if hasattr(model_type, "parse_obj"):
        return model_type.parse_obj(value)

    if is_dataclass(model_type):
        try:
            if isinstance(value, model_type):
                return value
        except TypeError:
            pass
        if isinstance(value, dict):
            return model_type(**value)

    return value
