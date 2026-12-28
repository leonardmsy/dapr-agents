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

import copy
import logging
from functools import partial
from inspect import Parameter, signature
from typing import Any, Callable, Dict, Optional, Set, Type

from dapr_agents.tool.base import AgentTool
from dapr_agents.types import ToolError
from pydantic import BaseModel, create_model

logger = logging.getLogger(__name__)

# Set by the agent when it dispatches a tool, next to the workflow context.
_HIDDEN_KWARGS = ("_source_agent", "_child_instance_id", "_stream_context")


def _declared_names(args_model: Type[BaseModel]) -> Set[str]:
    """The field names and aliases of ``args_model``."""
    fields = args_model.model_fields
    return set(fields) | {f.alias for f in fields.values() if f.alias}


def _bound_names(func: Any) -> Set[str]:
    """The arguments bound by ``functools.partial`` anywhere under ``func``."""
    names: Set[str] = set()
    while func is not None:
        if isinstance(func, partial):
            names.update(func.keywords)
            func = func.func
        else:
            func = getattr(func, "__wrapped__", None)
    return names


class WorkflowContextInjectedTool(AgentTool):
    """
    AgentTool variant that allows the *agent* to inject a Dapr workflow context
    into tool execution without exposing that context as part of the tool schema.

    The injected context is passed via a dedicated kwarg (default: "ctx").
    It is *not* validated by args_model and is omitted from args_schema.
    """

    # Name of the kwarg used to pass the workflow context at execution time.
    context_kwarg: str = "ctx"

    def _initialize_from_func(self, func: Callable) -> None:
        """Skip automatic schema inference from the executor function.

        Workflow-injected tool executors have hidden kwargs (``ctx``,
        ``_source_agent``, ``_child_instance_id``) that Pydantic rejects
        as field names.  The ``args_model`` for these tools is always
        provided explicitly (from the MCP input schema or empty), so
        inference from the function signature is never needed.
        """
        if self.args_model is None:
            # No schema provided — use an empty model rather than trying
            # to infer from the function signature.

            self.args_model = create_model(f"{self.name}Args")

    def accept_llm_arguments(self, arguments: Any) -> Dict[str, Any]:
        """
        Keep the arguments an LLM may set, and check them against the schema.

        The executor can have parameters the schema doesn't declare, such as the
        target of an agent tool, and an LLM that names one must not change it.
        An undeclared argument is kept only if the executor requires it, or if
        nothing but its ``**kwargs`` can take it.

        Args:
            arguments: The decoded arguments of the LLM's tool call.

        Returns:
            The arguments to call this tool with, values unchanged.

        Raises:
            ToolError: If the arguments are not an object or don't match
                ``args_model``.
        """
        if not isinstance(arguments, dict):
            raise ToolError(
                f"Validation error in tool '{self.name}': arguments must be a "
                f"JSON object, not {type(arguments).__name__}"
            )
        accepted = {
            name: value for name, value in arguments.items() if self._llm_may_set(name)
        }
        if self.args_model is not None:
            # The call validates again, so a validator that edits its input
            # must not reach the arguments returned here.
            self._validate_args(self.args_model, copy.deepcopy(accepted))
        return accepted

    def _llm_may_set(self, name: str) -> bool:
        if name == self.context_kwarg or name in _HIDDEN_KWARGS:
            return False
        if self.args_model is not None and name in _declared_names(self.args_model):
            return True
        func = self.func or self._run
        if name in _bound_names(func):
            return False
        parameters = signature(func).parameters
        takes_kwargs = any(p.kind is Parameter.VAR_KEYWORD for p in parameters.values())
        parameter = parameters.get(name)
        if parameter is None or parameter.kind is Parameter.VAR_KEYWORD:
            # An MCP server may accept more than the local schema shows.
            return takes_kwargs
        # A default is the developer's setting. Without one the call can't
        # succeed unless the LLM fills it, as in a tool without an args_model.
        return parameter.default is Parameter.empty

    def _validate_args(
        self, args_model: Type[BaseModel], arguments: Dict[str, Any]
    ) -> BaseModel:
        """Validate ``arguments``, turning a failure into a ``ToolError``."""
        try:
            return args_model(**arguments)
        except Exception as exc:  # a custom validator can raise anything
            raise ToolError(f"Validation error in tool '{self.name}': {exc}") from exc

    def _validate_and_prepare_args(
        self, func: Callable, *args: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Pop workflow context and any hidden runtime kwargs out of kwargs, validate
        the remaining args against args_model, then re-attach the hidden kwargs so
        the executor receives them without exposing them in the LLM tool schema.

        Hidden kwargs stripped here:
          - ``ctx``              — Dapr workflow context (required)
          - ``_source_agent``    — name of the calling agent, used for "on-behalf-of"
                                    labelling (optional)
          - ``_child_instance_id`` — explicit instance ID for child workflows
                                      (optional, used by AgentWorkflowTool)
          - ``_stream_context``  — streaming session context propagated into child
                                     workflows (optional, used by AgentWorkflowTool)
        """
        ctx = kwargs.pop(self.context_kwarg, None)
        if ctx is None:
            tool_name = getattr(self, "name", "<unknown>")
            tool_class = type(self).__name__
            raise ToolError(
                f"Missing workflow context for tool '{tool_name}' ({tool_class}). "
                f"This tool must be yielded from a workflow context (pass "
                f"'{self.context_kwarg}=<DaprWorkflowContext>'), not executed "
                f"through the run_tool activity. If the LLM emitted this tool "
                f"call, ensure the dispatch loop routed it inline via "
                f"WorkflowContextInjectedTool handling, not via ctx.call_activity."
            )
        source_agent = kwargs.pop("_source_agent", None)
        child_instance_id = kwargs.pop("_child_instance_id", None)
        stream_context = kwargs.pop("_stream_context", None)

        # Validate user-provided kwargs against args_model when the schema
        # defines fields. We catch invalid arguments early — before the child
        # workflow is scheduled — but preserve the original kwargs so MCP tools
        # can accept fields the local schema doesn't know about.
        validated: Dict[str, Any] = dict(kwargs)
        if self.args_model is not None:
            schema_props = self.args_model.model_json_schema().get("properties") or {}
            if schema_props:
                coerced = self._validate_args(self.args_model, kwargs).model_dump(
                    by_alias=True
                )
                # Drop nulls for optional fields (unset or explicit) so MCP
                # servers don't reject them, but keep an explicit null on a
                # required nullable field: omitting it would be a missing
                # required argument.
                for name, field in self.args_model.model_fields.items():
                    key = field.alias or name
                    if coerced.get(key, ...) is None and not field.is_required():
                        coerced.pop(key)
                # Use Pydantic-coerced values for known schema fields; pass
                # through any extra kwargs unchanged (MCP tools may accept
                # fields the local schema doesn't model).
                known = _declared_names(self.args_model)
                extras = {k: v for k, v in kwargs.items() if k not in known}
                validated = {**coerced, **extras}

        validated[self.context_kwarg] = ctx
        if source_agent is not None:
            validated["_source_agent"] = source_agent
        if child_instance_id is not None:
            validated["_child_instance_id"] = child_instance_id
        if stream_context is not None:
            validated["_stream_context"] = stream_context
        return validated
