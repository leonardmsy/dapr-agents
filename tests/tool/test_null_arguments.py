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


"""A model sends null for an optional tool argument that it has no value for."""

from datetime import date
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult
from mcp.types import Tool as MCPTool
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from dapr_agents.tool.base import AgentTool, tool
from dapr_agents.types import ToolError


@tool
def find_orders(city: str, status: Optional[str]) -> str:
    """Find orders in a city, with any status if none is given."""
    return f"{city}/{status}"


def test_null_reaches_a_required_parameter():
    assert find_orders.run(city="Oslo", status=None) == "Oslo/None"


@pytest.mark.asyncio
async def test_null_reaches_a_required_parameter_of_an_async_tool():
    @tool
    async def find_orders_async(status: Optional[str]) -> str:
        """Find orders."""
        return f"status={status}"

    assert await find_orders_async.arun(status=None) == "status=None"


def test_null_reaches_a_required_field_of_an_explicit_args_model():
    class FindOrdersArgs(BaseModel):
        status: Optional[str]

    find = AgentTool(
        name="FindOrders",
        description="Find orders.",
        args_model=FindOrdersArgs,
        func=lambda **arguments: arguments,
    )

    assert find.run(status=None) == {"status": None}


@pytest.mark.asyncio
async def test_null_reaches_an_mcp_server_only_for_a_required_property():
    nullable_text = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(content=[])
    mcp_tool = AgentTool.from_mcp(
        MCPTool(
            name="find_orders",
            description="Find orders.",
            inputSchema={
                "type": "object",
                "properties": {"status": nullable_text, "city": nullable_text},
                "required": ["status"],
            },
        ),
        session=session,
    )

    await mcp_tool.arun(status=None, city=None)

    assert session.call_tool.call_args.args[1] == {"status": None}


def test_null_still_selects_the_default_of_a_parameter():
    @tool
    def list_orders(status: Optional[str] = "open") -> str:
        """List orders."""
        return f"status={status}"

    assert list_orders.run(status=None) == "status=open"


def test_null_selects_the_default_when_only_the_args_model_requires_the_value():
    class ListOrdersArgs(BaseModel):
        limit: Optional[int]

    def list_orders(limit: int = 10) -> str:
        return f"limit={limit}"

    list_tool = AgentTool(
        name="ListOrders",
        description="List orders.",
        args_model=ListOrdersArgs,
        func=list_orders,
    )

    assert list_tool.run(limit=None) == "limit=10"


def test_null_reaches_a_parameter_that_only_the_args_model_makes_optional():
    class ShowOrderArgs(BaseModel):
        note: Optional[str] = None

    def show_order(note: Optional[str]) -> str:
        return f"note={note}"

    show_tool = AgentTool(
        name="ShowOrder",
        description="Show an order.",
        args_model=ShowOrderArgs,
        func=show_order,
    )

    assert show_tool.run() == "note=None"


def _ship(note: str = "none") -> str:
    return f"note={note}"


class _UnknownFieldArgs(BaseModel):
    reason: Optional[str]


class _ExcludedFieldArgs(BaseModel):
    reason: str = Field(exclude=True)


class _AliasedFieldArgs(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    remark: str = Field(alias="note")


@pytest.mark.parametrize(
    ("args_model", "arguments", "result"),
    [
        (_UnknownFieldArgs, {"reason": None}, "note=none"),
        (_ExcludedFieldArgs, {"reason": "late"}, "note=none"),
        (_AliasedFieldArgs, {"note": "fragile"}, "note=fragile"),
    ],
)
def test_no_null_is_added_that_the_function_cannot_take(args_model, arguments, result):
    ship_tool = AgentTool(
        name="Ship", description="Ship.", args_model=args_model, func=_ship
    )

    assert ship_tool.run(**arguments) == result


def test_serializer_of_an_absent_optional_argument_is_not_called():
    class ListOrdersArgs(BaseModel):
        since: Optional[date] = None

        @field_serializer("since")
        def _to_text(self, since: date) -> str:
            return since.isoformat()

    def list_orders(since: str = "ever") -> str:
        return f"since={since}"

    list_tool = AgentTool(
        name="ListOrders",
        description="List orders.",
        args_model=ListOrdersArgs,
        func=list_orders,
    )

    assert list_tool.run() == "since=ever"


def test_null_for_variadic_keywords_means_no_keywords():
    @tool
    def collect(**kwargs: Any) -> str:
        """Collect anything."""
        return f"{kwargs}"

    assert collect.run(kwargs=None) == "{}"


def test_missing_required_argument_is_still_an_error():
    with pytest.raises(ToolError, match="status"):
        find_orders.run(city="Oslo")
