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

from unittest.mock import MagicMock

from dapr_agents.tool.workflow import make_mcp_gateway_via_child_workflow_tool


def test_gateway_tool_accepts_the_arguments_an_agent_passes() -> None:
    gateway = make_mcp_gateway_via_child_workflow_tool(
        target_app_id="tools-app", gateway_workflow_name="mcp_gateway"
    )
    ctx = MagicMock()

    task = gateway(
        ctx=ctx,
        _source_agent="Researcher",
        tool="search",
        arguments={"query": "dapr"},
    )

    assert task is ctx.call_child_workflow.return_value
    ctx.call_child_workflow.assert_called_once_with(
        workflow="mcp_gateway",
        input={"tool": "search", "arguments": {"query": "dapr"}},
        app_id="tools-app",
    )
