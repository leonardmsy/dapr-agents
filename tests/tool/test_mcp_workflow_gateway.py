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

"""Tests for the tool that calls MCP through a gateway workflow in another app."""

from dapr_agents.tool.workflow import make_mcp_gateway_via_child_workflow_tool


def test_gateway_tool_is_labelled_as_mcp():
    gateway = make_mcp_gateway_via_child_workflow_tool(
        target_app_id="gateway-app", gateway_workflow_name="call_mcp_tool"
    )

    assert gateway.source == "mcp"
