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

from unittest.mock import AsyncMock, MagicMock

import pytest

from dapr_agents.workflow.runners.agent import AgentRunner


@pytest.fixture
def runner() -> AgentRunner:
    return AgentRunner(wf_client=MagicMock())


async def test_run_sync_in_a_running_loop_raises_the_runs_own_error(
    runner: AgentRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = RuntimeError("vector index missing")
    monkeypatch.setattr(runner, "run", AsyncMock(side_effect=error))

    with pytest.raises(RuntimeError, match="vector index missing"):
        runner.run_sync(MagicMock())


async def test_run_sync_in_a_running_loop_returns_the_output(
    runner: AgentRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "run", AsyncMock(return_value="output"))

    assert runner.run_sync(MagicMock()) == "output"


def test_run_sync_without_a_running_loop_returns_the_output(
    runner: AgentRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "run", AsyncMock(return_value="output"))

    assert runner.run_sync(MagicMock()) == "output"
