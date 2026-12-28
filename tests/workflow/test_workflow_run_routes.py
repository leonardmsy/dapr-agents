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

"""The routes that act on an existing workflow run answer with a clear status."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from dapr.ext.workflow import WorkflowStatus
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dapr_agents.workflow.runners.agent import AgentRunner

RUN_ID = "run-1"
FINISHED = [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED, WorkflowStatus.TERMINATED]
TERMINATE = (f"/agent/instances/{RUN_ID}/terminate", None)
PURGE = (f"/agent/instances/{RUN_ID}/purge", None)
SUBMIT_INPUT = (
    "/agent/run/input",
    {"request_id": "r1", "target_instance_id": RUN_ID, "answer": "yes"},
)


@pytest.fixture
def wf_client():
    return MagicMock()


@pytest.fixture
def agent():
    return Mock()


@pytest.fixture
def http(wf_client, agent):
    app = FastAPI()
    runner = AgentRunner(wf_client=wf_client, client_factory=MagicMock)
    runner._mount_service_routes(
        fastapi_app=app,
        agent=agent,
        entry_path="/agent/run",
        status_path="/agent/instances/{instance_id}",
        workflow_component="dapr",
        fetch_status_payloads=True,
    )
    return TestClient(app)


def _given_status(wf_client, status):
    wf_client.get_workflow_state.return_value = SimpleNamespace(runtime_status=status)


@pytest.mark.parametrize("path, body", [TERMINATE, PURGE, SUBMIT_INPUT])
def test_unknown_run_answers_404(http, wf_client, agent, path, body):
    wf_client.get_workflow_state.return_value = None

    response = http.post(path, json=body)

    assert response.status_code == 404
    assert response.json() == {"detail": "Workflow instance not found."}
    wf_client.terminate_workflow.assert_not_called()
    wf_client.purge_workflow.assert_not_called()
    wf_client.raise_workflow_event.assert_not_called()
    agent.purge.assert_not_called()


@pytest.mark.parametrize("path, body", [TERMINATE, SUBMIT_INPUT])
def test_running_run_accepts_terminate_and_input(http, wf_client, path, body):
    _given_status(wf_client, WorkflowStatus.RUNNING)

    assert http.post(path, json=body).status_code == 200


def test_purging_an_unfinished_run_answers_409(http, wf_client, agent):
    _given_status(wf_client, WorkflowStatus.RUNNING)

    response = http.post(PURGE[0])

    assert response.status_code == 409
    wf_client.purge_workflow.assert_not_called()
    agent.purge.assert_not_called()


@pytest.mark.parametrize("status", FINISHED)
@pytest.mark.parametrize("path, body", [TERMINATE, SUBMIT_INPUT])
def test_acting_on_a_finished_run_answers_409(
    http, wf_client, agent, path, body, status
):
    _given_status(wf_client, status)

    assert http.post(path, json=body).status_code == 409
    wf_client.terminate_workflow.assert_not_called()
    wf_client.raise_workflow_event.assert_not_called()
    agent.mark_workflow_terminated.assert_not_called()


@pytest.mark.parametrize("status", FINISHED)
def test_finished_run_can_be_purged(http, wf_client, agent, status):
    _given_status(wf_client, status)

    assert http.post(PURGE[0]).status_code == 200
    wf_client.purge_workflow.assert_called_once_with(instance_id=RUN_ID)
    agent.purge.assert_called_once_with(RUN_ID)
