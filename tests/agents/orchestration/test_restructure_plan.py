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


"""Rewording a plan step must not lose its substeps."""

import pytest

from dapr_agents.agents.orchestrators.llm.state import PlanStep
from dapr_agents.agents.orchestrators.llm.utils import restructure_plan


@pytest.fixture
def substeps():
    return [
        {"substep": 1.1, "description": "Pick a date", "status": "completed"},
        {"substep": 1.2, "description": "Pick a hotel", "status": "not_started"},
    ]


@pytest.fixture
def plan(substeps):
    return [
        {
            "step": 1,
            "description": "Prepare the trip",
            "status": "in_progress",
            "substeps": substeps,
        }
    ]


def _update(**fields):
    """Build an update the way the orchestrator does, from the model's answer."""
    return PlanStep(step=1, status="in_progress", **fields).model_dump()


def test_rewording_a_step_keeps_its_substeps(plan, substeps):
    [step] = restructure_plan(plan, [_update(description="Prepare the weekend")])

    assert step["description"] == "Prepare the weekend"
    assert step["substeps"] == substeps


def test_new_substeps_replace_the_old_ones(plan):
    new_substeps = [{"substep": 1.1, "description": "Pack", "status": "not_started"}]

    [step] = restructure_plan(
        plan, [_update(description="Prepare the trip", substeps=new_substeps)]
    )

    assert step["substeps"] == new_substeps
