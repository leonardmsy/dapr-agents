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


from dapr_agents.agents.orchestrators.llm.prompts import NEXT_STEP_PROMPT


def test_next_step_prompt_says_what_the_agent_cannot_see():
    assert (
        "The agent does not see the task, the plan or earlier results"
        in NEXT_STEP_PROMPT
    )
