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


"""An answer cut off at the token limit must fail with an error that says so."""

from typing import Any, Dict, Optional

import pytest
from pydantic import BaseModel

from dapr_agents.llm.utils.response import ResponseHandler
from dapr_agents.types.exceptions import StructureError


class City(BaseModel):
    name: str


def _parse(content: Optional[str], finish_reason: str, mode: str = "json") -> Any:
    response: Dict[str, Any] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ]
    }
    return ResponseHandler.process_response(
        response, "openai", response_format=City, structured_mode=mode
    )


@pytest.mark.parametrize("content", [None, "", '{"name": "Os'])
@pytest.mark.parametrize("mode", ["json", "function_call"])
def test_cut_off_answer_names_the_token_limit(content, mode):
    with pytest.raises(StructureError, match="token limit.*finish_reason='length'"):
        _parse(content, "length", mode)


def test_cut_off_anthropic_answer_names_the_token_limit():
    response = {
        "role": "assistant",
        "content": [{"type": "text", "text": '{"name": "Os'}],
        "stop_reason": "max_tokens",
    }

    with pytest.raises(StructureError, match="token limit"):
        ResponseHandler.process_response(response, "anthropic", response_format=City)


def test_upper_case_finish_reason_is_recognised():
    with pytest.raises(StructureError, match="token limit"):
        _parse('{"name": "Os', "MAX_TOKENS")


def test_other_failures_keep_their_error():
    with pytest.raises(StructureError) as error:
        _parse('{"name": "Os', "stop")

    assert "token limit" not in str(error.value)


def test_complete_answer_at_the_limit_is_accepted():
    assert _parse('{"name": "Oslo"}', "length") == City(name="Oslo")
