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

"""A tool call whose arguments are not valid JSON must not be dropped."""

from typing import Any, Dict, Optional

import pytest
from openai.types.chat import ChatCompletion

from dapr_agents.llm.dapr.utils import process_dapr_chat_response
from dapr_agents.llm.huggingface.utils import process_hf_chat_response
from dapr_agents.llm.openai.utils import process_openai_chat_response


class _HFResponse:
    """The part of huggingface_hub's ChatCompletionOutput that the parser uses."""

    def __init__(self, response: Dict[str, Any]) -> None:
        self._response = response

    def model_dump(self) -> Dict[str, Any]:
        return self._response


PARSERS = {
    "openai": lambda r: process_openai_chat_response(ChatCompletion.model_validate(r)),
    "dapr": process_dapr_chat_response,
    "huggingface": lambda r: process_hf_chat_response(_HFResponse(r)),
}


def _response(
    *arguments: Optional[str], finish_reason: str = "tool_calls"
) -> Dict[str, Any]:
    tool_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "save_report", "arguments": text},
        }
        for i, text in enumerate(arguments)
    ]
    return {
        "id": "r1",
        "created": 1,
        "model": "m",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                },
            }
        ],
    }


@pytest.fixture(params=PARSERS.values(), ids=PARSERS.keys())
def parse(request):
    return request.param


@pytest.mark.parametrize("arguments", ['{"body": "Dapr is', ""])
def test_cut_off_arguments_raise(parse, arguments):
    response = _response(arguments, finish_reason="length")
    with pytest.raises(ValueError, match="'save_report'.*finish_reason='length'"):
        parse(response)


def test_one_invalid_call_among_valid_ones_raises(parse):
    with pytest.raises(ValueError, match="not valid JSON"):
        parse(_response('{"body": "a"}', "{body: b}"))


def test_valid_arguments_are_kept(parse):
    message = parse(_response('{"body": "a"}')).results[0].message
    assert [c.function.arguments for c in message.tool_calls] == ['{"body": "a"}']


def test_blank_arguments_do_not_raise(parse):
    parse(_response("", "  "))
