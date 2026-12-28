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

import json
from typing import Any, Optional


def reject_invalid_arguments(tool_call: Any, finish_reason: Optional[str]) -> None:
    """
    Raise if the arguments of a raw tool call are not valid JSON.

    Such a call can't run, and leaving it out would hide it: the reply would look like
    one without tool calls. Blank arguments pass, because some providers send them for a
    call without arguments, unless the reply was cut off before the first one.

    Args:
        tool_call: One entry of the provider's ``tool_calls`` list.
        finish_reason: Why the model stopped. "length" explains cut-off arguments.

    Raises:
        ValueError: If the arguments are incomplete or not valid JSON.
    """
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    if not isinstance(function, dict):
        return
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return
    if not arguments.strip() and finish_reason != "length":
        return
    try:
        json.loads(arguments)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"The model called tool {function.get('name')!r} with arguments that are "
            f"not valid JSON (finish_reason={finish_reason!r}): {error}"
        ) from error
