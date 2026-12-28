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

"""Tests for the default timeout of a workflow client's calls."""

from typing import Any, Optional

import grpc
import pytest

from dapr_agents.workflow.utils.default_timeout import DefaultTimeoutInterceptor


def _intercept(timeout: Optional[float]) -> Any:
    """Return the details a call is sent with when the default timeout is 10 seconds."""
    details = grpc.ClientCallDetails()
    details.method = "/Service/Method"
    details.timeout = timeout
    details.metadata = (("dapr-api-token", "secret"),)
    details.credentials = details.wait_for_ready = details.compression = None
    return DefaultTimeoutInterceptor(10).intercept_unary_unary(
        lambda sent, _request: sent, details, None
    )


@pytest.mark.parametrize(
    ("own_timeout", "sent_timeout"), [(None, 10), (3, 3), (60, 60)]
)
def test_only_calls_without_timeout_get_the_default(own_timeout, sent_timeout):
    assert _intercept(own_timeout).timeout == sent_timeout


def test_metadata_is_kept():
    assert _intercept(None).metadata == (("dapr-api-token", "secret"),)
