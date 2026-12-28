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

from dataclasses import dataclass
from typing import Any, Callable, Optional

import grpc


@dataclass(frozen=True)
class _CallDetails(grpc.ClientCallDetails):
    """gRPC defines this interface without a class to build it from."""

    method: str
    timeout: Optional[float]
    metadata: Any
    credentials: Any
    wait_for_ready: Any
    compression: Any


class DefaultTimeoutInterceptor(grpc.UnaryUnaryClientInterceptor):
    """
    Bounds the calls of one client that set no timeout of their own.

    ``DaprWorkflowClient.schedule_new_workflow`` takes no timeout and blocks while
    the target app is unreachable. The SDK's own setting applies to the whole process.
    """

    def __init__(self, timeout_in_seconds: float) -> None:
        self._timeout_in_seconds = timeout_in_seconds

    def intercept_unary_unary(
        self,
        continuation: Callable[[grpc.ClientCallDetails, Any], Any],
        client_call_details: grpc.ClientCallDetails,
        request: Any,
    ) -> Any:
        if client_call_details.timeout is not None:
            return continuation(client_call_details, request)
        bounded_details = _CallDetails(
            method=client_call_details.method,
            timeout=self._timeout_in_seconds,
            metadata=client_call_details.metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )
        return continuation(bounded_details, request)
