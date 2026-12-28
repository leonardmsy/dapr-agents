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

"""Unit tests for ``DockerCodeExecutor``, with a fake Docker client."""

import asyncio
import subprocess
import threading
from pathlib import Path
from typing import Callable, List, Optional, Union
from unittest.mock import MagicMock

import pytest
from docker.models.containers import ExecResult

from dapr_agents.executors.docker import DockerCodeExecutor
from dapr_agents.types.executor import (
    CodeSnippet,
    ExecutionRequest,
    ExecutionResult,
)

RENDEZVOUS_TIMEOUT = 5


@pytest.fixture
def container(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(
        "dapr_agents.executors.docker.DockerClient.from_env", lambda: client
    )
    return client.containers.get.return_value


@pytest.fixture
def executor(container: MagicMock, tmp_path: Path) -> DockerCodeExecutor:
    return DockerCodeExecutor(host_workspace=str(tmp_path))


def request_for(code: str, language: str = "python") -> ExecutionRequest:
    return ExecutionRequest(snippets=[CodeSnippet(language=language, code=code)])


def script_named_in(cmd: str, workspace: Path) -> Path:
    return workspace / Path(cmd.split()[-1]).name


def echo_script(workspace: Path) -> Callable[[str], ExecResult]:
    """Stands in for ``exec_run``: the output is the script's own source."""

    def exec_run(cmd: str, workdir: Optional[str] = None) -> ExecResult:
        return ExecResult(0, script_named_in(cmd, workspace).read_bytes())

    return exec_run


class TestExecute:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("language", ["python", "sh"])
    async def test_concurrent_calls_run_their_own_code(
        self,
        executor: DockerCodeExecutor,
        container: MagicMock,
        tmp_path: Path,
        language: str,
    ) -> None:
        both_scripts_written = threading.Barrier(2, timeout=RENDEZVOUS_TIMEOUT)
        run_script = echo_script(tmp_path)

        def exec_run(cmd: str, workdir: Optional[str] = None) -> ExecResult:
            both_scripts_written.wait()
            return run_script(cmd)

        container.exec_run.side_effect = exec_run

        results: List[List[ExecutionResult]] = await asyncio.gather(
            executor.execute(request_for("first", language)),
            executor.execute(request_for("second", language)),
        )

        assert [result.output for [result] in results] == ["first", "second"]

    @pytest.mark.asyncio
    async def test_script_is_removed_after_the_run(
        self, executor: DockerCodeExecutor, container: MagicMock, tmp_path: Path
    ) -> None:
        container.exec_run.side_effect = echo_script(tmp_path)

        [result] = await executor.execute(request_for("print(1)"))

        assert result.output == "print(1)"
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_script_is_removed_when_docker_fails(
        self, executor: DockerCodeExecutor, container: MagicMock, tmp_path: Path
    ) -> None:
        container.exec_run.side_effect = RuntimeError("Docker is gone")

        [result] = await executor.execute(request_for("print(1)"))

        assert result.output == "Docker is gone"
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_result_is_kept_when_the_script_cannot_be_removed(
        self, executor: DockerCodeExecutor, container: MagicMock, tmp_path: Path
    ) -> None:
        def exec_run(cmd: str, workdir: Optional[str] = None) -> ExecResult:
            script = script_named_in(cmd, tmp_path)
            script.unlink()
            script.mkdir()  # unlink() refuses to remove a directory
            return ExecResult(0, b"done")

        container.exec_run.side_effect = exec_run

        [result] = await executor.execute(request_for("print(1)"))

        assert result.output == "done"


class TestAutoCleanup:
    @staticmethod
    def executor_with(access_mode: str, workspace: Path) -> DockerCodeExecutor:
        return DockerCodeExecutor(
            host_workspace=str(workspace),
            auto_cleanup=True,
            volume_access_mode=access_mode,
        )

    @staticmethod
    def container_shell(workspace: Path) -> Callable[..., ExecResult]:
        """Stands in for ``exec_run``: a script leaves a file and echoes its source."""

        def exec_run(
            cmd: Union[str, List[str]], workdir: Optional[str] = None
        ) -> ExecResult:
            if isinstance(cmd, str):
                (workspace / Path(workdir or "").name / "made-by-snippet").touch()
                return ExecResult(0, script_named_in(cmd, workspace).read_bytes())
            *command, directory = cmd
            subprocess.run([*command, workspace / Path(directory).name], check=True)
            return ExecResult(0, b"")

        return exec_run

    @pytest.mark.asyncio
    async def test_deletes_the_files_of_the_call_and_nothing_else(
        self, container: MagicMock, tmp_path: Path
    ) -> None:
        (tmp_path / "mine.txt").write_text("keep")
        container.exec_run.side_effect = self.container_shell(tmp_path)
        executor = self.executor_with("rw", tmp_path)

        [first] = await executor.execute(request_for("first"))
        [second] = await executor.execute(request_for("second"))

        assert [first.output, second.output] == ["first", "second"]
        assert [path.name for path in tmp_path.iterdir()] == ["mine.txt"]

    @pytest.mark.asyncio
    async def test_read_only_calls_run_in_the_workspace_itself(
        self, container: MagicMock, tmp_path: Path
    ) -> None:
        (tmp_path / "mine.txt").write_text("keep")
        container.exec_run.side_effect = echo_script(tmp_path)

        [result] = await self.executor_with("ro", tmp_path).execute(request_for("hi"))

        assert result.output == "hi"
        assert container.exec_run.call_args.kwargs["workdir"] is None
        assert [path.name for path in tmp_path.iterdir()] == ["mine.txt"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [RuntimeError("Docker is gone"), None])
    async def test_result_is_kept_when_the_files_cannot_be_removed(
        self,
        failure: Optional[Exception],
        container: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        shell = self.container_shell(tmp_path)

        def exec_run(
            cmd: Union[str, List[str]], workdir: Optional[str] = None
        ) -> ExecResult:
            if cmd[0] != "rm":
                return shell(cmd, workdir)
            if failure:
                raise failure
            return ExecResult(1, b"Device or resource busy")

        container.exec_run.side_effect = exec_run

        [result] = await self.executor_with("rw", tmp_path).execute(request_for("hi"))

        assert result.output == "hi"
        assert "Failed to remove run directory" in caplog.text

    @pytest.mark.asyncio
    async def test_reports_a_run_directory_that_cannot_be_created(
        self, container: MagicMock, tmp_path: Path
    ) -> None:
        container.exec_run.return_value = ExecResult(1, b"Read-only file system")

        [result] = await self.executor_with("rw", tmp_path).execute(request_for("hi"))

        assert result.status == "error"
        assert "Read-only file system" in result.output
