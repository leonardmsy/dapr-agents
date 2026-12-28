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

from dapr_agents.types.executor import CodeSnippet, ExecutionRequest, ExecutionResult
from typing import List, Any, Iterator, Optional, Union, Literal, TypedDict
from dapr_agents.executors.base import CodeExecutorBase
from contextlib import contextmanager
from pathlib import Path
from pydantic import Field
import tempfile
import logging
import asyncio
import uuid
import ast
import os

try:
    from docker import DockerClient
    from docker.models.containers import Container
    from docker.errors import DockerException, NotFound, APIError
except ImportError as e:
    raise ImportError("Install 'docker' package with 'pip install docker'.") from e

logger = logging.getLogger(__name__)


class _RestartPolicy(TypedDict, total=False):
    Name: Literal["on-failure", "always"]
    MaximumRetryCount: int


class DockerCodeExecutor(CodeExecutorBase):
    """Executes code securely inside a persistent Docker container with dynamic volume updates."""

    image: str = Field("python:3.9", description="Docker image used for execution.")
    container_name: str = Field(
        "dapr_agents_code_executor", description="Name of the Docker container."
    )
    disable_network_access: bool = Field(
        default=True, description="Disable network access inside the container."
    )
    execution_timeout: int = Field(
        default=60, description="Max execution time (seconds)."
    )
    execution_mode: str = Field(
        "detached", description="Execution mode: 'interactive' or 'detached'."
    )
    restart_policy: Optional[Literal["on-failure", "always"]] = Field(
        default=None,
        description="Container restart policy: 'on-failure', 'always'. Defaults to None.",
    )
    max_memory: str = Field("500m", description="Max memory for execution.")
    cpu_quota: int = Field(50000, description="CPU quota limit.")
    runtime: Optional[str] = Field(
        default=None, description="Container runtime (e.g., 'nvidia')."
    )
    auto_remove: bool = Field(
        default=False, description="Keep container running to reuse it."
    )
    auto_cleanup: bool = Field(
        default=False,
        description=(
            "With 'rw' access, run each call in a new directory inside the workspace "
            "and delete that directory afterwards. Snippets reach the other workspace "
            "files as /workspace/<name>."
        ),
    )
    volume_access_mode: Literal["ro", "rw"] = Field(
        default="ro", description="Access mode for the workspace volume."
    )
    host_workspace: Optional[str] = Field(
        default=None,
        description="Custom workspace on host. If None, defaults to system temp dir.",
    )

    docker_client: Optional[Any] = Field(
        default=None, init=False, description="Docker client instance."
    )
    execution_container: Optional[Any] = Field(
        default=None, init=False, description="Persistent Docker container."
    )
    container_workspace: str = Field(
        default="/workspace", init=False, description="Mounted workspace in container."
    )

    @property
    def resolved_host_workspace(self) -> str:
        return self.host_workspace or os.path.join(
            tempfile.gettempdir(), "dapr_agents_executor_workspace"
        )

    @property
    def client(self) -> DockerClient:
        if self.docker_client is None:
            raise RuntimeError("Docker client not initialized")
        return self.docker_client

    @property
    def container(self) -> Container:
        if self.execution_container is None:
            raise RuntimeError("Execution container not initialized")
        return self.execution_container

    def model_post_init(self, __context: Any) -> None:
        """Initializes the Docker client and ensures a reusable execution container is ready."""
        try:
            self.docker_client: DockerClient = DockerClient.from_env()
        except DockerException as e:
            raise RuntimeError("Docker not running or unreachable.") from e

        # Ensure the directory exists
        os.makedirs(self.resolved_host_workspace, exist_ok=True)

        # Log the workspace path for visibility
        logger.info(f"Using host workspace: {self.resolved_host_workspace}")

        self.ensure_container()

        super().model_post_init(__context)

    def ensure_container(self) -> None:
        """Ensures that the execution container exists. If not, it creates and starts one."""

        try:
            self.execution_container = self.client.containers.get(self.container_name)
            logger.info(f"Reusing existing container: {self.container_name}")
        except NotFound:
            logger.info(f"Creating a new container: {self.container_name}")
            self.create_container()
            self.container.start()
            logger.info(f"Started container: {self.container_name}")

    def create_container(self) -> None:
        """Creates a reusable Docker container."""

        try:
            if self.restart_policy:
                restart_policy: _RestartPolicy = {"Name": self.restart_policy}
            self.execution_container = self.client.containers.create(
                self.image,
                name=self.container_name,
                command="/bin/sh -c 'while true; do sleep 30; done'",
                detach=True,
                stdin_open=True,
                tty=(self.execution_mode == "interactive"),
                auto_remove=self.auto_remove,
                network_disabled=self.disable_network_access,
                mem_limit=self.max_memory,
                cpu_quota=self.cpu_quota,
                security_opt=["no-new-privileges"],
                restart_policy=restart_policy if self.restart_policy else None,
                runtime=self.runtime,
                working_dir=self.container_workspace,
                volumes={
                    self.resolved_host_workspace: {
                        "bind": self.container_workspace,
                        "mode": self.volume_access_mode,
                    }
                },
            )
        except (DockerException, APIError) as e:
            logger.error(f"Failed to create the execution container: {str(e)}")
            raise RuntimeError(
                f"Failed to create the execution container: {str(e)}"
            ) from e

    async def execute(
        self, request: Union[ExecutionRequest, dict]
    ) -> List[ExecutionResult]:
        """
        Executes code inside the persistent Docker container.
        The code is written to a shared volume instead of stopping & starting the container.

        Args:
            request (Union[ExecutionRequest, dict]): The execution request containing code snippets.

        Returns:
            List[ExecutionResult]: A list of execution results.
        """
        if isinstance(request, dict):
            request = ExecutionRequest(**request)

        self.validate_snippets(request.snippets)
        results = []
        run_directory: Optional[str] = None

        try:
            if self.auto_cleanup and self.volume_access_mode == "rw":
                run_directory = await self._create_run_directory()

            for snippet in request.snippets:
                if snippet.language == "python":
                    required_packages = self._extract_imports(snippet.code)
                    if required_packages:
                        logger.info(
                            f"Installing missing dependencies: {required_packages}"
                        )
                        await self._install_missing_packages(required_packages)

                interpreter = "python3" if snippet.language == "python" else "sh"
                with self._script_file(snippet) as script_path:
                    cmd = (
                        f"timeout {self.execution_timeout} {interpreter} {script_path}"
                    )
                    exec_result = await asyncio.to_thread(
                        self.container.exec_run, cmd, workdir=run_directory
                    )

                exit_code = exec_result.exit_code
                output = exec_result.output
                assert isinstance(output, bytes)
                logs = output.decode("utf-8", errors="ignore").strip()
                status = "success" if exit_code == 0 else "error"

                results.append(
                    ExecutionResult(status=status, output=logs, exit_code=exit_code)
                )

        except Exception as e:
            logs = self.get_container_logs()
            logger.error(f"Execution error: {str(e)}\nContainer logs:\n{logs}")
            results.append(ExecutionResult(status="error", output=str(e), exit_code=1))

        finally:
            if run_directory:
                await self._remove_run_directory(run_directory)

            if self.auto_remove:
                self.container.stop()
                logger.info(f"Container {self.container.id} stopped.")

        return results

    async def _create_run_directory(self) -> str:
        """
        Creates the directory in the workspace where the snippets of one call run.

        The workspace itself can't be deleted after a call: it may hold the user's
        files and the scripts of other calls, and the container has it mounted.

        The container creates and deletes the directory, never the host: a snippet
        can replace it with a link to anywhere, and its files belong to the
        container's user.

        Returns:
            str: The path of the directory inside the container.

        Raises:
            RuntimeError: If the container can't create the directory.
        """
        run_directory = f"{self.container_workspace}/run-{uuid.uuid4().hex}"
        result = await asyncio.to_thread(
            self.container.exec_run, ["mkdir", run_directory]
        )
        if result.exit_code != 0:
            raise RuntimeError(f"Failed to create run directory: {result.output!r}")
        return run_directory

    async def _remove_run_directory(self, run_directory: str) -> None:
        """Deletes the files of one call, keeping its results if that fails."""
        try:
            result = await asyncio.to_thread(
                self.container.exec_run, ["rm", "-rf", run_directory]
            )
            if result.exit_code != 0:
                raise RuntimeError(result.output)
        except Exception as e:
            logger.warning(f"Failed to remove run directory {run_directory}: {e}")

    @contextmanager
    def _script_file(self, snippet: CodeSnippet) -> Iterator[str]:
        """
        Keeps the snippet in a script file in the workspace while the context is open.

        Concurrent calls can share the workspace, even from other executors or
        processes, so each script gets a unique name.

        Args:
            snippet (CodeSnippet): The snippet to write.

        Yields:
            str: The path of the script inside the container.
        """
        filename = f"script-{uuid.uuid4().hex}.{snippet.language}"
        host_path = Path(self.resolved_host_workspace, filename)
        try:
            host_path.write_text(snippet.code, encoding="utf-8")
            yield f"{self.container_workspace}/{filename}"
        finally:
            # A leftover script must not cost the caller the result of the run.
            try:
                host_path.unlink(missing_ok=True)
            except OSError as e:
                logger.warning(f"Failed to remove script {host_path}: {e}")

    def _extract_imports(self, code: str) -> List[str]:
        """
        Parses a Python script and extracts the top-level imported modules.

        Args:
            code (str): The Python code to analyze.

        Returns:
            List[str]: A list of unique top-level module names imported in the script.

        Raises:
            SyntaxError: If the provided code is not valid Python, an error is logged,
                        and an empty list is returned.
        """
        try:
            parsed_code = ast.parse(code)
        except SyntaxError as e:
            logger.error(f"Syntax error in code: {e}")
            return []

        modules = set()
        for node in ast.walk(parsed_code):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])

        return list(modules)

    async def _install_missing_packages(self, packages: List[str]) -> None:
        """
        Installs missing Python dependencies inside the execution container.

        Args:
            packages (List[str]): A list of package names to install.

        Raises:
            RuntimeError: If the package installation fails.
        """
        if not packages:
            return

        command = f"python3 -m pip install {' '.join(packages)}"
        result = await asyncio.to_thread(self.container.exec_run, command)

        if result.exit_code != 0:
            output = result.output
            assert isinstance(output, bytes)
            error_msg = output.decode().strip()
            logger.error(f"Dependency installation failed: {error_msg}")
            raise RuntimeError(f"Dependency installation failed: {error_msg}")

        logger.info(f"Dependencies installed: {', '.join(packages)}")

    def get_container_logs(self) -> str:
        """
        Retrieves and returns the logs from the execution container.

        Returns:
            str: The container logs as a string.

        Raises:
            Exception: If log retrieval fails, an error message is logged.
        """
        try:
            logs = self.container.logs(stdout=True, stderr=True).decode("utf-8")
            return logs
        except Exception as e:
            logger.error(f"Failed to retrieve container logs: {str(e)}")
            return ""
