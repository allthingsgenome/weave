"""Bubblewrap (`bwrap`) fail-closed OS sandbox backend with private tmpfs isolation."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from weave.sandbox.base import (
    ResourceLimits,
    SandboxMountError,
    SandboxResult,
    SandboxSpec,
    SandboxUnavailableError,
    collect_python_runtime_paths,
    normalize_container_path,
    popen_sandbox_process,
    run_sandbox_process,
    sanitize_sandbox_host_env,
    validate_egress_sock_forbid_host_tmp,
    validate_env_entry,
    validate_mounts_forbid_host_tmp,
    validate_scratch_dir_forbid_host_tmp,
)
from weave.sandbox.cgroups import wrap_argv_with_cgroups

_OS_LINK_OR_DIR_PATHS: tuple[str, ...] = ("/bin", "/lib", "/lib64", "/sbin")
_OS_RO_PATHS: tuple[str, ...] = (
    "/etc/alternatives",
    "/etc/ssl/certs",
    "/etc/ca-certificates",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
)
_NET_ETC_RO_PATHS: tuple[str, ...] = (
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/nsswitch.conf",
)
_PIPE_ARGS_MAX_BYTES = 32 * 1024


@contextlib.contextmanager
def _bwrap_args_fd(args: Sequence[str]) -> Iterator[int]:
    """Provide a readable inherited FD carrying NUL-delimited `bwrap --args` tokens."""
    payload = b"\x00".join(tok.encode("utf-8") for tok in args) + b"\x00" if args else b""
    if len(payload) <= _PIPE_ARGS_MAX_BYTES:
        r_fd, w_fd = os.pipe()
        try:
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                written += os.write(w_fd, view[written:])
        finally:
            os.close(w_fd)
        try:
            yield r_fd
        finally:
            os.close(r_fd)
        return

    with tempfile.TemporaryFile(mode="w+b") as handle:
        handle.write(payload)
        handle.flush()
        fd = handle.fileno()
        os.lseek(fd, 0, os.SEEK_SET)
        yield fd


class BwrapSandbox:
    """Bubblewrap sandbox using unprivileged mount/net/pid/ipc/uts namespaces and private tmpfs."""

    def __init__(
        self,
        *,
        binary: str | None = None,
        bind_python_runtime: bool = True,
        use_cgroups: bool = True,
    ) -> None:
        self._binary = binary
        self._bind_python_runtime = bind_python_runtime
        self._use_cgroups = use_cgroups

    @property
    def name(self) -> str:
        return "bwrap"

    def _resolve_binary(self) -> str | None:
        if self._binary is not None:
            return self._binary
        return shutil.which("bwrap")

    def is_available(self) -> bool:
        return self._resolve_binary() is not None

    def _collect_python_runtime_paths(self, explicit_targets: set[str]) -> list[Path]:
        """Collect active Python/pixi runtime paths to bind `:ro` without exposing `$HOME`."""
        return collect_python_runtime_paths(explicit_targets)

    def _prepare_argv_components(
        self,
        spec: SandboxSpec,
    ) -> tuple[list[str], list[str], list[str]]:
        bwrap_bin = self._resolve_binary()
        if bwrap_bin is None:
            raise SandboxUnavailableError("bwrap binary is unavailable on PATH")

        validate_mounts_forbid_host_tmp(spec.mounts)
        if spec.scratch_dir is not None:
            validate_scratch_dir_forbid_host_tmp(spec.scratch_dir)
        norm_cwd = normalize_container_path(spec.cwd)

        prefix: list[str] = [bwrap_bin, "--unshare-all"]
        if not spec.network_none:
            prefix.append("--share-net")

        prefix.extend(
            [
                "--die-with-parent",
                "--new-session",
                "--clearenv",
                "--tmpfs",
                "/tmp",
                "--tmpfs",
                "/var/tmp",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
            ]
        )

        # Minimal read-only OS runtime paths.
        if os.path.exists("/usr"):
            prefix.extend(["--ro-bind", "/usr", "/usr"])

        for sys_path in _OS_LINK_OR_DIR_PATHS:
            if os.path.islink(sys_path):
                prefix.extend(["--symlink", os.readlink(sys_path), sys_path])
            elif os.path.exists(sys_path):
                prefix.extend(["--ro-bind", sys_path, sys_path])

        for etc_path in _OS_RO_PATHS:
            if os.path.exists(etc_path):
                prefix.extend(["--ro-bind", etc_path, etc_path])

        if not spec.network_none:
            for net_etc in _NET_ETC_RO_PATHS:
                if os.path.exists(net_etc):
                    prefix.extend(["--ro-bind", net_etc, net_etc])

        explicit_targets = {normalize_container_path(m.container_path) for m in spec.mounts}

        # Bind active Python/pixi runtime read-only without exposing $HOME or host /tmp.
        runtime_paths: list[Path] = []
        if self._bind_python_runtime:
            runtime_paths = self._collect_python_runtime_paths(explicit_targets)
            for rt_path in runtime_paths:
                rt_str = str(rt_path)
                prefix.extend(["--ro-bind", rt_str, rt_str])

        # Explicit caller mounts.
        for mount in spec.mounts:
            host_resolved = mount.host_path.expanduser().resolve(strict=False)
            target = normalize_container_path(mount.container_path)
            if mount.dev_bind:
                if not target.startswith("/dev/"):
                    raise SandboxMountError(
                        f"dev_bind mount target must reside under /dev/: {target!r}"
                    )
                flag = "--dev-bind"
            else:
                flag = "--ro-bind" if mount.read_only else "--bind"
            prefix.extend([flag, str(host_resolved), target])

        # Optional host egress proxy Unix domain socket.
        if spec.egress_sock is not None:
            resolved_sock = validate_egress_sock_forbid_host_tmp(spec.egress_sock)
            prefix.extend(
                ["--dir", "/run/weave", "--bind", str(resolved_sock), "/run/weave/egress.sock"]
            )

        prefix.extend(["--chdir", norm_cwd])

        # Clean deterministic baseline environment overridden by spec.env.
        path_entries: list[str] = []
        if self._bind_python_runtime:
            py_bin = Path(sys.prefix).resolve() / "bin"
            if py_bin.is_dir():
                path_entries.append(str(py_bin))
            for rt_path in runtime_paths:
                if rt_path.is_file():
                    parent_str = str(rt_path.parent)
                    if parent_str not in path_entries:
                        path_entries.append(parent_str)
        path_entries.extend(["/usr/local/bin", "/usr/bin", "/bin"])

        merged_env: dict[str, str] = {
            "HOME": "/tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PATH": ":".join(path_entries),
            "TMPDIR": "/tmp",
        }
        merged_env.update(spec.env)
        env_args: list[str] = []
        for key in sorted(merged_env):
            val = merged_env[key]
            validate_env_entry(key, val)
            env_args.extend(["--setenv", key, val])

        suffix: list[str] = ["--", *spec.cmd]
        return prefix, env_args, suffix

    def _assemble_argv(
        self,
        prefix: Sequence[str],
        env_tokens: Sequence[str],
        suffix: Sequence[str],
        limits: ResourceLimits | None,
    ) -> list[str]:
        argv = [*prefix, *env_tokens, *suffix]
        if self._use_cgroups and limits is not None:
            argv = wrap_argv_with_cgroups(argv, limits)
        return argv

    def build_argv(self, spec: SandboxSpec) -> list[str]:
        prefix, env_args, suffix = self._prepare_argv_components(spec)
        return self._assemble_argv(prefix, env_args, suffix, spec.limits)

    def popen(
        self,
        spec: SandboxSpec,
        *,
        stdin: int | None = subprocess.PIPE,
        stdout: int | None = subprocess.PIPE,
        stderr: int | None = subprocess.PIPE,
    ) -> subprocess.Popen[bytes]:
        if not self.is_available():
            raise SandboxUnavailableError("bwrap binary is unavailable on PATH")
        prefix, env_args, suffix = self._prepare_argv_components(spec)
        with _bwrap_args_fd(env_args) as args_fd:
            env_tokens = ["--args", str(args_fd)] if env_args else []
            argv = self._assemble_argv(prefix, env_tokens, suffix, spec.limits)
            return popen_sandbox_process(
                argv,
                env=sanitize_sandbox_host_env(),
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                pass_fds=(args_fd,) if env_args else (),
            )

    def run(
        self,
        spec: SandboxSpec,
        *,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> SandboxResult:
        if not self.is_available():
            raise SandboxUnavailableError("bwrap binary is unavailable on PATH")
        prefix, env_args, suffix = self._prepare_argv_components(spec)
        with _bwrap_args_fd(env_args) as args_fd:
            env_tokens = ["--args", str(args_fd)] if env_args else []
            argv = self._assemble_argv(prefix, env_tokens, suffix, spec.limits)
            return run_sandbox_process(
                argv,
                env=sanitize_sandbox_host_env(),
                timeout_s=timeout_s,
                stdin=stdin,
                pass_fds=(args_fd,) if env_args else (),
            )


__all__ = ["BwrapSandbox"]
