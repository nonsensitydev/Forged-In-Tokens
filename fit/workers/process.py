"""OS process primitives shared by legacy Studio workers and the queue."""
import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def is_pid_alive(pid: int | None) -> bool:
    """Check OS process liveness without psutil on Windows and POSIX."""
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            # ERROR_ACCESS_DENIED (5) means process exists
            return ctypes.get_last_error() == 5
        try:
            exit_code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return exit_code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            check=False,
            capture_output=True,
        )
    else:
        import signal

        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def launch(proj: Path, job_dir: Path, *args: str) -> subprocess.Popen:
    stdout_path = job_dir / "stdout.log"
    stdout_fh = stdout_path.open("ab")
    try:
        env = dict(os.environ, PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": stdout_fh,
            "stderr": subprocess.STDOUT,
            "cwd": str(proj),
            "env": env,
        }
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200) | getattr(
                subprocess, "CREATE_NO_WINDOW", 0x08000000
            )
            popen_kwargs["creationflags"] = flags
        else:
            popen_kwargs["start_new_session"] = True
            popen_kwargs["close_fds"] = True

        return subprocess.Popen(
            [sys.executable, "-m", "fit.workers.runner", *args],
            **popen_kwargs,
        )
    finally:
        stdout_fh.close()

