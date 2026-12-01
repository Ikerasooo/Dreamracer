"""Stop the process groups started by this package's tools.

Gazebo launches and trainer subprocesses are started in their own session
(``start_new_session=True`` / ``os.setsid``), so their PID is also their
process-group ID. Only those groups are signalled; processes are never matched
by name, so simulations of other runs or other users are left untouched.
"""
import os
import signal
import subprocess
import time
from typing import Callable, List, Optional


def group_members(pgid: int) -> List[int]:
    """Live (non-zombie) PIDs in process group `pgid` (Linux /proc)."""
    members = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/stat') as f:
                stat = f.read()
        except OSError:
            continue
        # The command name may contain spaces and parentheses: parse after the last ')'.
        fields = stat[stat.rfind(')') + 2:].split()
        if len(fields) > 2 and int(fields[2]) == pgid and fields[0] != 'Z':
            members.append(int(entry))
    return members


def terminate_group(proc: Optional[subprocess.Popen], sigint_timeout: float = 15.0,
                    sigterm_timeout: float = 10.0, sigkill_timeout: float = 5.0) -> None:
    """Stop the process group led by `proc`: SIGINT, then SIGTERM, then SIGKILL.

    `proc` must have been started in its own session. Each signal is sent only
    while live members remain, so the call is safe to repeat and harmless after
    the group has exited. The leader is reaped at the end; until then its PID
    (and therefore the group ID) cannot be reused by another process.
    """
    if proc is None:
        return
    pgid = proc.pid
    for sig, timeout in ((signal.SIGINT, sigint_timeout),
                         (signal.SIGTERM, sigterm_timeout),
                         (signal.SIGKILL, sigkill_timeout)):
        if not group_members(pgid):
            break
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            break
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and group_members(pgid):
            time.sleep(0.2)
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass


def warn_if_simulators_running(log: Callable[[str], None] = print) -> None:
    """Warn, without stopping them, about Gazebo instances already run by this user."""
    result = subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', 'gz sim'],
                            capture_output=True, text=True)
    pids = result.stdout.split()
    if pids:
        log(f"Gazebo is already running (PIDs {' '.join(pids)}); it will not be stopped. "
            "Concurrent simulations share topics and services unless they use "
            "different GZ_PARTITION / ROS_DOMAIN_ID values.")
