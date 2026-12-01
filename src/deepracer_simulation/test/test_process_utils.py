"""Tests for process_utils (process-group termination). Linux only, no Gazebo needed.

Run with: python -m pytest src/deepracer_simulation/test/test_process_utils.py
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deepracer_simulation'))

from process_utils import group_members, terminate_group  # noqa: E402


def _spawn_group(script):
    proc = subprocess.Popen(['bash', '-c', script], start_new_session=True)
    time.sleep(0.3)
    return proc


@pytest.fixture
def decoy():
    """Unrelated process whose command line matches the old pkill patterns."""
    p = subprocess.Popen(['bash', '-c', 'exec -a "gz sim -s decoy" sleep 120'],
                         start_new_session=True)
    yield p
    p.kill()
    p.wait()


def test_group_members_lists_children(decoy):
    proc = _spawn_group('sleep 60 & sleep 60 & wait')
    try:
        assert len(group_members(proc.pid)) == 3            # bash + 2 children
        assert decoy.pid not in group_members(proc.pid)
    finally:
        terminate_group(proc, 2, 2, 2)


def test_sigint_is_tried_first(decoy):
    proc = _spawn_group('exec sleep 60')                    # default SIGINT action: exit
    t0 = time.monotonic()
    terminate_group(proc)
    assert group_members(proc.pid) == []
    assert time.monotonic() - t0 < 5                       # stopped by SIGINT
    assert proc.returncode == -signal.SIGINT
    assert decoy.poll() is None


def test_escalates_to_sigterm_for_background_children(decoy):
    # Background jobs of a non-interactive shell ignore SIGINT (POSIX).
    proc = _spawn_group('sleep 60 & sleep 60 & wait')
    terminate_group(proc, sigint_timeout=1, sigterm_timeout=5)
    assert group_members(proc.pid) == []
    assert decoy.poll() is None


def test_escalates_to_sigkill_when_signals_are_ignored(decoy):
    proc = _spawn_group("trap '' INT TERM; sleep 60 & wait; sleep 60")
    terminate_group(proc, sigint_timeout=0.5, sigterm_timeout=0.5, sigkill_timeout=2)
    assert group_members(proc.pid) == []
    assert proc.returncode == -signal.SIGKILL
    assert decoy.poll() is None


def test_repeated_and_late_calls_are_safe():
    proc = _spawn_group('sleep 0.1')
    proc.wait()
    terminate_group(proc)        # group already gone
    terminate_group(proc)        # repeated call
    terminate_group(None)        # nothing started


def test_zombie_leader_is_not_counted():
    proc = subprocess.Popen(['true'], start_new_session=True)
    time.sleep(0.3)                                        # exited, not yet reaped
    assert group_members(proc.pid) == []
    terminate_group(proc)
    assert proc.returncode == 0


def test_children_outliving_the_leader_are_stopped():
    proc = _spawn_group('(sleep 60 &) ; exit 0')           # leader exits, child stays
    proc.wait()
    assert len(group_members(proc.pid)) == 1
    terminate_group(proc, 2, 2, 2)
    assert group_members(proc.pid) == []


@pytest.mark.skipif(os.getuid() == 0, reason='root may signal any group')
def test_never_signals_foreign_groups(decoy):
    before = decoy.pid
    terminate_group(subprocess.Popen(['true'], start_new_session=True))
    assert decoy.poll() is None and decoy.pid == before
