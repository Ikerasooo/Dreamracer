"""Exit-code regression tests for the lifelong training supervisor.

No Gazebo, GPU or training needed: the simulator helpers are replaced by stubs and
the trainer is a small stub script. Run with:
    python -m pytest src/deepracer_simulation/test/test_exit_codes.py
"""
import importlib.util
import os
import signal
import sys
import textwrap
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / 'deepracer_simulation'
sys.path.insert(0, str(PKG))

STUB_TRAINER = textwrap.dedent('''
    import os, signal, sys, time
    mode = os.environ["STUB_MODE"]
    print("EPISODE #1 FINISHED - crash", flush=True)
    print("[Checkpoint] Saved at step 5", flush=True)
    if mode.startswith("rc"):
        sys.exit(int(mode[2:]))
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "gazebo_restart":
        signal.signal(signal.SIGINT, lambda *a: sys.exit(0))   # trainer saves and exits 0
        print("[Lifelong] GAZEBO_RESTART_NEEDED", flush=True)
        time.sleep(30)
    if mode == "ctrl_c":
        signal.signal(signal.SIGINT, lambda *a: sys.exit(130))
        os.kill(os.getppid(), signal.SIGINT)                      # user presses Ctrl+C
        time.sleep(30)
''')


class _DoneProc:
    pid = -1

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def lt(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('lifelong_training_under_test',
                                                  PKG / 'lifelong_training.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stub = tmp_path / 'stub_trainer.py'
    stub.write_text(STUB_TRAINER)
    monkeypatch.setattr(mod, 'TRAIN_SCRIPT', stub)
    monkeypatch.setattr(mod, 'SRC_PKG', tmp_path)
    monkeypatch.setattr(mod, 'WS_DIR', tmp_path)
    (tmp_path / 'deepracer_simulation').mkdir()
    monkeypatch.setattr(mod, 'warn_if_simulators_running', lambda log=print: None)
    monkeypatch.setattr(mod, 'generate_track', lambda seed=None, style=None: 1)
    monkeypatch.setattr(mod, 'colcon_build', lambda: True)
    monkeypatch.setattr(mod, 'launch_gazebo', lambda gui=False: _DoneProc())
    monkeypatch.setattr(mod, 'restart_gazebo', lambda proc, gui=False: _DoneProc())
    monkeypatch.setattr(mod, 'SIGINT_GRACE_PERIOD', 20)
    monkeypatch.setattr(sys, 'argv', ['lifelong_training.py', '--logdir',
                                      str(tmp_path / 'run'), '--steps', '10'])
    old_handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield mod
    for s, h in old_handlers.items():
        signal.signal(s, h)


@pytest.mark.parametrize('mode, expected', [
    ('rc0', 0),          # training reached its step target
    ('rc1', 1),          # trainer failed (exception)
    ('rc130', 130),      # trainer interrupted
    ('sigkill', 137),    # trainer killed by a signal (128 + 9)
])
def test_trainer_exit_code_is_propagated(lt, monkeypatch, mode, expected):
    monkeypatch.setenv('STUB_MODE', mode)
    assert lt.main() == expected


def test_initial_track_failure(lt, monkeypatch):
    monkeypatch.setattr(lt, 'generate_track', lambda seed=None, style=None: None)
    assert lt.main() == 1


def test_unexpected_exception(lt, monkeypatch):
    def boom(gui=False):
        raise RuntimeError('launch failed')
    monkeypatch.setattr(lt, 'launch_gazebo', boom)
    assert lt.main() == 1


def test_gazebo_restart_failure_is_a_failure(lt, monkeypatch):
    monkeypatch.setenv('STUB_MODE', 'gazebo_restart')
    monkeypatch.setattr(lt, 'restart_gazebo', lambda proc, gui=False: None)
    assert lt.main() == 1   # trainer itself exits 0 after the SIGINT


def test_ctrl_c_is_not_success(lt, monkeypatch):
    monkeypatch.setenv('STUB_MODE', 'ctrl_c')
    assert lt.main() == 130


def test_cleanup_stops_only_own_process_groups(lt, monkeypatch):
    """The supervisor stops the trainer and Gazebo groups it started, nothing else."""
    import subprocess
    import time
    from process_utils import group_members, terminate_group
    decoy = subprocess.Popen(['bash', '-c', 'exec -a "gz sim decoy" sleep 120'],
                             start_new_session=True)
    fake_gz = subprocess.Popen(['bash', '-c', 'sleep 120 & sleep 120'],
                               start_new_session=True)
    monkeypatch.setattr(lt, 'launch_gazebo', lambda gui=False: fake_gz)
    monkeypatch.setenv('STUB_MODE', 'rc0')
    try:
        time.sleep(0.3)
        assert len(group_members(fake_gz.pid)) >= 2
        assert lt.main() == 0
        assert group_members(fake_gz.pid) == []          # own Gazebo group stopped
        assert decoy.poll() is None                      # unrelated "gz sim" survives
    finally:
        terminate_group(fake_gz, 1, 1, 1)
        decoy.kill()
        decoy.wait()
