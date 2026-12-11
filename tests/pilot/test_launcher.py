import fcntl
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def isolated_launcher(tmp_path):
    root = Path(__file__).resolve().parents[2]
    workspace = tmp_path / "workspace"
    executable = workspace / "venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text('#!/bin/sh\ntouch "$DR_WORKSPACE/invoked"\n')
    executable.chmod(0o755)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    smi = binaries / "nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$*" in\n*query-gpu=uuid*) echo GPU-test ;;\n*query-compute-apps*) test -z "$FAKE_BUSY" || echo 1234 ;;\nesac\nexit 0\n')
    smi.chmod(0o755)
    locks = tmp_path / "locks"
    locks.mkdir()
    env = {**os.environ, "DR_WORKSPACE": str(workspace), "DR_GPU_LOCK_DIR": str(locks),
           "PATH": f"{binaries}:{os.environ['PATH']}", "FAKE_BUSY": ""}
    command = ["bash", str(root / "scripts/pilot/run.sh"), "--config", "unused", "--run-id", "test"]
    return workspace, locks, env, command


def test_launcher_refuses_existing_compute_job(isolated_launcher):
    workspace, _, env, command = isolated_launcher
    process = subprocess.run(command, env={**env, "FAKE_BUSY": "1"}, capture_output=True, text=True)
    assert process.returncode == 75
    assert "already has compute processes" in process.stderr
    assert not (workspace / "invoked").exists()


def test_launcher_refuses_reserved_gpu(isolated_launcher):
    workspace, locks, env, command = isolated_launcher
    with (locks / "GPU-test.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process = subprocess.run(command, env=env, capture_output=True, text=True)
    assert process.returncode == 75
    assert "reserved" in process.stderr
    assert not (workspace / "invoked").exists()


def test_launcher_releases_lock_after_exit(isolated_launcher):
    workspace, locks, env, command = isolated_launcher
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert (workspace / "invoked").exists()
    with (locks / "GPU-test.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
