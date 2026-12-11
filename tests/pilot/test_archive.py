import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest


@pytest.fixture
def archive_case(tmp_path):
    root = Path(__file__).resolve().parents[2]
    workspace = tmp_path / "workspace"
    run = workspace / "runs/example"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text('{"test": true}\n')
    destination = tmp_path / "example.tar.gz"
    command = ["bash", str(root / "scripts/pilot/archive.sh"), "example", str(destination)]
    return run, destination, command, {**os.environ, "DR_WORKSPACE": str(workspace)}


def test_archive_refuses_locked_run(archive_case):
    run, destination, command, env = archive_case
    with (run / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process = subprocess.run(command, env=env, capture_output=True, text=True)
    assert process.returncode == 75
    assert not destination.exists()


def test_archive_checksum_survives_move(archive_case, tmp_path):
    run, destination, command, env = archive_case
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    moved = tmp_path / "different-server"
    moved.mkdir()
    for path in [destination, Path(str(destination) + ".sha256")]:
        shutil.move(str(path), moved / path.name)
    verified = subprocess.run(["sha256sum", "-c", destination.name + ".sha256"],
                              cwd=moved, capture_output=True, text=True)
    assert verified.returncode == 0, verified.stderr
    with tarfile.open(moved / destination.name) as archive:
        assert archive.extractfile("runs/example/manifest.json").read() == (run / "manifest.json").read_bytes()
