import hashlib
import json
import os
from pathlib import Path
import subprocess


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity(repo):
    paths = sorted([*Path(repo, "pilot").rglob("*.py"), *Path(repo, "scripts/pilot").glob("*.sh"),
                    Path(repo, "pilot/requirements.lock")])
    hashes = {p.relative_to(repo).as_posix(): file_hash(p) for p in paths}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return {"git_commit": commit, "source_hashes": hashes}


def validate_resume(old, new):
    # Hardware may change; protocol, data, model revision and executable source may not.
    for key in ("config", "dataset_sha256", "source_hashes", "model_revision"):
        if old[key] != new[key]:
            raise ValueError(f"Cannot resume: {key} changed. Use a new run ID.")
