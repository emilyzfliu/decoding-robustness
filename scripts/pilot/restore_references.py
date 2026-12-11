import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def restore(workspace, run_id):
    workspace = Path(workspace).resolve()
    runs = workspace / "runs"
    run = (runs / run_id).resolve()
    if run.parent != runs.resolve():
        raise ValueError("Run ID must name a direct child of the workspace runs directory")
    manifest = json.loads((run / "manifest.json").read_text())
    source = (run / "reference").resolve()
    pending = []
    for name, expected in manifest["reference_hashes"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
            raise ValueError(f"Invalid reference path: {name}")
        original, target = (source / name).resolve(), (runs / name).resolve()
        if not original.is_relative_to(source) or not target.is_relative_to(runs.resolve()):
            raise ValueError(f"Reference escapes its directory: {name}")
        data = original.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Archived reference checksum differs: {name}")
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing reference differs; nothing overwritten: {name}")
        else:
            pending.append((target, data))
    for target, data in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return {"verified": len(manifest["reference_hashes"]), "restored": len(pending)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(json.dumps(restore(args.workspace, args.run_id)))
