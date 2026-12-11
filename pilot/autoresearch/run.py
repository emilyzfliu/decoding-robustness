import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.autoresearch.cache import natural_bank, prepare_batches
from pilot.autoresearch.data import make_calibration, make_transfer
from pilot.autoresearch.evaluate import measure, read_discovery, summarize_task, validation_scores
from pilot.autoresearch.selector import POLICIES, choose_candidate, random_control, select_heads
from pilot.data import digest
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, prepare_inputs, utc_now
from pilot.storage import atomic_json, file_hash, source_identity


def calibrate(model, tokenizer, rows, run_dir):
    records = []
    for task, count in [("ioi", 0), ("lookup", 4), ("lookup", 16), ("lookup", 32)]:
        chosen = [r for r in rows if r["task"] == task and r["records"] == count]
        for condition in ["clean", "token", "shuffle"]:
            for start in range(0, len(chosen), 8):
                chunk = chosen[start:start + 8]
                scores = forward_scores(model, prepare_inputs(chunk, condition + "_ids", tokenizer, model.device), chunk)
                records.extend({"id": r["id"], "task": task, "records": count, "condition": condition,
                                **{key: value[i] for key, value in scores.items()}} for i, r in enumerate(chunk))
    atomic_json(run_dir / "calibration_records.json", records)
    summary = {}
    for task, count in [("ioi", 0), ("lookup", 4), ("lookup", 16), ("lookup", 32)]:
        summary[f"{task}-{count}"] = {}
        for condition in ["clean", "token", "shuffle"]:
            subset = [r for r in records if r["task"] == task and r["records"] == count and r["condition"] == condition]
            summary[f"{task}-{count}"][condition] = {
                "accuracy": float(np.mean([r["correct"] for r in subset])),
                "answer_probability": float(np.mean([math.exp(r["logprob"]) for r in subset])),
                "mean_logprob": float(np.mean([r["logprob"] for r in subset])),
                "count": len(subset)}
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def choose_size(calibration_summaries):
    eligible = [n for n in [4, 16, 32] if all(s[f"lookup-{n}"]["clean"]["accuracy"] >= .75
                                             for s in calibration_summaries)]
    if not eligible:
        raise ValueError("No registry size passes the predeclared clean-accuracy gate on both models")
    return max(eligible)


def transfer(model, tokenizer, rows, run_dir):
    adapter, tasks = HeadAdapter(model), {}
    for task in ["ioi", "lookup"]:
        directory = run_dir / task
        directory.mkdir(exist_ok=True)
        discovery = [r for r in rows if r["task"] == task and r["split"] == "discovery"]
        batches = {kind: prepare_batches(model, adapter, tokenizer, discovery, kind) for kind in ["clean", "token"]}
        banks = {kind: natural_bank(chunks, adapter.n_layers) for kind, chunks in batches.items()}
        heads = {f"l{l:02d}_h{h:02d}": [(l, h)] for l in range(adapter.n_layers) for h in range(adapter.n_heads)}
        measure(model, adapter, batches, banks, discovery, heads, directory / "discovery", ["resample"])
        ranking = read_discovery(directory / "discovery")
        headsets = {name: select_heads(ranking, name) for name in POLICIES}
        headsets["layer_random"] = random_control(ranking, headsets["clean"])
        atomic_json(directory / "discovery_ranking.json", ranking)
        del batches
        validation = [r for r in rows if r["task"] == task and r["split"] == "validation"]
        batches = {kind: prepare_batches(model, adapter, tokenizer, validation, kind) for kind in ["clean", "token"]}
        measure(model, adapter, batches, banks, discovery, headsets, directory / "validation", ["resample", "zero"])
        scores = validation_scores(directory / "validation", POLICIES)
        winner, reason = choose_candidate(scores)
        selection = {"headsets": headsets, "validation": scores, "winner": winner, "reason": reason,
                     "frozen_before_test": True}
        atomic_json(directory / "selection.json", selection)
        log = "policy\tclean_cost\ttoken_cost\tstatus\n"
        for name in POLICIES:
            log += f"{name}\t{scores[name]['clean_cost']:.9f}\t{scores[name]['token_cost']:.9f}\t{'keep' if name == winner else 'discard'}\n"
        (directory / "results.tsv").write_text(log, encoding="utf-8")
        del batches
        donor_batches = prepare_batches(model, adapter, tokenizer, discovery, "shuffle")
        banks["shuffle"] = natural_bank(donor_batches, adapter.n_layers)
        del donor_batches
        test = [r for r in rows if r["task"] == task and r["split"] in {"test", "replication"}]
        batches = {kind: prepare_batches(model, adapter, tokenizer, test, kind) for kind in ["clean", "token", "shuffle"]}
        measure(model, adapter, batches, banks, discovery, headsets, directory / "test", ["resample", "zero"])
        tasks[task] = summarize_task(directory, selection)
        del batches, banks
        print(f"TASK COMPLETE: {task}; validation choice={winner}", flush=True)
    numerical = max(json.loads(p.read_text())["maximum_control_error"]
                    for task in ["ioi", "lookup"] for stage in ["discovery", "validation", "test"]
                    for p in (run_dir / task / stage).glob("*.json"))
    atomic_json(run_dir / "summary.json", {"exploratory": True, "tasks": tasks,
                 "maximum_control_error": numerical, "numerical_interpretation_floor": 10 * numerical,
                 "limitations": ["Three declared selection rules; a bounded autoresearch adaptation, not upstream language-model training.",
                    "Resample donors are fixed and drawn only from discovery; donor uncertainty is not bootstrapped.",
                    "32 discovery and 32 validation prompts per task; two final draws of 64 prompts each.",
                    "Intervals resample source-order pairs and are unadjusted for multiple comparisons.",
                    "A transfer gap may reflect changed computation, ablation artifacts or sampling error.",
                    "Registry size is calibrated on both models; final tests are not used to choose task difficulty or policies.",
                    "All perturbations affect irrelevant prefix text; more naturalistic changes remain untested."]})


def execute(args, workspace, run_dir):
    repo = Path(__file__).resolve().parents[2]
    upstream = json.loads((repo / "pilot/autoresearch/upstream.json").read_text())
    clone = workspace / "tools/autoresearch-upstream"
    actual = subprocess.check_output(["git", "-C", str(clone), "rev-parse", "HEAD"], text=True).strip()
    if actual != upstream["commit"]:
        raise ValueError("Run fetch_autoresearch.sh first; upstream revision differs")
    if subprocess.check_output(["git", "-C", str(clone), "status", "--porcelain"], text=True).strip():
        raise ValueError("Upstream checkout must remain unchanged")
    reference_ids = [f"{args.model}-{suffix}-001" for suffix in ["pilot", "functional", "factorization"]]
    paths, previous = [], []
    for name in reference_ids:
        reference = workspace / "runs" / name
        paths.extend([reference / "manifest.json", reference / "dataset.json"])
        previous.extend(json.loads((reference / "dataset.json").read_text()))
    prior = json.loads((workspace / "runs" / reference_ids[-1] / "manifest.json").read_text())["config"]
    size = None
    if args.phase == "transfer":
        if not args.calibration_runs or len(args.calibration_runs) != 2:
            raise ValueError("Transfer requires both model calibration runs")
        calibration_summaries, models = [], set()
        for name in args.calibration_runs:
            reference = workspace / "runs" / name
            if json.loads((reference / "status.json").read_text())["status"] != "complete":
                raise ValueError("Calibration run is incomplete")
            config = json.loads((reference / "manifest.json").read_text())["config"]
            if config["phase"] != "calibration":
                raise ValueError("Reference is not a calibration run")
            models.add(config["model_key"])
            paths.extend([reference / "manifest.json", reference / "summary.json"])
            calibration_summaries.append(json.loads((reference / "summary.json").read_text()))
            if config["model_key"] == args.model:
                paths.append(reference / "dataset.json")
                previous.extend(json.loads((reference / "dataset.json").read_text()))
        if models != {"qwen15", "qwen7"}:
            raise ValueError("Need one calibration for each model")
        size = choose_size(calibration_summaries)
    reference_hashes = {str(p.relative_to(workspace / "runs")): file_hash(p) for p in paths}
    config = {"protocol": "autoresearch-causal-transfer-v1", "phase": args.phase,
              "model_key": args.model, "model": prior["model"], "revision": prior["revision"],
              "dtype": "float32", "tf32": False, "batch_size": 8, "registry_records": size,
              "noise_fraction": .3, "selected_heads": 3, "policies": list(POLICIES),
              "max_seconds": args.max_seconds, "calibration_runs": args.calibration_runs,
              "upstream": upstream,
              "protocol_sha256": file_hash(repo / "pilot/autoresearch/program.md"),
              "upstream_spec_sha256": file_hash(repo / "pilot/autoresearch/upstream.json")}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
    rows = make_calibration(tokenizer, previous) if args.phase == "calibration" else make_transfer(tokenizer, previous, size)
    identity = source_identity(repo)
    upstream_files = {name: subprocess.check_output(["git", "-C", str(clone), "show", actual + ":" + name])
                      for name in ["README.md", "program.md", "pyproject.toml"]}
    manifest = {**identity, "config": config, "dataset_sha256": digest(rows), "reference_hashes": reference_hashes,
                "upstream_hashes": {name: hashlib.sha256(value).hexdigest() for name, value in upstream_files.items()},
                "created_utc": utc_now()}
    path = run_dir / "manifest.json"
    if path.exists():
        if not args.resume:
            raise ValueError("Run exists; use --resume")
        old = json.loads(path.read_text())
        for key in ["config", "dataset_sha256", "reference_hashes", "source_hashes", "upstream_hashes"]:
            if old[key] != manifest[key]:
                raise ValueError(f"Resume rejected: {key} differs")
        if digest(json.loads((run_dir / "dataset.json").read_text())) != old["dataset_sha256"]:
            raise ValueError("Saved dataset changed")
    else:
        if args.resume:
            raise ValueError("No run to resume")
        atomic_json(path, manifest)
        atomic_json(run_dir / "dataset.json", rows)
        for relative in identity["source_hashes"]:
            target = run_dir / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, target)
        for relative in reference_hashes:
            target = run_dir / "reference" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workspace / "runs" / relative, target)
        shutil.copy2(repo / "pilot/autoresearch/program.md", run_dir / "protocol.md")
        shutil.copy2(repo / "pilot/autoresearch/upstream.json", run_dir / "upstream.json")
        for name, value in upstream_files.items():
            target = run_dir / "upstream" / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(value)
    elapsed = sum(json.loads(p.read_text())["elapsed_seconds"] for p in run_dir.glob("attempt-*.json"))
    remaining = args.max_seconds - elapsed
    if remaining <= 0:
        raise ValueError("Run exhausted its cumulative time budget")
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    torch.manual_seed(60)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    attempt = {"started_utc": utc_now(), "hostname": socket.gethostname(), "pid": os.getpid(),
               "gpu": torch.cuda.get_device_name(), "git_commit": identity["git_commit"],
               "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    attempt_path = run_dir / f"attempt-{time.time_ns()}.json"
    marker = run_dir / "RUNNING"
    atomic_json(marker, {"pid": os.getpid(), "hostname": socket.gethostname()})
    started = time.monotonic()
    def timeout(signum, frame):
        raise TimeoutError("Cumulative run-time budget reached")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                torch_dtype=torch.float32, attn_implementation="eager", trust_remote_code=False,
                use_safetensors=True, low_cpu_mem_usage=True).to("cuda").eval().requires_grad_(False)
        if args.phase == "calibration":
            calibrate(model, tokenizer, rows, run_dir)
        else:
            transfer(model, tokenizer, rows, run_dir)
        attempt["status"] = "complete"
        print(f"COMPLETE: {run_dir}", flush=True)
    except BaseException as error:
        attempt.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        attempt.update(elapsed_seconds=time.monotonic()-started, ended_utc=utc_now(),
                       peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        atomic_json(attempt_path, attempt)
        atomic_json(run_dir / "status.json", attempt)
        marker.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen15", "qwen7"], required=True)
    parser.add_argument("--phase", choices=["calibration", "transfer"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--calibration-runs", nargs=2)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_seconds <= 0 or any(not re.fullmatch(r"[A-Za-z0-9_-]+", value)
                                  for value in [args.run_id, *(args.calibration_runs or [])]):
        parser.error("Use a positive time budget and simple run names")
    workspace = Path(os.environ["DR_WORKSPACE"])
    if shutil.disk_usage(workspace).free < 40e9:
        raise RuntimeError("Insufficient free disk space")
    run_dir = workspace / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    def stop(signum, frame):
        raise KeyboardInterrupt("Stop requested")
    signal.signal(signal.SIGTERM, stop)
    with (run_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, workspace, run_dir)


if __name__ == "__main__":
    main()
