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
from pilot.autoresearch.evaluate import measure, read_discovery, summarize_task, validation_scores
from pilot.autoresearch.formats import (CONDITIONS, POLICIES, calibration_gate, choose_candidate,
                                      make_calibration, make_transfer, select_heads)
from pilot.autoresearch.selector import random_control
from pilot.data import digest
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, prepare_inputs, utc_now
from pilot.storage import atomic_json, file_hash, source_identity


PROTOCOL = "autoresearch-format-transfer-v1"


def calibrate(model, tokenizer, rows, run_dir):
    records, summary = [], {}
    for task, size in [("ioi", 0), ("lookup", 4), ("lookup", 16), ("lookup", 32)]:
        selected = [r for r in rows if r["task"] == task and r["records"] == size]
        summary[f"{task}-{size}"] = {}
        for kind in CONDITIONS:
            scores = []
            for start in range(0, len(selected), 8):
                chunk = selected[start:start + 8]
                values = forward_scores(model, prepare_inputs(chunk, kind + "_ids", tokenizer, model.device), chunk)
                scores.extend({"id": r["id"], "pair_id": r["pair_id"], "task": task, "records": size,
                    "condition": kind, **{key: value[i] for key, value in values.items()}} for i, r in enumerate(chunk))
            records.extend(scores)
            summary[f"{task}-{size}"][kind] = {
                "accuracy": float(np.mean([r["correct"] for r in scores])),
                "answer_probability": float(np.mean([math.exp(r["logprob"]) for r in scores])),
                "mean_logprob": float(np.mean([r["logprob"] for r in scores])), "count": len(scores)}
    atomic_json(run_dir / "calibration_records.json", records)
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def transfer(model, tokenizer, rows, run_dir):
    adapter, tasks, maximum = HeadAdapter(model), {}, 0.
    for task in sorted({r["task"] for r in rows}):
        directory = run_dir / task
        directory.mkdir(exist_ok=True)
        discovery = [r for r in rows if r["task"] == task and r["split"] == "discovery"]
        batches = {kind: prepare_batches(model, adapter, tokenizer, discovery, kind) for kind in CONDITIONS[:2]}
        banks = {kind: natural_bank(chunks, adapter.n_layers) for kind, chunks in batches.items()}
        heads = {f"l{layer:02d}_h{head:02d}": [(layer, head)]
                 for layer in range(adapter.n_layers) for head in range(adapter.n_heads)}
        measure(model, adapter, batches, banks, discovery, heads, directory / "discovery", ["resample"])
        ranking = read_discovery(directory / "discovery", CONDITIONS[:2])
        headsets = {name: select_heads(ranking, name) for name in POLICIES}
        headsets["layer_random"] = random_control(ranking, headsets["clean"])
        atomic_json(directory / "discovery_ranking.json", ranking)
        del batches
        validation = [r for r in rows if r["task"] == task and r["split"] == "validation"]
        batches = {kind: prepare_batches(model, adapter, tokenizer, validation, kind) for kind in CONDITIONS[:2]}
        measure(model, adapter, batches, banks, discovery, headsets, directory / "validation", ["resample", "zero"])
        scores = validation_scores(directory / "validation", POLICIES, CONDITIONS[:2])
        winner, reason = choose_candidate(scores)
        selection = {"headsets": headsets, "validation": scores, "winner": winner,
                     "reason": reason, "frozen_before_test": True}
        atomic_json(directory / "selection.json", selection)
        ledger = "policy\tclean_cost\tparaphrase_cost\tstatus\n"
        for name in POLICIES:
            ledger += (f"{name}\t{scores[name]['clean_cost']:.9f}\t{scores[name]['paraphrase_cost']:.9f}"
                       f"\t{'keep' if name == winner else 'discard'}\n")
        (directory / "results.tsv").write_text(ledger, encoding="utf-8")
        del batches
        donor_batches = prepare_batches(model, adapter, tokenizer, discovery, "layout")
        banks["layout"] = natural_bank(donor_batches, adapter.n_layers)
        del donor_batches
        parts = []
        for split in ["test", "replication"]:
            selected = [r for r in rows if r["task"] == task and r["split"] == split]
            for kind in CONDITIONS:
                batches = {kind: prepare_batches(model, adapter, tokenizer, selected, kind)}
                part = directory / "final" / split / kind
                measure(model, adapter, batches, banks, discovery, headsets, part, ["resample", "zero"])
                parts.append(part)
                del batches
        for name, group in headsets.items():
            pieces = [json.loads((part / (name + ".json")).read_text()) for part in parts]
            atomic_json(directory / "test" / (name + ".json"), {
                "heads": group, "methods": ["resample", "zero"],
                "ids": [value for piece in pieces for value in piece["ids"]],
                "records": [value for piece in pieces for value in piece["records"]],
                "maximum_control_error": max(piece["maximum_control_error"] for piece in pieces)})
        summary = summarize_task(directory, selection, CONDITIONS, (*POLICIES[1:], "layer_random"))
        for draws in summary["advantages_over_clean_selection"].values():
            for conditions in draws.values():
                for methods in conditions.values():
                    for values in methods.values():
                        values["variant_advantage"] = values.pop("noisy_advantage")
                        values["format_specific_advantage"] = values.pop("noise_specific_advantage")
        tasks[task] = summary
        checked = [*(directory / "discovery").glob("*.json"), *(directory / "validation").glob("*.json"),
                   *(directory / "test").glob("*.json")]
        maximum = max(maximum, *(json.loads(path.read_text())["maximum_control_error"] for path in checked))
        del banks
        print(f"TASK COMPLETE: {task}; validation choice={winner}", flush=True)
    atomic_json(run_dir / "summary.json", {"exploratory": True, "protocol": PROTOCOL, "tasks": tasks,
        "conditions": list(CONDITIONS), "maximum_control_error": maximum, "numerical_interpretation_floor": 10 * maximum,
        "limitations": ["Formats change token identities, lengths and positions together; these factors are not separated.",
            "Three-head contribution is not full-circuit faithfulness; the IOI recipient follows the conventional task assumption.",
            "One model family, one discovery draw and one fixed donor assignment; intervals condition on the selected groups.",
            "Calibration sees all formats for task eligibility; layout is held out from head and policy selection only.",
            "64 paired scenarios per final draw; bootstrap intervals are exploratory and unadjusted for multiple comparisons.",
            "Fresh scenarios exclude earlier experiments and all other splits; final outputs never determine selection."]})


def execute(args, workspace, run_dir):
    repo = Path(__file__).resolve().parents[2]
    protocol_path = repo / "pilot/autoresearch/format_program.md"
    protocol_hash = file_hash(protocol_path)
    identity = source_identity(repo)
    upstream = json.loads((repo / "pilot/autoresearch/upstream.json").read_text())
    clone = workspace / "tools/autoresearch-upstream"
    actual = subprocess.check_output(["git", "-C", str(clone), "rev-parse", "HEAD"], text=True).strip()
    if actual != upstream["commit"] or subprocess.check_output(["git", "-C", str(clone), "status", "--porcelain"], text=True).strip():
        raise ValueError("Upstream checkout must match its unchanged pinned revision")
    paths, previous = [], []
    for suffix in ["pilot", "functional", "factorization", "autoresearch-calibration", "autoresearch-transfer"]:
        reference = workspace / "runs" / f"{args.model}-{suffix}-001"
        paths.extend([reference / "manifest.json", reference / "dataset.json"])
        previous.extend(json.loads((reference / "dataset.json").read_text()))
    prior = json.loads((workspace / "runs" / f"{args.model}-autoresearch-transfer-001/manifest.json").read_text())["config"]
    eligible = None
    if args.phase == "transfer":
        if not args.calibration_runs:
            raise ValueError("Transfer requires both format calibration runs")
        summaries, models = [], set()
        for name in args.calibration_runs:
            reference = workspace / "runs" / name
            manifest = json.loads((reference / "manifest.json").read_text())
            config = manifest["config"]
            if (json.loads((reference / "status.json").read_text())["status"] != "complete"
                    or config["protocol"] != PROTOCOL or config["phase"] != "calibration"
                    or config["protocol_sha256"] != protocol_hash or manifest["source_hashes"] != identity["source_hashes"]):
                raise ValueError("Calibration must be complete and use this frozen protocol and executable source")
            models.add(config["model_key"])
            paths.extend(reference / filename for filename in ["manifest.json", "summary.json"])
            summaries.append(json.loads((reference / "summary.json").read_text()))
            if config["model_key"] == args.model:
                paths.append(reference / "dataset.json")
                previous.extend(json.loads((reference / "dataset.json").read_text()))
        if models != {"qwen15", "qwen7"}:
            raise ValueError("Need one calibration for each model")
        eligible = calibration_gate(summaries)
    config = {"protocol": PROTOCOL, "protocol_sha256": protocol_hash, "phase": args.phase,
        "model_key": args.model, "model": prior["model"], "revision": prior["revision"],
        "dtype": "float32", "tf32": False, "batch_size": 8, "conditions": list(CONDITIONS),
        "policies": list(POLICIES), "selected_heads": 3, "eligible_tasks": eligible,
        "max_seconds": args.max_seconds, "calibration_runs": args.calibration_runs, "upstream": upstream,
        "upstream_spec_sha256": file_hash(repo / "pilot/autoresearch/upstream.json")}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
    rows = make_calibration(tokenizer, previous) if args.phase == "calibration" else make_transfer(tokenizer, previous, eligible)
    upstream_files = {name: subprocess.check_output(["git", "-C", str(clone), "show", actual + ":" + name])
                      for name in ["README.md", "program.md", "pyproject.toml"]}
    references = {str(path.relative_to(workspace / "runs")): file_hash(path) for path in paths}
    manifest = {**identity, "config": config, "dataset_sha256": digest(rows), "reference_hashes": references,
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
        for relative in references:
            target = run_dir / "reference" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workspace / "runs" / relative, target)
        shutil.copy2(protocol_path, run_dir / "protocol.md")
        shutil.copy2(repo / "pilot/autoresearch/upstream.json", run_dir / "upstream.json")
        for name, value in upstream_files.items():
            target = run_dir / "upstream" / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(value)
    elapsed = sum(json.loads(path.read_text())["elapsed_seconds"] for path in run_dir.glob("attempt-*.json"))
    remaining = args.max_seconds - elapsed
    if remaining <= 0:
        raise ValueError("Run exhausted its cumulative time budget")
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    torch.manual_seed(80)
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
