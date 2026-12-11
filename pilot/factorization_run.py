import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.analysis import paired_interval
from pilot.data import digest
from pilot.factorization import (effects, factorization_summary, make_factorization_dataset,
                                  prepare_factorization_batches, replacements)
from pilot.functional import pair_values
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, utc_now
from pilot.storage import atomic_json, file_hash, source_identity


def measure(model, adapter, batches, headsets, directory):
    directory.mkdir(exist_ok=True)
    expected_ids = [r["id"] for b in batches for r in b["rows"]]
    for index, (name, heads) in enumerate(headsets.items(), 1):
        path = directory / (name + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["ids"] != expected_ids or saved["heads"] != [list(h) for h in heads]:
                raise ValueError(f"Invalid completed unit: {path}")
            continue
        started, records = time.monotonic(), []
        errors = {"noisy_reconstruction_margin": 0., "both_vs_direct_margin": 0.,
                  "component_reconstruction": 0.}
        for batch in batches:
            outputs = {label: batch[label]["scores"] for label in ["clean", "noisy"]}
            for mode in ["reconstruct", "routing", "values", "both", "direct"]:
                with adapter.intervene(heads, replacements(batch, heads, mode)):
                    outputs[mode] = forward_scores(model, batch["inputs"]["noisy"], batch["rows"])
            for label in ["clean", "noisy"]:
                with adapter.intervene(heads, {}):
                    outputs["zero_" + label] = forward_scores(model, batch["inputs"][label], batch["rows"])
                errors["component_reconstruction"] = max(errors["component_reconstruction"],
                                        batch[label]["reconstruction_max_abs_error"])
            for key, a, b in [("noisy_reconstruction_margin", "reconstruct", "noisy"),
                              ("both_vs_direct_margin", "both", "direct")]:
                errors[key] = max(errors[key], max(abs(x - y) for x, y in zip(outputs[a]["margin"], outputs[b]["margin"])))
                if errors[key] > 2e-4:
                    raise AssertionError(f"Numerical control failed: {key}={errors[key]}")
            for i, row in enumerate(batch["rows"]):
                item = {key: row[key] for key in ["id", "pair_id", "split", "seed", "order", "perturbation"]}
                for label, scores in outputs.items():
                    item.update({label + "_" + key: values[i] for key, values in scores.items()})
                records.append(item)
        atomic_json(path, {"ids": expected_ids, "heads": heads, "records": records, "errors": errors})
        print(f"{directory.name}: {index}/{len(headsets)} {name} ({time.monotonic() - started:.1f}s)", flush=True)


def summarize(run_dir, headsets):
    results, raw, errors = {}, {}, {}
    for kind in ["token", "shuffle"]:
        results[kind], raw[kind] = {}, {}
        for path in sorted((run_dir / kind).glob("*.json")):
            saved = json.loads(path.read_text())
            raw[kind][path.stem] = saved["records"]
            results[kind][path.stem] = {split: factorization_summary([r for r in saved["records"] if r["split"] == split])
                                       for split in ["confirmation", "replication"]}
            for key, value in saved["errors"].items():
                errors[key] = max(errors.get(key, 0.), value)
    contrasts = {}
    for kind in raw:
        contrasts[kind] = {}
        functional = raw[kind]["group_functional"]
        for control in ["group_layer_random", "group_raw_copying"]:
            by_id = {r["id"]: r for r in raw[kind][control]}
            contrasts[kind][control] = {split: {
                key: paired_interval(pair_values([r for r in functional if r["split"] == split],
                      lambda row: effects(row)[key] - effects(by_id[row["id"]])[key]), 46, 4000)
                for key in ["routing_gain", "values_gain", "both_gain", "noise_importance"]}
                for split in ["confirmation", "replication"]}
    atomic_json(run_dir / "summary.json", {"exploratory": True, "headsets": headsets,
                 "conditions": results, "functional_minus_control": contrasts, "maximum_errors": errors,
                 "limitations": ["Synthetic IOI with irrelevant-prefix noise; no general robustness claim.",
                    "Head choices frozen from earlier functional/static tests, originally Qwen BF16.",
                    "Clean/noisy attention and values are cached from separate natural forwards.",
                    "Cross-layer groups overwrite downstream heads with cached combinations.",
                    "A/V hybrids can be off-distribution; interaction includes downstream nonlinearity.",
                    "Zero ablation is not uniquely specific evidence of normal head function.",
                    "Intervals resample paired source orders, conditional on fixed noise; no multiplicity correction.",
                    "Effects near reconstruction error and recovery fractions with small noise gaps are uninterpretable."]})


def execute(args, workspace, run_dir):
    repo = Path(__file__).resolve().parents[1]
    reference = workspace / "runs" / args.functional_run
    prior = json.loads((reference / "manifest.json").read_text())
    if json.loads((reference / "status.json").read_text())["status"] != "complete":
        raise ValueError("Functional reference must be complete")
    original_name = prior["config"]["reference_run"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", original_name):
        raise ValueError("Invalid original run name")
    original = workspace / "runs" / original_name
    selection = json.loads((reference / "selection.json").read_text())
    headsets = {"group_" + name: [tuple(h) for h in group] for name, group in selection["groups"].items()}
    headsets.update({f"l{l:02d}_h{h:02d}": [(l, h)] for l, h in selection["groups"]["functional"]})
    config = {"protocol": "attention-value-factorization-v1", "model": prior["config"]["model"],
              "revision": prior["config"]["revision"], "dtype": "float32", "tf32": False,
              "batch_size": 8, "pairs_per_draw": 64, "seeds": [46, 47],
              "noise_fraction": .3, "perturbations": ["token", "shuffle"],
              "functional_run": args.functional_run,
              "protocol_sha256": file_hash(repo / "pilot" / "FACTORIZATION.md")}
    reference_paths = [reference / name for name in ["manifest.json", "dataset.json", "selection.json"]]
    reference_paths.append(original / "dataset.json")
    reference_hashes = {str(p.relative_to(workspace / "runs")): file_hash(p) for p in reference_paths}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
    old_rows = json.loads((reference / "dataset.json").read_text()) + json.loads((original / "dataset.json").read_text())
    rows = make_factorization_dataset(tokenizer, old_rows, config["pairs_per_draw"])
    identity = source_identity(repo)
    manifest = {**identity, "config": config, "reference_hashes": reference_hashes,
                "dataset_sha256": digest(rows), "created_utc": utc_now()}
    path = run_dir / "manifest.json"
    if path.exists():
        if not args.resume:
            raise ValueError("Run exists; use --resume")
        saved = json.loads(path.read_text())
        for key in ["config", "reference_hashes", "source_hashes", "dataset_sha256"]:
            if manifest[key] != saved[key]:
                raise ValueError(f"Cannot resume: {key} changed")
        if digest(json.loads((run_dir / "dataset.json").read_text())) != saved["dataset_sha256"]:
            raise ValueError("Saved dataset changed")
    else:
        if args.resume:
            raise ValueError("Missing run")
        atomic_json(path, manifest)
        atomic_json(run_dir / "dataset.json", rows)
        for relative in identity["source_hashes"]:
            target = run_dir / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, target)
        shutil.copy2(repo / "pilot" / "FACTORIZATION.md", run_dir / "protocol.md")
        for relative in reference_hashes:
            target = run_dir / "reference" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workspace / "runs" / relative, target)
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    torch.manual_seed(46)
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
    try:
        model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                    torch_dtype=torch.float32, attn_implementation="eager", trust_remote_code=False,
                    use_safetensors=True, low_cpu_mem_usage=True).to("cuda").eval().requires_grad_(False)
        adapter = HeadAdapter(model)
        heads = sorted({h for group in headsets.values() for h in group})
        for kind in config["perturbations"]:
            batches = prepare_factorization_batches(model, adapter, tokenizer,
                       [r for r in rows if r["perturbation"] == kind], heads, config["batch_size"])
            measure(model, adapter, batches, headsets, run_dir / kind)
            del batches
        summarize(run_dir, headsets)
        attempt["status"] = "complete"
        print(f"COMPLETE: {run_dir}", flush=True)
    except BaseException as error:
        attempt.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        attempt.update(elapsed_seconds=time.monotonic() - started, ended_utc=utc_now(),
                       peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        atomic_json(attempt_path, attempt)
        atomic_json(run_dir / "status.json", attempt)
        marker.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--functional-run", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in [args.functional_run, args.run_id]):
        parser.error("Run IDs must be simple names")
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
