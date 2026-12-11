import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.calibration import correlation
from pilot.data import digest
from pilot.functional import (functional_effect, functional_summary, make_functional_dataset,
                              pair_values, prepare_functional_batches)
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, utc_now
from pilot.storage import atomic_json, file_hash, source_identity


def measure(model, adapter, batches, cache, headsets, directory):
    directory.mkdir(exist_ok=True)
    for index, (name, heads) in enumerate(headsets.items(), 1):
        path = directory / (name + ".json")
        expected_ids = [r["id"] for b in batches for r in b["rows"]]
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["ids"] != expected_ids or saved["heads"] != [list(h) for h in heads]:
                raise ValueError(f"Invalid completed unit: {path}")
            continue
        started, records, maximum_noop_error = time.monotonic(), [], 0.0
        for batch_index, batch in enumerate(batches):
            if batch_index == 0 or batch["rows"][0]["split"] != batches[batch_index - 1]["rows"][0]["split"]:
                replacement = {(layer, head): batch["natural"][layer][:, head] for layer, head in heads}
                with adapter.intervene(heads, replacement):
                    noop = forward_scores(model, batch["inputs"], batch["rows"])
                maximum_noop_error = max(maximum_noop_error, max(abs(a - b) for a, b in zip(noop["margin"], batch["baseline"]["margin"])))
                if maximum_noop_error > 1e-5:
                    raise AssertionError(f"No-op changed output: {maximum_noop_error}")
            outputs = {}
            for prefix, indices in [("forced", batch["indices"]), ("shuffled", batch["donors"])]:
                for label in ["answer", "distractor"]:
                    replacement = {(layer, head): cache[layer][label][indices, head] for layer, head in heads}
                    with adapter.intervene(heads, replacement):
                        outputs[prefix + "_" + label] = forward_scores(model, batch["inputs"], batch["rows"])
            for i, row in enumerate(batch["rows"]):
                item = {key: row[key] for key in ["id", "pair_id", "split", "order", "seed", "donor_id"]}
                for prefix, scores in {"baseline": batch["baseline"], **outputs}.items():
                    item.update({prefix + "_" + key: values[i] for key, values in scores.items()})
                records.append(item)
        atomic_json(path, {"ids": expected_ids, "heads": heads, "records": records,
                           "no_op_max_margin_error": maximum_noop_error})
        print(f"{directory.name}: {index}/{len(headsets)} {name} ({time.monotonic() - started:.1f}s)", flush=True)


def select(discovery_dir, raw_scores, model_name):
    ranking = []
    for path in sorted(discovery_dir.glob("*.json")):
        saved = json.loads(path.read_text())
        layer, head = saved["heads"][0]
        ranking.append({"layer": layer, "head": head,
                        "functional_score": float(np.mean(pair_values(saved["records"], functional_effect))),
                        "raw_copying_score": raw_scores[layer, head]})
    top = sorted(ranking, key=lambda row: (-row["functional_score"], row["layer"], row["head"]))[:3]
    functional = [(r["layer"], r["head"]) for r in top]
    rng, reserved, controls = random.Random(1043), set(functional), []
    for layer, _ in functional:
        candidates = [(r["layer"], r["head"]) for r in ranking if r["layer"] == layer and (r["layer"], r["head"]) not in reserved]
        control = rng.choice(candidates)
        controls.append(control)
        reserved.add(control)
    raw = sorted(ranking, key=lambda row: (-row["raw_copying_score"], row["layer"], row["head"]))[:3]
    groups = {"functional": functional, "layer_random": controls,
              "raw_copying": [(r["layer"], r["head"]) for r in raw]}
    if model_name in {"gpt2", "openai-community/gpt2"}:
        groups.update(known_name_movers=[(9, 6), (9, 9), (10, 0)], known_negative_heads=[(10, 7), (11, 10)])
    return {"groups": groups, "discovery_ranking": ranking,
            "discovery_raw_functional_spearman": correlation([r["raw_copying_score"] for r in ranking],
                                                              [r["functional_score"] for r in ranking])}


def summarize(run_dir, selection):
    groups, maximum_error = {}, 0.0
    for path in sorted((run_dir / "confirmation").glob("*.json")):
        saved = json.loads(path.read_text())
        maximum_error = max(maximum_error, saved["no_op_max_margin_error"])
        groups[path.stem] = {split: functional_summary([r for r in saved["records"] if r["split"] == split])
                             for split in ["confirmation", "replication"]}
    for path in (run_dir / "discovery").glob("*.json"):
        maximum_error = max(maximum_error, json.loads(path.read_text())["no_op_max_margin_error"])
    atomic_json(run_dir / "summary.json", {"exploratory": True, "groups": groups,
               "selected_groups": selection["groups"], "head_count": len(selection["discovery_ranking"]),
               "discovery_raw_functional_spearman": selection["discovery_raw_functional_spearman"],
               "maximum_no_op_margin_error": maximum_error,
               "limitations": ["Forced routing measures capacity under intervention, not natural use or necessity.",
                               "Synthetic IOI; discovery 16 paired scenarios, two confirmation draws of 64 pairs.",
                               "Intervals resample source-order pairs conditional on a fixed shuffled-donor assignment.",
                               "Donor uncertainty and multiple comparisons are not included in the 95% intervals.",
                               "Joint multi-layer interventions can change downstream states relative to cached sources.",
                               "No robustness or publication-level conclusion follows from functional copying alone."]})


def execute(args, workspace, run_dir):
    repo = Path(__file__).resolve().parents[1]
    reference = workspace / "runs" / args.reference_run
    calibration = workspace / "runs" / args.calibration_run
    old_manifest = json.loads((reference / "manifest.json").read_text())
    calibration_manifest = json.loads((calibration / "manifest.json").read_text())
    original = old_manifest["config"]
    if calibration_manifest["config"]["model"] != original["model"] or calibration_manifest["config"]["revision"] != original["revision"]:
        raise ValueError("Reference models differ")
    config = {"protocol": "functional-source-routing-v1", "model": original["model"],
              "revision": original["revision"], "dtype": original["dtype"], "batch_size": 8,
              "discovery_pairs": 16, "confirmation_pairs": 64, "replication_pairs": 64,
              "seeds": [43, 44, 45], "selected_heads": 3,
              "reference_run": args.reference_run, "calibration_run": args.calibration_run}
    reference_paths = [reference / "manifest.json", reference / "dataset.json", calibration / "manifest.json",
                       *sorted((calibration / "heads").glob("*.json"))]
    reference_hashes = {str(path.relative_to(workspace / "runs")): file_hash(path) for path in reference_paths}
    raw_scores = {}
    for path in sorted((calibration / "heads").glob("*.json")):
        row = json.loads(path.read_text())
        raw_scores[row["layer"], row["head"]] = row["raw_full"]["top5"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
    rows = make_functional_dataset(tokenizer, json.loads((reference / "dataset.json").read_text()))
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
    else:
        if args.resume:
            raise ValueError("Missing run")
        atomic_json(path, manifest)
        atomic_json(run_dir / "dataset.json", rows)
        atomic_json(run_dir / "raw_copying_scores.json", [{"layer": l, "head": h, "score": s} for (l, h), s in raw_scores.items()])
        for relative in identity["source_hashes"]:
            target = run_dir / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, target)
        for relative in reference_hashes:
            target = run_dir / "reference" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workspace / "runs" / relative, target)
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    torch.manual_seed(43)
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
                    torch_dtype=getattr(torch, config["dtype"]), attn_implementation="eager",
                    trust_remote_code=False, use_safetensors=True, low_cpu_mem_usage=True).to("cuda").eval()
        model.requires_grad_(False)
        adapter = HeadAdapter(model)
        heads = [(l, h) for l in range(adapter.n_layers) for h in range(adapter.n_heads)]
        if set(raw_scores) != set(heads):
            raise ValueError("Incomplete static-score reference")
        batches, cache = prepare_functional_batches(model, adapter, tokenizer,
                              [r for r in rows if r["split"] == "discovery"], config["batch_size"])
        measure(model, adapter, batches, cache, {f"l{l:02d}_h{h:02d}": [(l, h)] for l, h in heads}, run_dir / "discovery")
        selection = select(run_dir / "discovery", raw_scores, config["model"])
        atomic_json(run_dir / "selection.json", selection)
        del batches, cache
        batches, cache = prepare_functional_batches(model, adapter, tokenizer,
                              [r for r in rows if r["split"] != "discovery"], config["batch_size"])
        selected = {"group_" + name: [tuple(h) for h in group] for name, group in selection["groups"].items()}
        selected.update({f"l{l:02d}_h{h:02d}": [(l, h)] for l, h in sorted({h for group in selected.values() for h in group})})
        measure(model, adapter, batches, cache, selected, run_dir / "confirmation")
        summarize(run_dir, selection)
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
    parser.add_argument("--reference-run", required=True)
    parser.add_argument("--calibration-run", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in [args.reference_run, args.calibration_run, args.run_id]):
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
