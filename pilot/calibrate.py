import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.analysis import head_statistics
from pilot.calibration import (combine, correlation, evaluate_readout, input_norm,
                               precision_audit, single_token_inputs)
from pilot.heads import HeadAdapter
from pilot.run import utc_now
from pilot.storage import atomic_json, file_hash, source_identity


def build_summary(run_dir, reference, records):
    discovery = {(r["layer"], r["head"]): r for r in head_statistics(reference / "discovery")}
    old = {(r["layer"], r["head"]): r for r in json.loads((reference / "copying_scores.json").read_text())}
    summary = {"exploratory": True, "head_count": len(records), "representations": {},
               "reference_512_max_score_difference": max(abs(r["raw_blocks"][0]["top5"] - old[r["layer"], r["head"]]["copying_score"]) for r in records)}
    for name in ["raw_full", "raw_panel", "normalized_embedding", "single_token_layer_input"]:
        metrics = {}
        for metric in ["top5", "top50", "rank_percentile", "own_z", "own_minus_permuted_z"]:
            values = [r[name][metric] for r in records]
            recovery = [discovery[r["layer"], r["head"]]["recovery"] for r in records]
            importance = [discovery[r["layer"], r["head"]]["noise_importance"] for r in records]
            metrics[metric] = {"minimum": min(values), "maximum": max(values),
                               "median": float(np.median(values)), "zero_heads": sum(x == 0 for x in values),
                               "distinct_scores": len(set(values)),
                               "discovery_recovery_spearman": correlation(values, recovery),
                               "discovery_noise_importance_spearman": correlation(values, importance)}
        summary["representations"][name] = metrics
    if len(records[0]["raw_blocks"]) >= 8:
        summary["raw_half_sample_stability"] = {
            metric: correlation([combine(r["raw_blocks"][:4])[metric] for r in records],
                                [combine(r["raw_blocks"][4:8])[metric] for r in records])
            for metric in ["top5", "rank_percentile", "own_minus_permuted_z"]}
    baseline = json.loads((run_dir / "baselines.json").read_text())
    summary["embedding_unembedding_baseline"] = baseline
    atomic_json(run_dir / "summary.json", summary)


def execute(args, workspace, run_dir):
    repo = Path(__file__).resolve().parents[1]
    reference = workspace / "runs" / args.reference_run
    original = json.loads((reference / "manifest.json").read_text())
    config = {"protocol": "copying-calibration-v1", "reference_run": args.reference_run,
              "model": original["config"]["model"], "revision": original["model_revision"],
              "dtype": original["config"]["dtype"], "seed": original["config"]["seed"],
              "token_count": args.tokens, "panel_tokens": args.panel_tokens, "batch_size": 32}
    identity = source_identity(repo)
    reference_hashes = {str(path.relative_to(reference)): file_hash(path)
                        for path in [reference / "manifest.json", reference / "copying_scores.json",
                                     reference / "copying_token_ids.json", *sorted((reference / "discovery").glob("*.json"))]}
    manifest = {**identity, "config": config, "reference_hashes": reference_hashes,
                "created_utc": utc_now(), "protocol": config["protocol"]}
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("Run exists; pass --resume")
        saved = json.loads(manifest_path.read_text())
        for key in ["config", "source_hashes", "reference_hashes"]:
            if saved[key] != manifest[key]:
                raise ValueError(f"Cannot resume: {key} changed")
    else:
        if args.resume:
            raise ValueError("Cannot resume a missing run")
        atomic_json(manifest_path, manifest)
        for relative in identity["source_hashes"]:
            target = run_dir / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, target)
        for relative in reference_hashes:
            target = run_dir / "reference" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(reference / relative, target)
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    torch.manual_seed(config["seed"])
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
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                   torch_dtype=getattr(torch, config["dtype"]), attn_implementation="eager",
                   trust_remote_code=False, use_safetensors=True, low_cpu_mem_usage=True).to("cuda").eval()
        model.requires_grad_(False)
        adapter = HeadAdapter(model)
        generator = torch.Generator().manual_seed(config["seed"] + 10000)
        tokens = torch.randperm(tokenizer.vocab_size, generator=generator).tolist()
        tokens = [t for t in tokens if t not in tokenizer.all_special_ids][:args.tokens]
        previous_tokens = json.loads((reference / "copying_token_ids.json").read_text())
        if tokens[:512] != previous_tokens or len(previous_tokens) != 512:
            raise ValueError("Calibration requires the original 512-token reference sample")
        atomic_json(run_dir / "token_ids.json", tokens)
        ids = torch.tensor(tokens, device=model.device)
        wrong = ids.roll(1)
        embeddings = model.get_input_embeddings().weight
        unembedding = model.get_output_embeddings().weight.float()
        raw_inputs = embeddings[ids].float()
        panel_ids = ids[:args.panel_tokens]
        panel_wrong = panel_ids.roll(1)
        atomic_json(run_dir / "model_config.json", model.config.to_dict())
        baseline_path = run_dir / "baselines.json"
        if not baseline_path.exists():
            baseline = evaluate_readout(raw_inputs, ids, wrong, unembedding, 32)
            atomic_json(baseline_path, {"raw_embedding_to_unembedding": baseline,
                         "tied_weights_actual": embeddings.data_ptr() == model.get_output_embeddings().weight.data_ptr()})
        contextual, sanity = single_token_inputs(adapter, panel_ids, 32)
        tolerance = 0.02 if config["dtype"] == "bfloat16" else 1e-5
        if sanity["one_token_value_max_relative_error"] > tolerance:
            raise AssertionError(f"Single-token value routing mismatch: {sanity}")
        sanity["relative_tolerance"] = tolerance
        audit_heads = sorted({(0, 0), (adapter.n_layers // 2, adapter.n_heads // 2),
                              (adapter.n_layers - 1, adapter.n_heads - 1)})
        sanity["fp32_vs_fp64"] = precision_audit(adapter, panel_ids[:16], unembedding, audit_heads)
        atomic_json(run_dir / "sanity.json", sanity)
        (run_dir / "heads").mkdir(exist_ok=True)
        records = []
        for layer in range(adapter.n_layers):
            normalized = input_norm(adapter, layer)(embeddings[panel_ids]).float()
            for head in range(adapter.n_heads):
                path = run_dir / "heads" / f"l{layer:02d}_h{head:02d}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["layer"] != layer or row["head"] != head or row["raw_full"]["n"] != len(ids):
                        raise ValueError(f"Invalid saved head: {path}")
                else:
                    v, o = (weight.float() for weight in adapter.ov_weights(layer, head))
                    blocks = [evaluate_readout(raw_inputs[start:start + 512], ids[start:start + 512],
                                      wrong[start:start + 512], unembedding, 32, v, o)
                              for start in range(0, len(ids), 512)]
                    row = {"layer": layer, "head": head, "raw_blocks": blocks, "raw_full": combine(blocks)}
                    for name, inputs in [("raw_panel", raw_inputs[:args.panel_tokens]),
                                         ("normalized_embedding", normalized),
                                         ("single_token_layer_input", contextual[layer])]:
                        row[name] = evaluate_readout(inputs, panel_ids, panel_wrong, unembedding, 32, v, o)
                    atomic_json(path, row)
                records.append(row)
            print(f"Calibration layer {layer + 1}/{adapter.n_layers} complete ({time.monotonic() - started:.1f}s)", flush=True)
        build_summary(run_dir, reference, records)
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
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--panel-tokens", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import re
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in [args.run_id, args.reference_run]):
        parser.error("Run IDs must be simple names")
    if args.tokens < 512 or not 2 <= args.panel_tokens <= args.tokens:
        parser.error("Need at least 512 tokens and a panel of 2..tokens")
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
