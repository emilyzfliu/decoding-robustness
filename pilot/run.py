import argparse
import datetime as dt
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
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.analysis import head_statistics, select_heads, summarize
from pilot.data import digest, make_dataset
from pilot.heads import HeadAdapter, copying_scores
from pilot.storage import atomic_json, source_identity, validate_resume


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def prepare_inputs(rows, key, tokenizer, device):
    width = max(len(row[key]) for row in rows)
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, -len(row[key]):] = torch.tensor(row[key], device=device)
        mask[i, -len(row[key]):] = 1
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    return dict(input_ids=ids, attention_mask=mask, position_ids=positions)


@torch.inference_mode()
def forward_scores(model, inputs, rows):
    kwargs = {"use_cache": False}
    if model.config.model_type != "gpt2":
        kwargs["logits_to_keep"] = 1
    logits = model(**inputs, **kwargs).logits[:, -1, :].float()
    gold = torch.tensor([r["answer_id"] for r in rows], device=logits.device)
    other = torch.tensor([r["distractor_id"] for r in rows], device=logits.device)
    ix = torch.arange(len(rows), device=logits.device)
    return dict(margin=(logits[ix, gold] - logits[ix, other]).cpu().tolist(),
                logprob=(logits[ix, gold] - logits.logsumexp(-1)).cpu().tolist(),
                correct=(logits.argmax(-1) == gold).cpu().tolist())


def make_batches(model, adapter, tokenizer, rows, batch_size):
    batches = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        clean_inputs = prepare_inputs(chunk, "clean_ids", tokenizer, model.device)
        noisy_inputs = prepare_inputs(chunk, "noisy_ids", tokenizer, model.device)
        with adapter.capture() as cache:
            clean_scores = forward_scores(model, clean_inputs, chunk)
        noisy_scores = forward_scores(model, noisy_inputs, chunk)
        batches.append(dict(rows=chunk, clean_inputs=clean_inputs, noisy_inputs=noisy_inputs,
                            cache=cache, clean=clean_scores, noisy=noisy_scores))
    return batches


def run_sanity(model, adapter, batch):
    rows, clean, noisy = batch["rows"], batch["clean_inputs"], batch["noisy_inputs"]
    heads = [(0, 0)]
    with adapter.intervene(heads, {(0, 0): batch["cache"][0][:, 0]}):
        patched = forward_scores(model, clean, rows)
    error = max(abs(a - b) for a, b in zip(patched["margin"], batch["clean"]["margin"]))
    if error > 1e-5:
        raise AssertionError(f"Self patch changed scores: {error}")
    # Replacing the final residual reproduces clean next-token logits exactly.
    norm = model.transformer.ln_f if adapter.kind == "gpt2" else model.model.norm
    captured = {}
    def capture(module, args, output):
        captured["value"] = output[:, -1, :].clone()
    handle = norm.register_forward_hook(capture)
    try:
        forward_scores(model, clean, rows)
    finally:
        handle.remove()
    def restore(module, args, output):
        output = output.clone()
        output[:, -1, :] = captured["value"]
        return output
    handle = norm.register_forward_hook(restore)
    try:
        recovered = forward_scores(model, noisy, rows)
    finally:
        handle.remove()
    residual_error = max(abs(a - b) for a, b in zip(recovered["margin"], batch["clean"]["margin"]))
    if residual_error > 1e-5:
        raise AssertionError(f"Final residual restoration failed: {residual_error}")
    return {"self_patch_max_margin_error": error, "final_residual_max_margin_error": residual_error}


def measure(model, adapter, batches, headsets, directory, donor_means=None):
    directory.mkdir(exist_ok=True)
    for number, (name, heads) in enumerate(headsets.items(), 1):
        path = directory / f"{name}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            expected_ids = [r["id"] for b in batches for r in b["rows"]]
            if [r["id"] for r in saved] != expected_ids or any(r["heads"] != [list(h) for h in heads] for r in saved):
                raise ValueError(f"Invalid completed unit: {path}")
            continue
        records = []
        started = time.monotonic()
        for batch in batches:
            rows = batch["rows"]
            patch = {(l, h): batch["cache"][l][:, h] for l, h in heads}
            with adapter.intervene(heads, patch):
                restored = forward_scores(model, batch["noisy_inputs"], rows)
            interventions = {"patch": restored}
            for method in (["zero", "mean"] if donor_means is not None else ["zero"]):
                replacement = {} if method == "zero" else {(l, h): donor_means[l][h].expand(len(rows), -1) for l, h in heads}
                with adapter.intervene(heads, replacement):
                    for condition in ["clean", "noisy"]:
                        interventions[f"{method}_{condition}"] = forward_scores(model, batch[f"{condition}_inputs"], rows)
            for i, row in enumerate(rows):
                result = {key: row[key] for key in ["id", "pair_id", "split", "perturbation"]}
                result["heads"] = [list(h) for h in heads]
                for label, scores in {"clean": batch["clean"], "noisy": batch["noisy"], **interventions}.items():
                    result.update({f"{label}_{metric}": values[i] for metric, values in scores.items()})
                records.append(result)
        atomic_json(path, records)
        print(f"{directory.name}: {number}/{len(headsets)} {name} ({time.monotonic() - started:.1f}s)", flush=True)


def validate_config(config):
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("Model revision must be a full immutable Hugging Face commit SHA")
    for key in ["discovery_examples", "confirmation_examples", "batch_size", "copying_tokens", "selected_heads"]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"Invalid positive integer: {key}")
    if not 0 < config["noise_fraction"] <= 1:
        raise ValueError("noise_fraction must be in (0, 1]")
    if set(config["perturbations"]) != {"token", "shuffle"}:
        raise ValueError("This protocol requires token and shuffle conditions")
    if config["discovery_perturbation"] != "token":
        raise ValueError("Token is the discovery condition; shuffle is held out")


def run(args):
    repo = Path(__file__).resolve().parents[1]
    config = json.loads(Path(args.config).read_text())
    validate_config(config)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Use letters, numbers, underscores or hyphens in run IDs")
    workspace = Path(os.environ.get("DR_WORKSPACE", str(repo / ".pilot"))).resolve()
    if shutil.disk_usage(workspace).free < args.min_free_gb * 1e9:
        raise RuntimeError("Insufficient free disk space; do not fill the shared server disk")
    run_dir = workspace / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("w") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, config, repo, run_dir)


def execute(args, config, repo, run_dir):
    torch.set_num_threads(int(os.environ.get("DR_CPU_THREADS", "4")))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Pilot requires CUDA; CPU unit tests are separate")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[config["dtype"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pinned protocol requires BF16 support")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dataset = make_dataset(tokenizer, config)
    identity = source_identity(repo)
    manifest = {**identity, "config": config, "dataset_sha256": digest(dataset),
                "model_revision": config["revision"], "created_utc": utc_now(),
                "protocol": "prefix-ioi-final-head-v1", "historical_source_commit": "5d0769823c973ac53c4b28117a74706c7764362f"}
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("Run already exists. Use --resume or a new run ID.")
        validate_resume(json.loads(manifest_path.read_text()), manifest)
    else:
        if args.resume:
            raise ValueError("Cannot resume a run without a manifest")
        atomic_json(manifest_path, manifest)
        atomic_json(run_dir / "dataset.json", dataset)
        atomic_json(run_dir / "config.json", config)
        for relative in identity["source_hashes"]:
            destination = run_dir / "source" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, destination)
    packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    attempt = {"started_utc": utc_now(), "hostname": socket.gethostname(), "pid": os.getpid(),
               "gpu": torch.cuda.get_device_name(), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
               "cuda": torch.version.cuda, "python": sys.version, "packages": packages,
               "git_commit": identity["git_commit"]}
    attempt_path = run_dir / f"attempt-{time.time_ns()}.json"
    marker = run_dir / "RUNNING"
    marker.write_text(json.dumps({"pid": os.getpid(), "hostname": socket.gethostname()}))
    atomic_json(attempt_path, attempt)
    started = time.monotonic()
    try:
        print(f"Loading {config['model']} at {config['revision']}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                                                    torch_dtype=dtype, attn_implementation="eager",
                                                    trust_remote_code=False, use_safetensors=True,
                                                    low_cpu_mem_usage=True).to("cuda").eval()
        model.requires_grad_(False)
        adapter = HeadAdapter(model)
        torch.cuda.reset_peak_memory_stats()
        discovery_rows = [r for r in dataset if r["split"] == "discovery" and r["perturbation"] == config["discovery_perturbation"]]
        confirmation_rows = [r for r in dataset if r["split"] == "confirmation"]
        discovery = make_batches(model, adapter, tokenizer, discovery_rows, config["batch_size"])
        atomic_json(run_dir / "sanity.json", run_sanity(model, adapter, discovery[0]))
        score_path = run_dir / "copying_scores.json"
        if score_path.exists():
            scores = json.loads(score_path.read_text())
        else:
            generator = torch.Generator(device="cpu").manual_seed(config["seed"] + 10000)
            tokens = torch.randperm(tokenizer.vocab_size, generator=generator)
            tokens = torch.tensor([t for t in tokens.tolist() if t not in tokenizer.all_special_ids][:config["copying_tokens"]], device=model.device)
            atomic_json(run_dir / "copying_token_ids.json", tokens.cpu().tolist())
            scores = copying_scores(adapter, tokens, config.get("copying_batch_size", 32))
            atomic_json(score_path, scores)
        all_heads = [(l, h) for l in range(adapter.n_layers) for h in range(adapter.n_heads)]
        if config.get("screen_head_limit"):
            all_heads = all_heads[:config["screen_head_limit"]]
        screen = {f"l{l:02d}_h{h:02d}": [(l, h)] for l, h in all_heads}
        measure(model, adapter, discovery, screen, run_dir / "discovery")
        selection = select_heads(scores, head_statistics(run_dir / "discovery"), config["selected_heads"])
        atomic_json(run_dir / "selection.json", selection)
        donors = {l: torch.cat([b["cache"][l] for b in discovery]).mean(0) for l in range(adapter.n_layers)}
        headsets = {"group_" + name: [tuple(h) for h in heads] for name, heads in selection["groups"].items()}
        selected_individuals = sorted({h for heads in headsets.values() for h in heads})
        headsets.update({f"l{l:02d}_h{h:02d}": [(l, h)] for l, h in selected_individuals})
        del discovery
        confirmation = make_batches(model, adapter, tokenizer, confirmation_rows, config["batch_size"])
        measure(model, adapter, confirmation, headsets, run_dir / "confirmation", donors)
        summarize(run_dir, config)
        attempt.update(status="complete", elapsed_seconds=time.monotonic() - started,
                       peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        atomic_json(run_dir / "status.json", attempt)
        print(f"COMPLETE: {run_dir}", flush=True)
    except BaseException as error:
        attempt.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       error=repr(error), elapsed_seconds=time.monotonic() - started)
        atomic_json(run_dir / "status.json", attempt)
        raise
    finally:
        attempt["ended_utc"] = utc_now()
        atomic_json(attempt_path, attempt)
        marker.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=40)
    args = parser.parse_args()
    def stop(signum, frame):
        raise KeyboardInterrupt("Stop requested; completed units can be resumed")
    signal.signal(signal.SIGTERM, stop)
    run(args)


if __name__ == "__main__":
    main()
