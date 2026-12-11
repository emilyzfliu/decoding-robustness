"""Public report from completed archives; reporting uses NumPy 2.3.5 / Matplotlib 3.10.3."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(43)
    means = values[rng.integers(0, len(values), (4000, len(values)))].mean(1)
    return {"mean": float(values.mean()), "low": float(np.quantile(means, .025)),
            "high": float(np.quantile(means, .975)), "n": len(values)}


def contrasts(records, split):
    pairs = {}
    for row in records:
        if row["split"] != split:
            continue
        actual = row["forced_answer_margin"] - row["forced_distractor_margin"]
        shuffled = row["shuffled_answer_margin"] - row["shuffled_distractor_margin"]
        pairs.setdefault(row["pair_id"], []).append((actual, actual - shuffled))
    if any(len(values) != 2 for values in pairs.values()):
        raise ValueError("Missing source-order partner")
    return {key: np.mean(values, axis=0) for key, values in pairs.items()}


def positive_in_both_draws(summary):
    return all(summary[split]["identity_contrast"]["low"] > 0
               and summary[split]["specificity_contrast"]["low"] > 0
               and min(summary[split]["identity_by_source_order"].values()) > 0
               for split in ["confirmation", "replication"])


def build(archive_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence, all_summaries, discovery_rows = [], {}, []
    for run_id, label in [("gpt2-functional-001", "GPT-2"), ("qwen15-functional-001", "Qwen 1.5B"),
                          ("qwen7-functional-001", "Qwen 7B")]:
        path = archive_dir / (run_id + ".tar.gz")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        assert checksum == Path(str(path) + ".sha256").read_text().split()[0]
        with tarfile.open(path) as archive:
            files = {member.name: archive.extractfile(member).read() for member in archive.getmembers() if member.isfile()}
        prefix = f"runs/{run_id}/"
        def raw(name):
            return files[prefix + name]
        def read(name):
            return json.loads(raw(name))
        manifest, status, summary, selection = [read(name + ".json") for name in ["manifest", "status", "summary", "selection"]]
        assert status["status"] == "complete"
        for key, expected in manifest["source_hashes"].items():
            assert hashlib.sha256(raw("source/" + key)).hexdigest() == expected
        for key, expected in manifest["reference_hashes"].items():
            assert hashlib.sha256(raw("reference/" + key)).hexdigest() == expected
        dataset = read("dataset.json")
        assert hashlib.sha256(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == manifest["dataset_sha256"]
        old = read("reference/" + manifest["config"]["reference_run"] + "/dataset.json")
        old_queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in old}
        new_queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in dataset}
        assert not old_queries & new_queries and len(new_queries) == len(dataset)
        (output_dir / (run_id + ".summary.json")).write_bytes(raw("summary.json"))
        all_summaries[run_id] = summary
        comparisons = {}
        target = read("confirmation/group_functional.json")["records"]
        for control in ["layer_random", "raw_copying"]:
            other = read("confirmation/group_" + control + ".json")["records"]
            comparisons[control] = {}
            for split in ["confirmation", "replication"]:
                a, b = contrasts(target, split), contrasts(other, split)
                assert a.keys() == b.keys()
                comparisons[control][split] = {
                    metric: interval([a[key][i] - b[key][i] for key in sorted(a)])
                    for i, metric in enumerate(["identity", "specificity"])}
        individual_checks = {}
        for layer, head in selection["groups"]["functional"]:
            name = f"l{layer:02d}_h{head:02d}"
            individual_checks[name] = positive_in_both_draws(summary["groups"][name])
        for row in selection["discovery_ranking"]:
            discovery_rows.append({"run_id": run_id, **row})
        attempts = [json.loads(value) for key, value in files.items()
                    if key.startswith(prefix + "attempt-") and key.endswith(".json")]
        entry = {"run_id": run_id, "label": label, "source_commit": manifest["git_commit"],
                 "config": manifest["config"], "dataset_sha256": manifest["dataset_sha256"],
                 "archive_sha256": checksum, "summary_sha256": hashlib.sha256(raw("summary.json")).hexdigest(),
                 "elapsed_seconds": sum(attempt["elapsed_seconds"] for attempt in attempts),
                 "attempts": [{key: attempt[key] for key in ["status", "elapsed_seconds"]} for attempt in attempts],
                 "peak_gpu_memory_bytes": max(attempt["peak_gpu_memory_bytes"] for attempt in attempts),
                 "gpu": status["gpu"], "no_op_max_margin_error": summary["maximum_no_op_margin_error"],
                 "prompt_count": len(dataset), "old_query_overlap": 0,
                 "selected_groups": selection["groups"],
                 "functional_group_positive_both_draws": positive_in_both_draws(summary["groups"]["group_functional"]),
                 "functional_individuals_positive_both_draws": individual_checks,
                 "functional_minus_control": comparisons}
        if prefix + "resume_validation.json" in files:
            entry["resume_validation"] = read("resume_validation.json")
        evidence.append(entry)
        print(label, "functional", json.dumps(summary["groups"]["group_functional"]),
              "selected", selection["groups"]["functional"], "individuals", individual_checks)
    (output_dir / "validation.json").write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output_dir / "discovery_heads.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in discovery_rows), encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "functional-source-routing-v1"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
    for ax, entry in zip(axes, evidence):
        summary = all_summaries[entry["run_id"]]
        for j, (split, color, label) in enumerate([("confirmation", "#24769b", "Prompt seed 44"),
                                                   ("replication", "#a95728", "Prompt seed 45")]):
            vals = [summary["groups"]["group_" + name][split]["specificity_contrast"]
                    for name in ["functional", "raw_copying", "layer_random"]]
            means = np.array([v["mean"] for v in vals])
            errors = np.array([[v["mean"] - v["low"] for v in vals], [v["high"] - v["mean"] for v in vals]])
            ax.errorbar(np.arange(3) + (j - .5) * .18, means, yerr=errors, fmt="o", capsize=3, color=color, label=label)
        ax.axhline(0, color="#808080", lw=.8)
        ax.set_title(entry["label"], loc="left")
        ax.set_xticks(range(3), ["Functional\nselection", "Raw copying\nscore", "Same-layer\nrandom"])
        ax.margins(x=.15)
    axes[0].set_ylabel("Identity contrast minus shuffled control (logits)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.22), frameon=False, ncol=2)
    fig.suptitle("Functional source routing on held-out prompts", x=.015, ha="left", fontsize=14)
    fig.savefig(output_dir / "functional.png", dpi=180)
    svg = output_dir / "functional.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8", newline="\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.archives, args.output)
