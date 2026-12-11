import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(value):
    return hashlib.sha256(value).hexdigest()


def build(archive_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence, summaries, ledger = [], {}, ["run_id\ttask\tpolicy\tclean_cost\ttoken_cost\tstatus\n"]
    for model, label in [("qwen15", "Qwen 1.5B"), ("qwen7", "Qwen 7B")]:
        for phase in ["calibration", "transfer"]:
            run_id = model + "-autoresearch-" + phase + "-001"
            path = archive_dir / (run_id + ".tar.gz")
            checksum = sha(path.read_bytes())
            assert checksum == Path(str(path) + ".sha256").read_text().split()[0]
            with tarfile.open(path) as archive:
                files = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
            prefix = "runs/" + run_id + "/"
            def raw(name):
                return files[prefix + name]
            def read(name):
                return json.loads(raw(name))
            manifest, status, summary, dataset = [read(name + ".json") for name in ["manifest", "status", "summary", "dataset"]]
            assert status["status"] == "complete"
            for directory, key in [("source", "source_hashes"), ("reference", "reference_hashes"), ("upstream", "upstream_hashes")]:
                for name, expected in manifest[key].items():
                    assert sha(raw(directory + "/" + name)) == expected
            assert sha(raw("protocol.md")) == manifest["config"]["protocol_sha256"]
            assert sha(raw("upstream.json")) == manifest["config"]["upstream_spec_sha256"]
            assert sha(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()) == manifest["dataset_sha256"]
            previous = [r for name in manifest["reference_hashes"] if name.endswith("/dataset.json") for r in read("reference/" + name)]
            old_queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in previous}
            queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in dataset}
            assert len(queries) == len(dataset) and not queries & old_queries
            attempts = [json.loads(value) for name, value in files.items() if name.startswith(prefix + "attempt-") and name.endswith(".json")]
            entry = {"run_id": run_id, "label": label, "phase": phase, "config": manifest["config"],
                     "source_commit": manifest["git_commit"], "archive_sha256": checksum,
                     "dataset_sha256": manifest["dataset_sha256"], "summary_sha256": sha(raw("summary.json")),
                     "prompt_count": len(dataset), "old_query_overlap": 0,
                     "elapsed_seconds": sum(a["elapsed_seconds"] for a in attempts),
                     "peak_gpu_memory_bytes": max(a["peak_gpu_memory_bytes"] for a in attempts),
                     "attempts": [{k: a[k] for k in ["status", "elapsed_seconds"]} for a in attempts], "gpu": status["gpu"]}
            if phase == "transfer":
                by_id = {r["id"]: r for r in dataset}
                maximum = 0.
                entry["head_overlap"] = {}
                for task in ["ioi", "lookup"]:
                    selection = read(task + "/selection.json")
                    assert selection == summary["tasks"][task]["selection"]
                    ranking = read(task + "/discovery_ranking.json")
                    assert len(ranking) == (336 if model == "qwen15" else 784)
                    clean = set(tuple(h) for h in selection["headsets"]["clean"])
                    entry["head_overlap"][task] = {policy: len(clean & set(tuple(h) for h in selection["headsets"][policy]))
                                                    for policy in ["token", "balanced", "layer_random"]}
                    for line in raw(task + "/results.tsv").decode().splitlines()[1:]:
                        ledger.append(run_id + "\t" + task + "\t" + line + "\n")
                    for stage in ["discovery", "validation", "test"]:
                        chosen = [r for r in dataset if r["task"] == task and
                                  (r["split"] in {"test", "replication"} if stage == "test" else r["split"] == stage)]
                        conditions = ["clean", "token", "shuffle"] if stage == "test" else ["clean", "token"]
                        ids = [r["id"] + ":" + kind for kind in conditions for r in chosen]
                        paths = [name[len(prefix):] for name in files if name.startswith(prefix + task + "/" + stage + "/") and name.endswith(".json")]
                        assert len(paths) == (len(ranking) if stage == "discovery" else 4)
                        for name in paths:
                            result = read(name)
                            assert result["ids"] == ids
                            assert [r["id"] + ":" + r["condition"] for r in result["records"]] == ids
                            maximum = max(maximum, result["maximum_control_error"])
                            for row in result["records"]:
                                recipient, donor = by_id[row["id"]], by_id[row["donor_id"]]
                                assert donor["split"] == "discovery" and donor["task"] == task and donor["order"] == recipient["order"]
                                assert not {recipient["answer_id"], recipient["distractor_id"]} & {donor["answer_id"], donor["distractor_id"]}
                assert maximum == summary["maximum_control_error"] <= 2e-4
                entry["maximum_control_error"] = maximum
                entry["numerical_interpretation_floor"] = summary["numerical_interpretation_floor"]
                entry["replicated_token_selection_advantage"] = {}
                for task in ["ioi", "lookup"]:
                    draws = summary["tasks"][task]["advantages_over_clean_selection"]["token"]
                    entry["replicated_token_selection_advantage"][task] = {kind: all(
                        draws[split][kind][method][metric]["low"] > summary["numerical_interpretation_floor"]
                        for split in ["test", "replication"] for method in ["resample", "zero"]
                        for metric in ["noisy_advantage", "noise_specific_advantage"])
                        for kind in ["token", "shuffle"]}
                if prefix + "resume_validation.json" in files:
                    entry["resume_validation"] = read("resume_validation.json")
                    resume = entry["resume_validation"]
                    assert resume["all_byte_identical"]
                    assert len(resume["file_sha256"]) == resume["completed_files_preserved"]
                    for name, expected in resume["file_sha256"].items():
                        assert sha(raw(name)) == expected
            evidence.append(entry)
            summaries[run_id] = summary
            (output_dir / (run_id + ".summary.json")).write_bytes(raw("summary.json"))
            print(run_id, json.dumps(entry))
    (output_dir / "validation.json").write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output_dir / "trial_log.tsv").write_text("".join(ledger), encoding="utf-8", newline="\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                        "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "causal-transfer-v1"})
    for policy, metric in [("token", "noisy_advantage"), ("token", "noise_specific_advantage"),
                           ("balanced", "noisy_advantage")]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for col, (model, label) in enumerate([("qwen15", "Qwen 1.5B"), ("qwen7", "Qwen 7B")]):
            summary = summaries[model + "-autoresearch-transfer-001"]
            for row, task in enumerate(["ioi", "lookup"]):
                ax = axes[row, col]
                for index, (split, method, color, marker) in enumerate([
                        ("test", "resample", "#24769b", "o"), ("replication", "resample", "#24769b", "s"),
                        ("test", "zero", "#a95728", "o"), ("replication", "zero", "#a95728", "s")]):
                    vals = [summary["tasks"][task]["advantages_over_clean_selection"][policy][split][kind][method][metric]
                            for kind in ["token", "shuffle"]]
                    means = np.array([v["mean"] for v in vals])
                    error = np.array([[v["mean"]-v["low"] for v in vals], [v["high"]-v["mean"] for v in vals]])
                    ax.errorbar(np.arange(2) + (index-1.5)*.12, means, yerr=error, fmt=marker, color=color, capsize=3,
                                label=method.title() + " · seed " + ("62" if split == "test" else "63"))
                ax.axhline(0, color="#808080", lw=.8)
                ax.set_title(label + " · " + ("IOI" if task == "ioi" else "Registry lookup"), loc="left")
                ax.set_xticks([0, 1], ["Token noise", "Unseen shuffle noise"])
                ax.margins(x=.25)
                if col == 0:
                    ax.set_ylabel("Causal-cost advantage on noisy inputs (nats)" if metric == "noisy_advantage"
                                  else "Noise-specific causal-cost advantage (nats)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        title = ("Noise-only" if policy == "token" else "Balanced") + " head selection versus clean-only selection"
        if metric == "noise_specific_advantage":
            title = "Change in the noise-only group's advantage relative to clean inputs"
        fig.suptitle(title, x=.02, ha="left", fontsize=14)
        stem = policy + "-transfer" + ("-interaction" if metric == "noise_specific_advantage" else "")
        fig.savefig(output_dir / (stem + ".png"), dpi=180)
        svg = output_dir / (stem + ".svg")
        fig.savefig(svg, metadata={"Date": None})
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8", newline="\n")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.archives, args.output)
