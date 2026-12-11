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
    evidence, summaries, diagnostics = [], {}, {}
    for run_id, label in [("gpt2-factorization-001", "GPT-2"),
                          ("qwen15-factorization-001", "Qwen 1.5B"),
                          ("qwen7-factorization-001", "Qwen 7B")]:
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
        assert manifest["config"]["dtype"] == "float32" and not manifest["config"]["tf32"]
        for key, expected in manifest["source_hashes"].items():
            assert sha(raw("source/" + key)) == expected
        for key, expected in manifest["reference_hashes"].items():
            assert sha(raw("reference/" + key)) == expected
        assert sha(raw("protocol.md")) == manifest["config"]["protocol_sha256"]
        selection = read("reference/" + manifest["config"]["functional_run"] + "/selection.json")
        expected_heads = {"group_" + name: heads for name, heads in selection["groups"].items()}
        expected_heads.update({f"l{l:02d}_h{h:02d}": [[l, h]] for l, h in selection["groups"]["functional"]})
        assert summary["headsets"] == expected_heads
        assert sha(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()) == manifest["dataset_sha256"]
        old = [r for key in manifest["reference_hashes"] if key.endswith("/dataset.json")
               for r in read("reference/" + key)]
        previous = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in old}
        queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in dataset}
        assert len(dataset) == 512 and len(queries) == 256 and not queries & previous
        errors = summary["maximum_errors"]
        diagnostics[run_id] = {"post_hoc": True, "purpose": "Describe margin/accuracy disagreement without changing primary outcomes.",
                               "conditions": {}}
        for kind in ["token", "shuffle"]:
            diagnostics[run_id]["conditions"][kind] = {}
            ids = [r["id"] for r in dataset if r["perturbation"] == kind]
            for name, heads in summary["headsets"].items():
                result = read(kind + "/" + name + ".json")
                assert result["ids"] == ids and result["heads"] == heads
                assert [r["id"] for r in result["records"]] == ids
                diagnostics[run_id]["conditions"][kind][name] = {split: {
                    mode: {"mean_margin": float(np.mean([r[mode + "_margin"] for r in result["records"] if r["split"] == split])),
                           "mean_answer_logprob": float(np.mean([r[mode + "_logprob"] for r in result["records"] if r["split"] == split])),
                           "answer_over_distractor_rate": float(np.mean([r[mode + "_margin"] > 0 for r in result["records"] if r["split"] == split]))}
                    for mode in ["clean", "noisy", "routing", "values", "both", "zero_clean", "zero_noisy"]}
                    for split in ["confirmation", "replication"]}
                for key, a, b in [("noisy_reconstruction_margin", "reconstruct", "noisy"),
                                  ("both_vs_direct_margin", "both", "direct")]:
                    maximum = max(abs(r[a + "_margin"] - r[b + "_margin"]) for r in result["records"])
                    assert maximum == result["errors"][key] and maximum <= errors[key] <= 2e-4
        attempts = [json.loads(value) for key, value in files.items()
                    if key.startswith(prefix + "attempt-") and key.endswith(".json")]
        floor = 10 * max(errors["noisy_reconstruction_margin"], errors["both_vs_direct_margin"])
        entry = {"run_id": run_id, "label": label, "source_commit": manifest["git_commit"],
                 "config": manifest["config"], "archive_sha256": checksum,
                 "dataset_sha256": manifest["dataset_sha256"], "summary_sha256": sha(raw("summary.json")),
                 "prompt_count": len(dataset), "unique_clean_queries": len(queries), "old_query_overlap": 0,
                 "elapsed_seconds": sum(a["elapsed_seconds"] for a in attempts),
                 "peak_gpu_memory_bytes": max(a["peak_gpu_memory_bytes"] for a in attempts),
                 "attempts": [{k: a[k] for k in ["status", "elapsed_seconds"]} for a in attempts],
                 "gpu": status["gpu"], "maximum_errors": errors, "numerical_interpretation_floor": floor,
                 "functional_positive_both_draws": {kind: {
                     mode: all(summary["conditions"][kind]["group_functional"][split]["effects"][mode]["low"] > floor
                               for split in ["confirmation", "replication"])
                     for mode in ["noise_gap", "routing_gain", "values_gain", "both_gain", "noise_importance"]}
                     for kind in ["token", "shuffle"]}}
        if prefix + "resume_validation.json" in files:
            entry["resume_validation"] = read("resume_validation.json")
        evidence.append(entry)
        summaries[run_id] = summary
        (output_dir / (run_id + ".summary.json")).write_bytes(raw("summary.json"))
        print(label, "numerical floor", floor, "seconds", entry["elapsed_seconds"])
        for kind in ["token", "shuffle"]:
            for split in ["confirmation", "replication"]:
                result = summary["conditions"][kind]["group_functional"][split]
                print(kind, split, json.dumps(result))
    (output_dir / "validation.json").write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output_dir / "metric_diagnostics.posthoc.json").write_text(json.dumps(diagnostics, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "attention-value-factorization-v1"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    metrics = ["noise_gap", "routing_gain", "values_gain", "both_gain"]
    for col, entry in enumerate(evidence):
        summary = summaries[entry["run_id"]]
        for row, kind in enumerate(["token", "shuffle"]):
            ax = axes[row, col]
            for j, (split, color, label) in enumerate([("confirmation", "#24769b", "Prompt seed 46"),
                                                       ("replication", "#a95728", "Prompt seed 47")]):
                vals = [summary["conditions"][kind]["group_functional"][split]["effects"][m] for m in metrics]
                means = np.array([v["mean"] for v in vals])
                error = np.array([[v["mean"] - v["low"] for v in vals], [v["high"] - v["mean"] for v in vals]])
                ax.errorbar(np.arange(4) + (j - .5) * .18, means, yerr=error, fmt="o", capsize=3, color=color, label=label)
            ax.axhline(0, color="#808080", lw=.8)
            ax.set_xticks(range(4), ["Clean–noisy\ngap", "Restore\nrouting", "Restore\nvalues", "Restore\nboth"])
            ax.set_title(entry["label"] + " · " + kind + " noise", loc="left", fontsize=11)
            ax.margins(x=.12)
            if col == 0:
                ax.set_ylabel("Correct–distractor margin change (logits)")
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(.5, -.25), frameon=False, ncol=2)
    fig.suptitle("Restoring routing and values in the frozen functional head groups", x=.015, ha="left", fontsize=14)
    fig.savefig(output_dir / "factorization.png", dpi=180)
    svg = output_dir / "factorization.svg"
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
