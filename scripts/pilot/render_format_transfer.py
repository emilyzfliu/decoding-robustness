import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = ("clean", "paraphrase", "layout")
MODELS = [("qwen15", "Qwen 1.5B"), ("qwen7", "Qwen 7B")]


def sha(value):
    return hashlib.sha256(value).hexdigest()


def scenario(row):
    if "registry" in row:
        value = ["lookup", sorted(row["registry"]), row["target_key"]]
    else:
        clean = row["clean_text"].split("\n\n", 1)[1]
        match = re.search(r"(\w+) (gave|handed|passed) a (\w+) to$", clean)
        place = re.search(r"\bthe (\w+)\b", clean).group(1)
        giver, verb, obj = match.groups()
        value = ["ioi", row["answer"], giver, place, obj, verb]
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def verify_dataset(dataset, previous):
    old_scenarios = {scenario(row) for row in previous}
    old_queries = {tuple(row[kind + "_ids"][row["prefix_length"]:]) for row in previous
                   for kind in CONDITIONS if kind + "_ids" in row}
    queries, pairs = set(), {}
    for row in dataset:
        key = scenario(row)
        assert key == row["scenario_key"] and key not in old_scenarios
        pairs.setdefault(key, []).append(row)
        prefix = row["clean_ids"][:row["prefix_length"]]
        assert len({row[kind + "_ids"][-1] for kind in CONDITIONS}) == 1
        for kind in CONDITIONS:
            ids = row[kind + "_ids"]
            assert ids[:len(prefix)] == prefix and len(ids) <= 640
            query = tuple(ids[len(prefix):])
            assert query not in old_queries and query not in queries
            queries.add(query)
        if row["task"] == "lookup":
            declared = dict(row["registry"])
            variant = {int(key): name for key, name in re.findall(r"ID (\d+) = (\w+)", row["paraphrase_text"])}
            layout = {int(key): name for name, key in re.findall(r"Name: (\w+) \| ID: (\d+)", row["layout_text"])}
            assert declared == variant == layout and len(declared) == row["records"]
            assert declared[row["target_key"]] == row["answer"]
        else:
            event = row["event"]
            assert event["giver"] == row["distractor"] and event["recipient"] == row["answer"]
            assert f" by {event['giver']} to" in row["paraphrase_text"]
            assert f"Event: {event['giver']} {event['verb']} a {event['object']} to" in row["layout_text"]
    assert all(len(pair) == 2 and {r["order"] for r in pair} == {0, 1}
               and len({r["pair_id"] for r in pair}) == 1 for pair in pairs.values())
    return len(pairs)


def save(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=180)
    path = output / (name + ".svg")
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                    encoding="utf-8", newline="\n")
    plt.close(fig)


def build(archives, output):
    output.mkdir(parents=True, exist_ok=True)
    summaries, evidence = {}, []
    ledger = ["run_id\ttask\tpolicy\tclean_cost\tparaphrase_cost\tstatus\n"]
    for model, label in MODELS:
        for phase in ["calibration", "transfer"]:
            run_id = f"{model}-format-{phase}-001"
            path = archives / (run_id + ".tar.gz")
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
            assert manifest["config"]["protocol"] == "autoresearch-format-transfer-v1"
            for directory, key in [("source", "source_hashes"), ("reference", "reference_hashes"), ("upstream", "upstream_hashes")]:
                for name, expected in manifest[key].items():
                    assert sha(raw(directory + "/" + name)) == expected
            assert sha(raw("protocol.md")) == manifest["config"]["protocol_sha256"]
            assert sha(raw("upstream.json")) == manifest["config"]["upstream_spec_sha256"]
            assert sha(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode()) == manifest["dataset_sha256"]
            previous = [row for name in manifest["reference_hashes"] if name.endswith("/dataset.json")
                        for row in read("reference/" + name)]
            scenarios = verify_dataset(dataset, previous)
            attempts = [json.loads(value) for name, value in files.items()
                        if name.startswith(prefix + "attempt-") and name.endswith(".json")]
            entry = {"run_id": run_id, "label": label, "phase": phase, "config": manifest["config"],
                "source_commit": manifest["git_commit"], "archive_sha256": checksum,
                "dataset_sha256": manifest["dataset_sha256"], "summary_sha256": sha(raw("summary.json")),
                "prompt_count": len(dataset), "scenario_count": scenarios, "prior_scenario_overlap": 0,
                "elapsed_seconds": sum(a["elapsed_seconds"] for a in attempts),
                "peak_gpu_memory_bytes": max(a["peak_gpu_memory_bytes"] for a in attempts),
                "attempts": [{k: a[k] for k in ["status", "elapsed_seconds"]} for a in attempts], "gpu": status["gpu"]}
            if phase == "transfer":
                by_id = {row["id"]: row for row in dataset}
                maximum = 0.
                entry["head_overlap"], entry["qualifying_cells"] = {}, {}
                for task in summary["tasks"]:
                    selection = read(task + "/selection.json")
                    assert selection == summary["tasks"][task]["selection"]
                    ranking = read(task + "/discovery_ranking.json")
                    assert len(ranking) == (336 if model == "qwen15" else 784)
                    clean = {tuple(h) for h in selection["headsets"]["clean"]}
                    entry["head_overlap"][task] = {policy: len(clean & {tuple(h) for h in heads})
                                                 for policy, heads in selection["headsets"].items()}
                    ledger.extend(run_id + "\t" + task + "\t" + line + "\n"
                                  for line in raw(task + "/results.tsv").decode().splitlines()[1:])
                    for stage in ["discovery", "validation", "test"]:
                        if stage == "test":
                            ids = [row["id"] + ":" + kind for split in ["test", "replication"] for kind in CONDITIONS
                                   for row in dataset if row["task"] == task and row["split"] == split]
                        else:
                            ids = [row["id"] + ":" + kind for kind in CONDITIONS[:2] for row in dataset
                                   if row["task"] == task and row["split"] == stage]
                        paths = [name[len(prefix):] for name in files
                                 if name.startswith(prefix + task + "/" + stage + "/") and name.endswith(".json")]
                        assert len(paths) == (len(ranking) if stage == "discovery" else 4)
                        for name in paths:
                            result = read(name)
                            assert result["ids"] == ids
                            assert [row["id"] + ":" + row["condition"] for row in result["records"]] == ids
                            maximum = max(maximum, result["maximum_control_error"])
                            for row in result["records"]:
                                recipient, donor = by_id[row["id"]], by_id[row["donor_id"]]
                                assert donor["split"] == "discovery" and donor["task"] == task and donor["order"] == recipient["order"]
                                assert not {recipient["answer_id"], recipient["distractor_id"]} & {donor["answer_id"], donor["distractor_id"]}
                    baseline = {(r["id"], r["condition"]): r for r in read(task + "/test/clean.json")["records"]}
                    entry["qualifying_cells"][task] = {}
                    for policy in ["paraphrase", "balanced", "layer_random"]:
                        rows = read(task + "/test/" + policy + ".json")["records"]
                        actual = {(r["id"], r["condition"]): r for r in rows}
                        draws = summary["tasks"][task]["advantages_over_clean_selection"][policy]
                        entry["qualifying_cells"][task][policy] = {}
                        for kind in CONDITIONS[1:]:
                            for split in ["test", "replication"]:
                                for method in ["resample", "zero"]:
                                    direct, interaction = [], []
                                    def delta(key):
                                        a, b = actual[key], baseline[key]
                                        return a["baseline_logprob"]-a[method+"_logprob"]-b["baseline_logprob"]+b[method+"_logprob"]
                                    for row in rows:
                                        if row["split"] == split and row["condition"] == kind:
                                            value = delta((row["id"], kind))
                                            direct.append(value)
                                            interaction.append(value-delta((row["id"], "clean")))
                                    for metric, values in [("variant_advantage", direct), ("format_specific_advantage", interaction)]:
                                        saved = draws[split][kind][method][metric]
                                        assert saved["n"] == 64 and len(values) == 128
                                        assert abs(saved["mean"]-float(np.mean(values))) < 1e-12
                            entry["qualifying_cells"][task][policy][kind] = all(
                                draws[split][kind][method][metric]["low"] > summary["numerical_interpretation_floor"]
                                for split in ["test", "replication"] for method in ["resample", "zero"]
                                for metric in ["variant_advantage", "format_specific_advantage"])
                assert maximum == summary["maximum_control_error"] <= 2e-4
                entry["maximum_control_error"] = maximum
                entry["numerical_interpretation_floor"] = summary["numerical_interpretation_floor"]
                if prefix + "resume_validation.json" in files:
                    resume = read("resume_validation.json")
                    assert resume["all_byte_identical"] and len(resume["file_sha256"]) == resume["completed_files_preserved"]
                    for name, expected in resume["file_sha256"].items():
                        assert sha(raw(name)) == expected
                    entry["resume_validation"] = resume
            evidence.append(entry)
            summaries[run_id] = summary
            (output / (run_id + ".summary.json")).write_bytes(raw("summary.json"))
            print(run_id, json.dumps(entry))
    (output / "validation.json").write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output / "trial_log.tsv").write_text("".join(ledger), encoding="utf-8", newline="\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                        "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "format-transfer-v1"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, (model, label) in zip(axes, MODELS):
        summary = summaries[model + "-format-calibration-001"]
        for index, (kind, name, color) in enumerate(zip(CONDITIONS, ["Canonical", "Discovery variant", "Layout variant"],
                                                       ["#24769b", "#a95728", "#408353"])):
            ax.bar(np.arange(4) + (index-1)*.24, [summary[key][kind]["accuracy"] for key in
                   ["ioi-0", "lookup-4", "lookup-16", "lookup-32"]], width=.23, label=name, color=color)
        ax.axhline(.75, color="#777777", lw=1, linestyle="--")
        ax.set_xticks(range(4), ["IOI", "Lookup 4", "Lookup 16", "Lookup 32"])
        ax.set_title(label, loc="left")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Calibration accuracy (32 prompts per task/size)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Task eligibility across equivalent formats", x=.02, ha="left", fontsize=14)
    save(fig, output, "calibration")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, (model, label) in zip(axes, MODELS):
        summary = summaries[model + "-format-transfer-001"]["tasks"]["ioi"]
        for index, (split, method, color, marker) in enumerate([
            ("test", "resample", "#24769b", "o"), ("replication", "resample", "#24769b", "s"),
            ("test", "zero", "#a95728", "o"), ("replication", "zero", "#a95728", "s")]):
            values = [summary["groups"]["clean"][split][kind]["methods"][method]["logprob"] for kind in CONDITIONS]
            means = np.array([value["mean"] for value in values])
            error = np.array([[value["mean"]-value["low"] for value in values],
                              [value["high"]-value["mean"] for value in values]])
            ax.errorbar(np.arange(3) + (index-1.5)*.12, means, yerr=error, fmt=marker, color=color, capsize=3,
                        label=method.title() + " · seed " + ("82" if split == "test" else "83"))
        ax.axhline(0, color="#808080", lw=.8)
        ax.set_title(label + " · IOI", loc="left")
        ax.set_xticks(range(3), ["Canonical", "Passive", "Labeled layout"])
        ax.margins(x=.2)
    axes[0].set_ylabel("Canonical-selected group causal cost (nats)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Contribution of canonical-selected heads across formats", x=.02, ha="left", fontsize=14)
    save(fig, output, "canonical-cost")
    for policy, title in [("paraphrase", "Variant-aware"), ("balanced", "Balanced")]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for col, (model, label) in enumerate(MODELS):
            summary = summaries[model + "-format-transfer-001"]
            for row, metric in enumerate(["variant_advantage", "format_specific_advantage"]):
                ax = axes[row, col]
                for index, (split, method, color, marker) in enumerate([
                    ("test", "resample", "#24769b", "o"), ("replication", "resample", "#24769b", "s"),
                    ("test", "zero", "#a95728", "o"), ("replication", "zero", "#a95728", "s")]):
                    values = [summary["tasks"]["ioi"]["advantages_over_clean_selection"][policy][split][kind][method][metric]
                              for kind in CONDITIONS[1:]]
                    means = np.array([value["mean"] for value in values])
                    error = np.array([[value["mean"]-value["low"] for value in values],
                                      [value["high"]-value["mean"] for value in values]])
                    ax.errorbar(np.arange(2) + (index-1.5)*.12, means, yerr=error, fmt=marker, color=color, capsize=3,
                                label=method.title() + " · seed " + ("82" if split == "test" else "83"))
                ax.axhline(0, color="#808080", lw=.8)
                ax.set_title(label + " · IOI", loc="left")
                headsets = summary["tasks"]["ioi"]["selection"]["headsets"]
                if {tuple(h) for h in headsets[policy]} == {tuple(h) for h in headsets["clean"]}:
                    ax.text(.03, .92, "Identical three-head sets", transform=ax.transAxes, color="#555555", fontsize=10)
                ax.set_xticks([0, 1], ["Passive wording", "Held-out layout"])
                ax.margins(x=.25)
                if col == 0:
                    ax.set_ylabel("Causal-cost advantage (nats)" if row == 0 else "Change relative to canonical inputs (nats)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        fig.suptitle(title + " selection versus canonical-only selection", x=.02, ha="left", fontsize=14)
        save(fig, output, policy + "-transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.archives, args.output)
