import json
import math
import time

import numpy as np

from pilot.analysis import paired_interval
from pilot.autoresearch.cache import cached_scores, score_error, validate_intervention
from pilot.autoresearch.data import donor_indices
from pilot.functional import pair_values
from pilot.storage import atomic_json


def cost(row, method="resample", metric="logprob"):
    if metric == "probability":
        return math.exp(row["baseline_logprob"]) - math.exp(row[method + "_logprob"])
    return row["baseline_" + metric] - row[method + "_" + metric]


def measure(model, adapter, batches, banks, bank_rows, headsets, directory, methods):
    directory.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] + ":" + kind for kind, chunks in batches.items() for b in chunks for r in b["rows"]]
    for index, (name, heads) in enumerate(headsets.items(), 1):
        path = directory / (name + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["ids"] != ids or saved["heads"] != [list(h) for h in heads] or saved["methods"] != methods:
                raise ValueError(f"Completed checkpoint changed: {path}")
            continue
        records, maximum_error, started = [], 0., time.monotonic()
        for kind, chunks in batches.items():
            for b_index, batch in enumerate(chunks):
                donors = donor_indices(batch["rows"], bank_rows)
                replacement = {(l, h): banks[kind][l][donors, h] for l, h in heads}
                if b_index == 0:
                    if len(heads) > 1 or heads[0][1] == 0:
                        maximum_error = max(maximum_error, validate_intervention(model, adapter, batch, heads, replacement))
                        if "zero" in methods:
                            maximum_error = max(maximum_error, validate_intervention(model, adapter, batch, heads, {}))
                    else:
                        restored = {(l, h): batch["natural"][l][:, h] for l, h in heads}
                        with adapter.intervene(heads, restored):
                            maximum_error = max(maximum_error, score_error(cached_scores(model, batch), batch["baseline"]))
                maximum_error = max(maximum_error, batch["cache_error"])
                if maximum_error > 2e-4:
                    raise AssertionError("Numerical control failed")
                outputs = {"baseline": batch["baseline"]}
                for method in methods:
                    with adapter.intervene(heads, replacement if method == "resample" else {}):
                        outputs[method] = cached_scores(model, batch)
                for i, row in enumerate(batch["rows"]):
                    record = {key: row[key] for key in ["id", "pair_id", "task", "split", "seed", "order"]}
                    record.update(condition=kind, donor_id=bank_rows[donors[i]]["id"])
                    for label, scores in outputs.items():
                        record.update({label + "_" + key: values[i] for key, values in scores.items()})
                    records.append(record)
        atomic_json(path, {"ids": ids, "heads": heads, "methods": methods,
                           "records": records, "maximum_control_error": maximum_error})
        if len(headsets) < 20 or index % 28 == 0 or index == len(headsets):
            print(f"{directory.parent.name}/{directory.name}: {index}/{len(headsets)} {name} ({time.monotonic()-started:.1f}s)", flush=True)


def read_discovery(directory, conditions=("clean", "token")):
    ranking = []
    for path in sorted(directory.glob("*.json")):
        result = json.loads(path.read_text())
        l, h = result["heads"][0]
        ranking.append({"layer": l, "head": h, **{kind: float(np.mean(pair_values(
                          [r for r in result["records"] if r["condition"] == kind], cost)))
                          for kind in conditions}})
    return ranking


def validation_scores(directory, policies, conditions=("clean", "token")):
    return {name: {kind + "_cost": float(np.mean(pair_values(
                [r for r in json.loads((directory / (name + ".json")).read_text())["records"]
                 if r["condition"] == kind], cost))) for kind in conditions}
            for name in policies}


def summarize_task(directory, selection, conditions=("clean", "token", "shuffle"),
                   alternatives=("token", "balanced", "layer_random")):
    raw = {p.stem: json.loads(p.read_text()) for p in (directory / "test").glob("*.json")}
    summaries, gaps = {}, {}
    for name, result in raw.items():
        summaries[name] = {}
        for split in ["test", "replication"]:
            summaries[name][split] = {}
            for kind in conditions:
                rows = [r for r in result["records"] if r["split"] == split and r["condition"] == kind]
                summaries[name][split][kind] = {
                    "pairs": len(rows) // 2,
                    "baseline_accuracy": float(np.mean([r["baseline_correct"] for r in rows])),
                    "baseline_mean_answer_probability": float(np.mean([math.exp(r["baseline_logprob"]) for r in rows])),
                    "methods": {method: {metric: paired_interval(pair_values(rows, lambda r: cost(r, method, metric)), 60, 4000)
                        for metric in ["logprob", "probability", "correct", "margin"]}
                        for method in ["resample", "zero"]}}
    baseline = {(r["id"], r["condition"]): r for r in raw["clean"]["records"]}
    for name in alternatives:
        gaps[name] = {}
        for split in ["test", "replication"]:
            gaps[name][split] = {}
            selected = [r for r in raw[name]["records"] if r["split"] == split]
            by_id = {(r["id"], r["condition"]): r for r in selected}
            for kind in conditions[1:]:
                rows = [r for r in selected if r["condition"] == kind]
                paired = {}
                for r in rows:
                    paired.setdefault(r["pair_id"], []).append(r)
                unchanged = {pair for pair, members in paired.items() if all(
                    baseline[r["id"], "clean"]["baseline_correct"] and r["baseline_correct"] for r in members)}
                degraded = {pair for pair, members in paired.items() if any(
                    baseline[r["id"], "clean"]["baseline_correct"] and not r["baseline_correct"] for r in members)}
                intervals = {}
                for method in ["resample", "zero"]:
                    def delta(r, condition):
                        return cost(by_id[r["id"], condition], method) - cost(baseline[r["id"], condition], method)
                    intervals[method] = {
                        "noisy_advantage": paired_interval(pair_values(rows, lambda r: delta(r, kind)), 60, 4000),
                        "noise_specific_advantage": paired_interval(pair_values(rows, lambda r: delta(r, kind)-delta(r, "clean")), 60, 4000),
                        "unchanged_correct_advantage": paired_interval(pair_values([r for r in rows if r["pair_id"] in unchanged], lambda r: delta(r, kind)), 60, 4000),
                        "degraded_advantage": paired_interval(pair_values([r for r in rows if r["pair_id"] in degraded], lambda r: delta(r, kind)), 60, 4000)}
                gaps[name][split][kind] = intervals
    return {"selection": selection, "groups": summaries, "advantages_over_clean_selection": gaps,
            "maximum_control_error": max(r["maximum_control_error"] for r in raw.values())}
