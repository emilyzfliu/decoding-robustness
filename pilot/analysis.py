"""Exploratory paired estimates; prompts, not heads, are bootstrap units."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pilot.storage import atomic_json


def effect(row, method="zero"):
    return ((row["noisy_margin"] - row[f"{method}_noisy_margin"])
            - (row["clean_margin"] - row[f"{method}_clean_margin"]))


def paired_interval(values, seed=0, draws=2000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": None, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(mean=float(values.mean()), low=float(lo), high=float(hi), n=len(values))


def head_statistics(directory):
    values = []
    for path in sorted(Path(directory).glob("*.json")):
        records = json.loads(path.read_text())
        if not records:
            continue
        head = records[0]["heads"]
        if len(head) != 1:
            continue
        clean_cost = np.mean([r["clean_margin"] - r["zero_clean_margin"] for r in records])
        values.append(dict(layer=head[0][0], head=head[0][1],
                           recovery=float(np.mean([r["patch_margin"] - r["noisy_margin"] for r in records])),
                           clean_cost=float(clean_cost),
                           noise_importance=float(np.mean([effect(r) for r in records]))))
    return values


def select_heads(scores, discovery, k):
    by_id = {(r["layer"], r["head"]): r for r in discovery}
    candidates = [{**s, **by_id[(s["layer"], s["head"])]} for s in scores if (s["layer"], s["head"]) in by_id]
    if len(candidates) < 2 * k:
        raise ValueError("Need enough discovery heads for distinct controls")
    selected = sorted(candidates, key=lambda r: (-r["copying_score"], r["layer"], r["head"]))[:k]
    controls, reserved = [], {(r["layer"], r["head"]) for r in selected}
    for head in selected:
        pool = [r for r in candidates if r["layer"] == head["layer"] and (r["layer"], r["head"]) not in reserved]
        if not pool:
            raise ValueError("Not enough within-layer controls; reduce selected_heads")
        # Both covariates come from weights or discovery data, never confirmation data.
        scale = np.std([r["clean_cost"] for r in pool + [head]]) + 1e-8
        def distance(r):
            return abs(np.log((r["ov_norm"] + 1e-8) / (head["ov_norm"] + 1e-8))) + abs(r["clean_cost"] - head["clean_cost"]) / scale
        control = min(pool, key=lambda r: (distance(r), r["head"]))
        controls.append(control)
        reserved.add((control["layer"], control["head"]))
    recovery = sorted(candidates, key=lambda r: (-r["recovery"], r["layer"], r["head"]))[:k]
    importance = sorted(candidates, key=lambda r: (-abs(r["clean_cost"]), r["layer"], r["head"]))[:k]
    pairs = [{"copying": a, "control": b} for a, b in zip(selected, controls)]
    groups = {name: [(r["layer"], r["head"]) for r in heads] for name, heads in
              [("copying", selected), ("matched", controls), ("recovery", recovery), ("clean_importance", importance)]}
    return {"groups": groups, "matched_pairs": pairs,
            "note": "Matching is approximate; inspect balance before interpreting a copying-specific effect."}


def summarize(run_dir, config):
    run_dir = Path(run_dir)
    discovery = head_statistics(run_dir / "discovery")
    selection = json.loads((run_dir / "selection.json").read_text())
    rows = {p.stem: json.loads(p.read_text()) for p in sorted((run_dir / "confirmation").glob("*.json"))}
    output = {"exploratory": True, "groups": {}, "copying_minus_matched": {}, "matched_pairs": selection["matched_pairs"]}
    for name, records in rows.items():
        output["groups"][name] = {}
        for kind in config["perturbations"]:
            subset = [r for r in records if r["perturbation"] == kind]
            output["groups"][name][kind] = {
                "clean_accuracy": float(np.mean([r["clean_correct"] for r in subset])),
                "noisy_accuracy": float(np.mean([r["noisy_correct"] for r in subset])),
                "clean_margin": float(np.mean([r["clean_margin"] for r in subset])),
                "noisy_margin": float(np.mean([r["noisy_margin"] for r in subset])),
                "corruption_gap": paired_interval([r["clean_margin"] - r["noisy_margin"] for r in subset], config["seed"]),
                "patch_gain": paired_interval([r["patch_margin"] - r["noisy_margin"] for r in subset], config["seed"]),
                "zero_noise_importance": paired_interval([effect(r) for r in subset], config["seed"]),
                "mean_noise_importance": paired_interval([effect(r, "mean") for r in subset], config["seed"]),
            }
    if "group_copying" in rows and "group_matched" in rows:
        matched = {r["id"]: r for r in rows["group_matched"]}
        for kind in config["perturbations"]:
            output["copying_minus_matched"][kind] = {
                method: paired_interval([effect(r, method) - effect(matched[r["id"]], method)
                                         for r in rows["group_copying"] if r["perturbation"] == kind], config["seed"])
                for method in ["zero", "mean"]}
    output["discovery_head_count"] = len(discovery)
    scores = {(r["layer"], r["head"]): r for r in json.loads((run_dir / "copying_scores.json").read_text())}
    x = [scores[r["layer"], r["head"]]["copying_score"] for r in discovery]
    y = [r["recovery"] for r in discovery]
    correlation = spearmanr(x, y).statistic if len(set(x)) > 1 and len(set(y)) > 1 else None
    output["discovery_copying_recovery_spearman"] = float(correlation) if correlation is not None and np.isfinite(correlation) else None
    output["distinct_discovery_copying_scores"] = len(set(x))
    output["limitations"] = ["Single synthetic IOI task; noise only in irrelevant prefix.",
                             "Only final-position head outputs are intervened on.",
                             "Mean-ablation donors and head selection use discovery split only.",
                             "Confirmation has held-out templates; shuffle is held out from discovery.",
                             "Intervals condition on selected heads and one model; no population-of-models inference.",
                             "Copying score ignores normalization and biases; not proof of a copying mechanism."]
    atomic_json(run_dir / "summary.json", output)
    return output
