"""Post-hoc discovery-only link to the earlier robustness pilot; no new confirmation."""
import argparse
import json
from pathlib import Path
import re

from pilot.analysis import head_statistics
from pilot.calibration import correlation
from pilot.storage import atomic_json, file_hash


def link(workspace, functional_id, pilot_id):
    functional = workspace / "runs" / functional_id
    pilot = workspace / "runs" / pilot_id
    for directory in [functional, pilot]:
        if json.loads((directory / "status.json").read_text())["status"] != "complete":
            raise ValueError("Both source runs must be complete")
    a = json.loads((functional / "manifest.json").read_text())["config"]
    b = json.loads((pilot / "manifest.json").read_text())["config"]
    if (a["model"], a["revision"]) != (b["model"], b["revision"]):
        raise ValueError("Checkpoint mismatch")
    ranking = json.loads((functional / "selection.json").read_text())["discovery_ranking"]
    earlier = {(r["layer"], r["head"]): r for r in head_statistics(pilot / "discovery")}
    joined = [{**earlier[r["layer"], r["head"]], **r} for r in ranking]
    scores = {}
    for predictor in ["functional_score", "raw_copying_score"]:
        scores[predictor] = {}
        for target in ["recovery", "noise_importance", "clean_cost"]:
            scores[predictor][target] = {
                "pooled_spearman": correlation([r[predictor] for r in joined], [r[target] for r in joined]),
                "within_layer_spearman": {str(layer): correlation([r[predictor] for r in joined if r["layer"] == layer],
                                                                   [r[target] for r in joined if r["layer"] == layer])
                                            for layer in sorted({r["layer"] for r in joined})}}
    files = [functional / "manifest.json", functional / "selection.json", pilot / "manifest.json",
             *sorted((pilot / "discovery").glob("*.json"))]
    return {"post_hoc": True, "discovery_only": True, "functional_run": functional_id,
            "analysis_source_sha256": file_hash(Path(__file__)),
            "pilot_run": pilot_id, "head_count": len(joined), "correlations": scores,
            "input_sha256": {str(p.relative_to(workspace)): file_hash(p) for p in files},
            "limitations": ["Different prompt draws; both signals use only their respective discovery split.",
                            "This analysis was added after observing GPT-2/Qwen 1.5B functional results.",
                            "Head and layer dependencies prevent treating pooled correlations as independent observations.",
                            "No p-values, confirmation test or novel robustness conclusion is supplied."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--functional-run", required=True)
    parser.add_argument("--pilot-run", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in [args.functional_run, args.pilot_run]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error("Use simple run IDs")
    if args.output.exists():
        parser.error("Choose a new output path")
    atomic_json(args.output, link(args.workspace, args.functional_run, args.pilot_run))
