"""Build public evidence from completed archives without exporting host metadata.

Plotting dependency: matplotlib==3.10.3. The experiment environment does not need it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(archive_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence, heads = [], []
    for run_id, label in [("gpt2-calibration-001", "GPT-2"),
                          ("qwen15-calibration-001", "Qwen 1.5B"),
                          ("qwen7-calibration-001", "Qwen 7B")]:
        path = archive_dir / (run_id + ".tar.gz")
        archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        assert archive_hash == Path(str(path) + ".sha256").read_text().split()[0]
        with tarfile.open(path) as archive:
            prefix = f"runs/{run_id}/"
            def read_bytes(name):
                return archive.extractfile(prefix + name).read()
            def read_json(name):
                return json.loads(read_bytes(name))
            manifest, status = read_json("manifest.json"), read_json("status.json")
            assert status["status"] == "complete"
            for source, expected in manifest["source_hashes"].items():
                assert hashlib.sha256(read_bytes("source/" + source)).hexdigest() == expected
            for source, expected in manifest["reference_hashes"].items():
                assert hashlib.sha256(read_bytes("reference/" + source)).hexdigest() == expected
            summary = read_json("summary.json")
            (output_dir / (run_id + ".summary.json")).write_bytes(read_bytes("summary.json"))
            config = read_json("model_config.json")
            evidence.append({"run_id": run_id, "label": label, "source_commit": manifest["git_commit"],
                             "config": manifest["config"], "sanity": read_json("sanity.json"),
                             "token_ids_sha256": hashlib.sha256(read_bytes("token_ids.json")).hexdigest(),
                             "elapsed_seconds": status["elapsed_seconds"],
                             "peak_gpu_memory_bytes": status["peak_gpu_memory_bytes"],
                             "gpu": status["gpu"], "archive_sha256": archive_hash,
                             "summary_sha256": hashlib.sha256(read_bytes("summary.json")).hexdigest(),
                             "tie_word_embeddings": config.get("tie_word_embeddings"),
                             "head_count": summary["head_count"]})
            for member in sorted(archive.getmembers(), key=lambda item: item.name):
                if member.name.startswith(prefix + "heads/") and member.name.endswith(".json"):
                    row = json.load(archive.extractfile(member))
                    heads.append({"run_id": run_id, "layer": row["layer"], "head": row["head"],
                                  "raw_512_top5": row["raw_blocks"][0]["top5"],
                                  "raw_4096_top5": row["raw_full"]["top5"],
                                  "panel_raw_top5": row["raw_panel"]["top5"],
                                  "panel_normalized_top5": row["normalized_embedding"]["top5"],
                                  "panel_context_top5": row["single_token_layer_input"]["top5"],
                                  "panel_context_permuted_top5": row["single_token_layer_input"]["permuted_top5"]})
    (output_dir / "validation.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "head_scores.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in heads), encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.hashsalt": "copying-calibration-v1"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    groups = [[r for r in heads if r["run_id"] == item["run_id"]] for item in evidence]
    labels = [item["label"] for item in evidence]
    for index, (key, label, color) in enumerate([
            ("raw_512_top5", "512 tokens", "#6d7a85"),
            ("raw_4096_top5", "4,096 tokens", "#2377a4")]):
        values = [100 * sum(row[key] == 0 for row in group) / len(group) for group in groups]
        axes[0].bar([x + (index - .5) * .32 for x in range(3)], values, .30, label=label, color=color)
    for index, (key, label, color) in enumerate([
            ("panel_raw_top5", "Raw embedding", "#6d7a85"),
            ("panel_normalized_top5", "Normalized embedding", "#2377a4"),
            ("panel_context_top5", "Single-token layer input", "#bd6330")]):
        values = [100 * sum(row[key] == 0 for row in group) / len(group) for group in groups]
        axes[1].bar([x + (index - 1) * .25 for x in range(3)], values, .23, label=label, color=color)
    for ax, title in zip(axes, ["Vocabulary sample size",
                               "Input representation (same 256-token panel)"]):
        ax.set_title(title, loc="left", fontsize=11, pad=14)
        ax.set_xticks(range(3), labels)
        ax.set_ylabel("Heads with zero top-five identity score (%)")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.16), frameon=False, fontsize=8)
    fig.suptitle("Copying-score calibration", x=.02, ha="left", fontsize=13)
    fig.savefig(output_dir / "calibration.png", dpi=180)
    fig.savefig(output_dir / "calibration.svg", metadata={"Date": None})
    svg_path = output_dir / "calibration.svg"
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
                        encoding="utf-8", newline="\n")
    plt.close(fig)
    for item in evidence:
        summary = json.loads((output_dir / (item["run_id"] + ".summary.json")).read_text())
        modes = summary["representations"]
        print(item["label"], {name: {key: modes[name]["top5"][key]
                                    for key in ["zero_heads", "distinct_scores", "maximum", "discovery_recovery_spearman"]}
                              for name in modes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.archives, args.output)
