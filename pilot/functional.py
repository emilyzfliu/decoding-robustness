"""Force source-token routing through a head in an otherwise unchanged task context."""
from contextlib import contextmanager
import random

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from pilot.analysis import paired_interval
from pilot.calibration import value_input_module
from pilot.data import NAMES, OBJECTS, PLACES, PREFIXES, TEMPLATES
from pilot.run import forward_scores, prepare_inputs


def assign_donors(rows, seed):
    pairs = [rows[i] for i in range(0, len(rows), 2)]
    names = [{r["answer_id"], r["distractor_id"]} for r in pairs]
    cost = np.random.default_rng(seed).uniform(size=(len(pairs), len(pairs)))
    for i in range(len(pairs)):
        for j in range(len(pairs)):
            if names[i] & names[j]:
                cost[i, j] = 1e6
    recipients, donors = linear_sum_assignment(cost)
    if any(cost[i, j] >= 1e6 for i, j in zip(recipients, donors)):
        raise ValueError("Cannot assign disjoint-name donors")
    for i, j in zip(recipients, donors):
        for order in range(2):
            rows[2 * i + order]["donor_id"] = rows[2 * j + order]["id"]


def make_functional_dataset(tokenizer, old_rows, counts=None, seeds=None):
    counts = counts or {"discovery": 16, "confirmation": 64, "replication": 64}
    seeds = seeds or {"discovery": 43, "confirmation": 44, "replication": 45}
    names = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in NAMES}
    names = {name: value[0] for name, value in names.items() if len(value) == 1}
    if len(names) < 8:
        raise ValueError("Need eight single-token names")
    used = {tuple(row["clean_ids"][row["prefix_length"]:]) for row in old_rows}
    result = []
    for split, templates in [("discovery", [0, 1]), ("confirmation", [2, 3]),
                              ("replication", [2, 3])]:
        seed = seeds[split]
        rng = random.Random(seed)
        rows = []
        for pair in range(counts[split]):
            for attempt in range(10000):
                answer, distractor = rng.sample(sorted(names), 2)
                template = rng.choice(templates)
                place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
                prefix = rng.choice(PREFIXES) + "\n\n"
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                candidates = []
                for order in [0, 1]:
                    first, second = (answer, distractor) if order == 0 else (distractor, answer)
                    text = TEMPLATES[template].replace("{a} and {b}", "{first} and {second}").format(
                        first=first, second=second, a=answer, b=distractor, place=place, obj=obj)
                    suffix = tokenizer.encode(text, add_special_tokens=False)
                    ids = prefix_ids + suffix
                    if len(ids) > 128:
                        raise ValueError("Prompt too long")
                    candidates.append({"id": f"{split}-{pair:04d}-{order}",
                         "pair_id": f"{split}-{pair:04d}", "split": split, "seed": seed,
                         "order": order, "template": template, "clean_ids": ids,
                         "prefix_length": len(prefix_ids), "answer": answer, "distractor": distractor,
                         "answer_id": names[answer], "distractor_id": names[distractor],
                         "answer_position": len(prefix_ids) + suffix.index(names[answer]),
                         "distractor_position": len(prefix_ids) + suffix.index(names[distractor]),
                         "clean_text": prefix + text})
                keys = [tuple(row["clean_ids"][row["prefix_length"]:]) for row in candidates]
                if all(key not in used for key in keys):
                    used.update(keys)
                    rows.extend(candidates)
                    break
            else:
                raise ValueError("Could not generate fresh prompts")
        assign_donors(rows, seed + 1000)
        result.extend(rows)
    return result


@contextmanager
def capture_sources(adapter, rows, width):
    cache, handles = {}, []
    def hook_for(layer):
        def hook(module, args, output):
            values = output[..., 2 * adapter.hidden:] if adapter.kind == "gpt2" else output
            values = values.reshape(len(rows), width, -1, adapter.head_dim)
            group = adapter.n_heads // values.shape[2]
            index = torch.arange(len(rows), device=values.device)
            selected = {}
            for label in ["answer", "distractor"]:
                positions = torch.tensor([width - len(row["clean_ids"]) + row[label + "_position"]
                                          for row in rows], device=values.device)
                selected[label] = values[index, positions].repeat_interleave(group, dim=1).detach().clone()
            cache[layer] = selected
        return hook
    try:
        for layer in range(adapter.n_layers):
            handles.append(value_input_module(adapter, layer).register_forward_hook(hook_for(layer)))
        yield cache
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def prepare_functional_batches(model, adapter, tokenizer, rows, batch_size):
    chunks, sources = [], {layer: {key: [] for key in ["answer", "distractor"]}
                          for layer in range(adapter.n_layers)}
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        inputs = prepare_inputs(chunk, "clean_ids", tokenizer, model.device)
        with capture_sources(adapter, chunk, inputs["input_ids"].shape[1]) as cache, adapter.capture() as natural:
            baseline = forward_scores(model, inputs, chunk)
        for layer in cache:
            for label in sources[layer]:
                sources[layer][label].append(cache[layer][label])
        chunks.append({"rows": chunk, "inputs": inputs, "baseline": baseline, "natural": natural,
                       "indices": torch.arange(start, start + len(chunk), device=model.device)})
    source_cache = {layer: {key: torch.cat(values) for key, values in fields.items()}
                    for layer, fields in sources.items()}
    by_id = {row["id"]: index for index, row in enumerate(rows)}
    for chunk in chunks:
        chunk["donors"] = torch.tensor([by_id[row["donor_id"]] for row in chunk["rows"]], device=model.device)
    return chunks, source_cache


def functional_effect(row, shuffled=False):
    prefix = "shuffled_" if shuffled else "forced_"
    return row[prefix + "answer_margin"] - row[prefix + "distractor_margin"]


def pair_values(records, measure):
    grouped = {}
    for row in records:
        grouped.setdefault(row["pair_id"], []).append(measure(row))
    if any(len(values) != 2 for values in grouped.values()):
        raise ValueError("Each inference unit must contain both source orders")
    return [sum(values) / 2 for values in grouped.values()]


def functional_summary(records):
    actual = lambda row: functional_effect(row)
    shuffled = lambda row: functional_effect(row, True)
    return {"prompt_count": len(records), "pair_count": len(records) // 2,
            "baseline_accuracy": float(np.mean([row["baseline_correct"] for row in records])),
            "baseline_margin": float(np.mean([row["baseline_margin"] for row in records])),
            "forced_answer_accuracy": float(np.mean([row["forced_answer_correct"] for row in records])),
            "forced_distractor_accuracy": float(np.mean([row["forced_distractor_correct"] for row in records])),
            "identity_contrast": paired_interval(pair_values(records, actual), 43, 4000),
            "shuffled_contrast": paired_interval(pair_values(records, shuffled), 43, 4000),
            "specificity_contrast": paired_interval(pair_values(records, lambda row: actual(row) - shuffled(row)), 43, 4000),
            "identity_by_source_order": {str(order): float(np.mean([actual(row) for row in records if row["order"] == order]))
                                         for order in [0, 1]}}
