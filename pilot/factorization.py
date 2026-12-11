from contextlib import contextmanager
import random

import numpy as np
import torch

from pilot.analysis import paired_interval
from pilot.calibration import value_input_module
from pilot.data import corrupt_prefix, digest
from pilot.functional import make_functional_dataset, pair_values
from pilot.run import prepare_inputs


def make_factorization_dataset(tokenizer, old_rows, pairs=64):
    clean = make_functional_dataset(tokenizer, old_rows,
                counts={"discovery": 0, "confirmation": pairs, "replication": pairs},
                seeds={"discovery": 48, "confirmation": 46, "replication": 47})
    rows = []
    for row in clean:
        for kind in ["token", "shuffle"]:
            prefix = row["clean_ids"][:row["prefix_length"]]
            noise_seed = int(digest([row["seed"], row["pair_id"], kind])[:16], 16)
            noise = corrupt_prefix(prefix, kind, .3, random.Random(noise_seed),
                       tokenizer.vocab_size, set(tokenizer.all_special_ids) |
                       {row["answer_id"], row["distractor_id"]})
            item = {k: v for k, v in row.items() if k != "donor_id"}
            item.update(id=row["id"] + "-" + kind, perturbation=kind,
                        noisy_ids=noise + row["clean_ids"][row["prefix_length"]:])
            rows.append(item)
    return rows


@contextmanager
def capture_values(adapter, heads):
    cache, handles = {}, []
    def hook_for(layer):
        def hook(module, args, output):
            values = output[..., 2 * adapter.hidden:] if adapter.kind == "gpt2" else output
            values = values.reshape(*values.shape[:2], -1, adapter.head_dim)
            group = adapter.n_heads // values.shape[2]
            for l, head in heads:
                if l == layer:
                    cache[l, head] = values[:, :, head // group].detach().clone()
        return hook
    try:
        for layer in sorted({l for l, _ in heads}):
            handles.append(value_input_module(adapter, layer).register_forward_hook(hook_for(layer)))
        yield cache
    finally:
        for handle in handles:
            handle.remove()


def contract(attention, values):
    return torch.matmul(attention.unsqueeze(1), values).squeeze(1)


@torch.inference_mode()
def capture_components(model, adapter, inputs, rows, heads):
    kwargs = {"use_cache": False, "output_attentions": True}
    if adapter.kind != "gpt2":
        kwargs["logits_to_keep"] = 1
    with capture_values(adapter, heads) as values, adapter.capture() as natural:
        output = model(**inputs, **kwargs)
    logits = output.logits[:, -1].float()
    ix = torch.arange(len(rows), device=logits.device)
    gold = torch.tensor([r["answer_id"] for r in rows], device=logits.device)
    other = torch.tensor([r["distractor_id"] for r in rows], device=logits.device)
    scores = {"margin": (logits[ix, gold] - logits[ix, other]).cpu().tolist(),
              "logprob": (logits[ix, gold] - logits.logsumexp(-1)).cpu().tolist(),
              "correct": (logits.argmax(-1) == gold).cpu().tolist()}
    attention = {(l, h): output.attentions[l][:, h, -1].detach().clone() for l, h in heads}
    z = {(l, h): natural[l][:, h].clone() for l, h in heads}
    error = max((contract(attention[h], values[h]) - z[h]).abs().max().item() for h in heads)
    scale = max(z[h].abs().max().item() for h in heads)
    if error > 3e-5 + 1e-5 * scale:
        raise AssertionError(f"Attention/value reconstruction failed: {error}, scale {scale}")
    return {"attention": attention, "values": values, "z": z, "scores": scores,
            "reconstruction_max_abs_error": error}


def prepare_factorization_batches(model, adapter, tokenizer, rows, heads, batch_size):
    batches = []
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset:offset + batch_size]
        inputs = {label: prepare_inputs(chunk, label + "_ids", tokenizer, model.device)
                  for label in ["clean", "noisy"]}
        if not torch.equal(inputs["clean"]["attention_mask"], inputs["noisy"]["attention_mask"]):
            raise ValueError("Clean/noisy positions are not aligned")
        components = {label: capture_components(model, adapter, inputs[label], chunk, heads)
                      for label in inputs}
        batches.append({"rows": chunk, "inputs": inputs, **components})
    return batches


def replacements(batch, heads, mode):
    if mode == "direct":
        return {h: batch["clean"]["z"][h] for h in heads}
    a_label = "clean" if mode in {"routing", "both"} else "noisy"
    v_label = "clean" if mode in {"values", "both"} else "noisy"
    if mode not in {"routing", "values", "both", "reconstruct"}:
        raise ValueError(mode)
    return {h: contract(batch[a_label]["attention"][h], batch[v_label]["values"][h]) for h in heads}


def effects(row):
    return {"noise_gap": row["clean_margin"] - row["noisy_margin"],
            **{mode + "_gain": row[mode + "_margin"] - row["noisy_margin"]
               for mode in ["routing", "values", "both", "direct"]},
            "routing_minus_values": row["routing_margin"] - row["values_margin"],
            "interaction": row["both_margin"] - row["routing_margin"] - row["values_margin"] + row["noisy_margin"],
            "clean_ablation_cost": row["clean_margin"] - row["zero_clean_margin"],
            "noisy_ablation_cost": row["noisy_margin"] - row["zero_noisy_margin"],
            "noise_importance": (row["noisy_margin"] - row["zero_noisy_margin"]) -
                                (row["clean_margin"] - row["zero_clean_margin"])}


def factorization_summary(records):
    return {"prompt_count": len(records), "pair_count": len(records) // 2,
            "effects": {key: paired_interval(pair_values(records, lambda r: effects(r)[key]), 46, 4000)
                        for key in effects(records[0])},
            "accuracy": {key: float(np.mean([r[key + "_correct"] for r in records]))
                         for key in ["clean", "noisy", "routing", "values", "both", "zero_clean", "zero_noisy"]}}
