import torch
from transformers import DynamicCache

from pilot.run import forward_scores, prepare_inputs


@torch.inference_mode()
def cached_scores(model, batch):
    past = batch["past"]
    if model.config.model_type != "gpt2":
        past = DynamicCache.from_legacy_cache(past)
    inputs = batch["inputs"]
    kwargs = {"input_ids": inputs["input_ids"][:, -1:],
              "attention_mask": inputs["attention_mask"],
              "position_ids": inputs["position_ids"][:, -1:], "past_key_values": past}
    if model.config.model_type != "gpt2":
        kwargs["cache_position"] = torch.tensor([inputs["input_ids"].shape[1] - 1], device=model.device)
    return forward_scores(model, kwargs, batch["rows"])


def score_error(a, b):
    return max(abs(x - y) for key in ["margin", "logprob"] for x, y in zip(a[key], b[key]))


@torch.inference_mode()
def prepare_batches(model, adapter, tokenizer, rows, condition, batch_size=8):
    batches = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        inputs = prepare_inputs(chunk, condition + "_ids", tokenizer, model.device)
        kwargs = {key: value[:, :-1] for key, value in inputs.items()}
        kwargs["use_cache"] = True
        if adapter.kind != "gpt2":
            kwargs["logits_to_keep"] = 1
        prefix = model(**kwargs).past_key_values
        past = prefix.to_legacy_cache() if hasattr(prefix, "to_legacy_cache") else prefix
        batch = {"rows": chunk, "inputs": inputs, "past": past}
        with adapter.capture() as natural:
            batch["baseline"] = cached_scores(model, batch)
        batch["natural"] = natural
        full = forward_scores(model, inputs, chunk)
        error = score_error(full, batch["baseline"])
        if error > 2e-4 or full["correct"] != batch["baseline"]["correct"]:
            raise AssertionError(f"Cached baseline disagrees with full forward: {error}")
        batch["cache_error"] = error
        batches.append(batch)
    return batches


def natural_bank(batches, n_layers):
    return {layer: torch.cat([batch["natural"][layer] for batch in batches]) for layer in range(n_layers)}


def validate_intervention(model, adapter, batch, heads, replacement):
    with adapter.intervene(heads, replacement):
        dense = forward_scores(model, batch["inputs"], batch["rows"])
    with adapter.intervene(heads, replacement):
        cached = cached_scores(model, batch)
    error = score_error(dense, cached)
    if error > 2e-4 or dense["correct"] != cached["correct"]:
        raise AssertionError(f"Cached intervention disagrees with full forward: {error}")
    restored = {(l, h): batch["natural"][l][:, h] for l, h in heads}
    with adapter.intervene(heads, restored):
        noop = cached_scores(model, batch)
    noop_error = score_error(noop, batch["baseline"])
    if noop_error > 2e-4:
        raise AssertionError(f"No-op changed predictions: {noop_error}")
    return max(error, noop_error, batch["cache_error"])
