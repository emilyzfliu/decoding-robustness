"""Diagnostics of token-identity readout; none is a validated replacement score."""
from contextlib import contextmanager

import numpy as np
import torch
from scipy.stats import spearmanr


def token_statistics(logits, ids, wrong_ids):
    index = torch.arange(len(ids), device=logits.device)
    own = logits[index, ids]
    wrong = logits[index, wrong_ids]
    rank = 1 + (logits > own[:, None]).sum(-1)
    wrong_rank = 1 + (logits > wrong[:, None]).sum(-1)
    scale = logits.std(-1, correction=0).clamp_min(1e-12)
    center = logits.mean(-1)
    width = logits.shape[-1]
    return {
        "top1": (rank <= 1).float(),
        "top5": (rank <= 5).float(),
        "top50": (rank <= 50).float(),
        "reciprocal_rank": rank.double().reciprocal(),
        "rank_percentile": (width - rank).double() / (width - 1),
        "own_z": ((own - center) / scale).double(),
        "permuted_top5": (wrong_rank <= 5).float(),
        "permuted_rank_percentile": (width - wrong_rank).double() / (width - 1),
        "own_minus_permuted_z": ((own - wrong) / scale).double(),
    }


@torch.inference_mode()
def evaluate_readout(inputs, ids, wrong_ids, unembedding, batch_size, v=None, o=None):
    totals = {}
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        writes = inputs[start:stop].float()
        if v is not None:
            writes = writes @ v @ o
        logits = writes @ unembedding.T
        for name, values in token_statistics(logits, ids[start:stop], wrong_ids[start:stop]).items():
            totals[name] = totals.get(name, 0.0) + values.double().sum().item()
    return {"n": len(ids), **{name: value / len(ids) for name, value in totals.items()}}


def combine(blocks):
    total = sum(row["n"] for row in blocks)
    return {"n": total, **{key: sum(row[key] * row["n"] for row in blocks) / total
                           for key in blocks[0] if key != "n"}}


def correlation(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    value = spearmanr(x, y).statistic
    return float(value) if np.isfinite(value) else None


def value_input_module(adapter, layer):
    block = adapter.blocks[layer]
    return block.attn.c_attn if adapter.kind == "gpt2" else block.self_attn.v_proj


def input_norm(adapter, layer):
    block = adapter.blocks[layer]
    return block.ln_1 if adapter.kind == "gpt2" else block.input_layernorm


def value_bias(adapter, layer, head):
    module = value_input_module(adapter, layer)
    if module.bias is None:
        return None
    start = head * adapter.head_dim
    if adapter.kind == "gpt2":
        start += 2 * adapter.hidden
    else:
        group = adapter.n_heads // adapter.model.config.num_key_value_heads
        start = (head // group) * adapter.head_dim
    return module.bias[start:start + adapter.head_dim]


@contextmanager
def capture_value_inputs(adapter):
    cache, handles = {}, []
    def hook_for(layer):
        def hook(module, args):
            cache[layer] = args[0][:, -1].detach().clone()
        return hook
    try:
        for layer in range(adapter.n_layers):
            handles.append(value_input_module(adapter, layer).register_forward_pre_hook(hook_for(layer)))
        yield cache
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def single_token_inputs(adapter, ids, batch_size):
    collected = {layer: [] for layer in range(adapter.n_layers)}
    maximum_absolute_error = 0.0
    maximum_relative_error = 0.0
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size, None]
        kwargs = {} if adapter.kind == "gpt2" else {"logits_to_keep": 1}
        with capture_value_inputs(adapter) as inputs, adapter.capture() as outputs:
            adapter.model(chunk, use_cache=False, **kwargs)
        for layer, x in inputs.items():
            collected[layer].append(x)
            # With one source position, softmax attention is exactly one for every head.
            for head in range(adapter.n_heads):
                v, _ = adapter.ov_weights(layer, head)
                bias = value_bias(adapter, layer, head)
                expected = x.float() @ v.float()
                if bias is not None:
                    expected = expected + bias.float()
                actual = outputs[layer][:, head].float()
                absolute = (expected - actual).abs().max().item()
                relative = absolute / max(actual.abs().max().item(), 1e-8)
                maximum_absolute_error = max(maximum_absolute_error, absolute)
                maximum_relative_error = max(maximum_relative_error, relative)
    return {layer: torch.cat(values) for layer, values in collected.items()}, {
        "one_token_value_max_absolute_error": maximum_absolute_error,
        "one_token_value_max_relative_error": maximum_relative_error,
    }


@torch.inference_mode()
def precision_audit(adapter, ids, unembedding, heads):
    embeddings = adapter.model.get_input_embeddings().weight
    rows = []
    for layer, head in heads:
        v, o = adapter.ov_weights(layer, head)
        logits32 = ((embeddings[ids].float() @ v.float()) @ o.float()) @ unembedding.T
        # Cast only the readout needed for this audit, then release the FP64 copy.
        logits64 = ((embeddings[ids].double() @ v.double()) @ o.double()) @ unembedding.double().T
        rank32 = 1 + (logits32 > logits32[torch.arange(len(ids), device=ids.device), ids, None]).sum(-1)
        rank64 = 1 + (logits64 > logits64[torch.arange(len(ids), device=ids.device), ids, None]).sum(-1)
        rows.append({"layer": layer, "head": head, "n": len(ids),
                     "top5_disagreements": int(((rank32 <= 5) != (rank64 <= 5)).sum()),
                     "max_rank_difference": int((rank32 - rank64).abs().max()),
                     "max_relative_logit_error": float((logits32.double() - logits64).abs().max()
                                                         / logits64.abs().max().clamp_min(1e-12))})
    return rows
