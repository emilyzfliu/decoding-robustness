"""Intervene on head outputs before the attention output projection."""
from contextlib import contextmanager

import torch


class HeadAdapter:
    def __init__(self, model):
        self.model = model
        self.kind = model.config.model_type
        if self.kind == "gpt2":
            self.blocks = model.transformer.h
            self.n_heads = model.config.n_head
            self.hidden = model.config.n_embd
            self.projections = [b.attn.c_proj for b in self.blocks]
        elif self.kind in {"qwen2", "llama", "gemma2"}:
            self.blocks = model.model.layers
            self.n_heads = model.config.num_attention_heads
            self.hidden = model.config.hidden_size
            self.projections = [b.self_attn.o_proj for b in self.blocks]
        else:
            raise ValueError(f"Unsupported architecture: {self.kind}")
        self.head_dim = getattr(model.config, "head_dim", None) or self.hidden // self.n_heads
        self.n_layers = len(self.blocks)

    def ov_weights(self, layer, head):
        start, end = head * self.head_dim, (head + 1) * self.head_dim
        if self.kind == "gpt2":
            attn = self.blocks[layer].attn
            v = attn.c_attn.weight[:, 2 * self.hidden + start:2 * self.hidden + end]
            o = attn.c_proj.weight[start:end, :]
        else:
            attn = self.blocks[layer].self_attn
            groups = self.n_heads // self.model.config.num_key_value_heads
            kv_head = head // groups
            v = attn.v_proj.weight[kv_head * self.head_dim:(kv_head + 1) * self.head_dim, :].T
            o = attn.o_proj.weight[:, start:end].T
        return v, o

    @contextmanager
    def capture(self):
        cache, handles = {}, []
        def hook_for(layer):
            def capture_hook(module, args):
                cache[layer] = args[0][:, -1, :].detach().clone().reshape(-1, self.n_heads, self.head_dim)
            return capture_hook
        try:
            for layer, projection in enumerate(self.projections):
                handles.append(projection.register_forward_pre_hook(hook_for(layer)))
            yield cache
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def intervene(self, heads, replacement):
        """replacement[(layer, head)] is [batch, head_dim], or None for zero ablation."""
        by_layer, handles = {}, []
        for layer, head in heads:
            if not 0 <= layer < self.n_layers or not 0 <= head < self.n_heads:
                raise ValueError("Head index out of range")
            by_layer.setdefault(layer, []).append(head)
        def hook_for(layer, selected):
            def intervention_hook(module, args):
                value = args[0].clone()
                for head in selected:
                    start, end = head * self.head_dim, (head + 1) * self.head_dim
                    source = replacement.get((layer, head))
                    value[:, -1, start:end] = 0 if source is None else source.to(value)
                return (value,) + args[1:]
            return intervention_hook
        try:
            for layer, selected in by_layer.items():
                handles.append(self.projections[layer].register_forward_pre_hook(hook_for(layer, selected)))
            yield
        finally:
            for handle in handles:
                handle.remove()


@torch.inference_mode()
def copying_scores(adapter, token_ids, batch_size=32, k=5):
    """Raw E V_h O_h U top-k identity score, following attention-analyses.

    No normalization or bias is included. For GQA, query heads use their shared
    value projection and distinct output projection. This is a weight diagnostic.
    """
    model = adapter.model
    embeddings = model.get_input_embeddings().weight
    unembedding = model.get_output_embeddings().weight.float()
    scores = []
    for layer in range(adapter.n_layers):
        for head in range(adapter.n_heads):
            v, o = (w.float() for w in adapter.ov_weights(layer, head))
            ov_norm = ((v.T @ v) * (o @ o.T)).sum().clamp_min(0).sqrt().item()
            hits = 0
            for offset in range(0, len(token_ids), batch_size):
                ids = token_ids[offset:offset + batch_size]
                writes = embeddings[ids].float() @ v @ o
                logits = writes @ unembedding.T
                threshold = logits.topk(k, dim=-1).values[:, -1]
                own = logits[torch.arange(len(ids), device=ids.device), ids]
                hits += int((own >= threshold).sum())
            scores.append(dict(layer=layer, head=head, copying_score=hits / len(token_ids), ov_norm=ov_norm))
        print(f"Copying scores: layer {layer + 1}/{adapter.n_layers}", flush=True)
    return scores
