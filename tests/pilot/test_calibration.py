import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from pilot.calibration import (combine, evaluate_readout, precision_audit,
                               single_token_inputs, token_statistics)
from pilot.heads import HeadAdapter


def test_rank_readout_detects_identity_and_permuted_labels():
    ids = torch.arange(8)
    logits = 10 * torch.eye(8)
    values = token_statistics(logits, ids, ids.roll(1))
    assert torch.all(values["top1"] == 1)
    assert torch.all(values["rank_percentile"] == 1)
    assert torch.all(values["own_minus_permuted_z"] > 0)
    reversed_values = token_statistics(-logits, ids, ids.roll(1))
    assert torch.all(reversed_values["top5"] == 0)
    assert torch.all(reversed_values["rank_percentile"] == 0)


def test_top5_preserves_original_tie_rule_and_batching():
    logits = torch.tensor([[9., 7., 7., 7., 7., 7., 1.], [0., 0., 0., 0., 0., 0., 0.]])
    ids = torch.tensor([5, 6])
    values = token_statistics(logits, ids, ids.roll(1))
    expected = logits[torch.arange(2), ids] >= logits.topk(5).values[:, -1]
    torch.testing.assert_close(values["top5"].bool(), expected)
    inputs, unembedding = torch.randn(7, 5), torch.randn(11, 5)
    ids = torch.arange(7)
    a = evaluate_readout(inputs, ids, ids.roll(1), unembedding, 2)
    b = evaluate_readout(inputs, ids, ids.roll(1), unembedding, 7)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=1e-6)


def test_sample_aggregation_weights_unequal_blocks():
    assert combine([{"n": 3, "top5": 1.}, {"n": 1, "top5": 0.}]) == {"n": 4, "top5": .75}


@pytest.mark.parametrize("kind", ["gpt2", "qwen2"])
def test_value_routing_matches_actual_single_token_attention(kind):
    torch.manual_seed(7)
    if kind == "gpt2":
        model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=41))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, hidden_size=32, intermediate_size=48, vocab_size=41))
    model.eval().requires_grad_(False)
    adapter = HeadAdapter(model)
    ids = torch.tensor([1, 3, 7, 9, 12])
    inputs, sanity = single_token_inputs(adapter, ids, 3)
    assert len(inputs) == 2
    assert sanity["one_token_value_max_relative_error"] < 1e-5
    assert all(value.shape == (5, 32) for value in inputs.values())
    assert all(not module._forward_pre_hooks for module in model.modules())
    checks = precision_audit(adapter, ids, model.get_output_embeddings().weight.float(), [(0, 0), (1, 3)])
    assert all(row["top5_disagreements"] == 0 for row in checks)
    assert all(row["max_relative_logit_error"] < 1e-5 for row in checks)
    projection = adapter.projections[0]
    z = torch.randn(5, adapter.n_heads * adapter.head_dim)
    for head in range(adapter.n_heads):
        start, stop = head * adapter.head_dim, (head + 1) * adapter.head_dim
        masked = z.clone()
        masked[:, start:stop] = 0
        _, o = adapter.ov_weights(0, head)
        expected = z[:, start:stop] @ o
        actual = projection(z) - projection(masked)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
