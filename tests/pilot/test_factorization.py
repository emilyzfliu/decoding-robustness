import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from pilot.data import make_dataset
from pilot.factorization import (capture_components, effects, factorization_summary,
                                  make_factorization_dataset, replacements)
from pilot.functional import make_functional_dataset
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, prepare_inputs
from test_protocol import ToyTokenizer


def test_factorization_queries_are_fresh_and_noise_preserves_alignment():
    tokenizer = ToyTokenizer()
    original = make_dataset(tokenizer, dict(seed=42, discovery_examples=32, confirmation_examples=96,
                        max_length=128, noise_fraction=.3, perturbations=["token", "shuffle"]))
    old = original + make_functional_dataset(tokenizer, original)
    rows = make_factorization_dataset(tokenizer, old)
    assert rows == make_factorization_dataset(tokenizer, old)
    assert len(rows) == 512
    previous = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in old}
    queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in rows}
    assert len(queries) == 256 and not queries & previous
    prefixes = {}
    for row in rows:
        length = row["prefix_length"]
        assert len(row["clean_ids"]) == len(row["noisy_ids"])
        assert row["clean_ids"][length:] == row["noisy_ids"][length:]
        assert row["clean_ids"][:length] != row["noisy_ids"][:length]
        key = row["pair_id"], row["perturbation"]
        if key in prefixes:
            assert prefixes[key] == row["noisy_ids"][:length]
        prefixes[key] = row["noisy_ids"][:length]


@pytest.mark.parametrize("kind", ["gpt2", "qwen2"])
def test_attention_value_factorization_matches_eager_with_padding_and_gqa(kind):
    torch.manual_seed(19)
    if kind == "gpt2":
        config = GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=41)
        cls = GPT2LMHeadModel
    else:
        config = Qwen2Config(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           hidden_size=32, intermediate_size=48, vocab_size=41)
        cls = Qwen2ForCausalLM
    config._attn_implementation = "eager"
    model = cls(config).eval().requires_grad_(False)
    adapter = HeadAdapter(model)
    heads = [(0, 0), (0, 1), (1, 2), (1, 3)]
    rows = [{"clean_ids": [3, 5, 8, 10], "noisy_ids": [9, 5, 8, 10], "answer_id": 5, "distractor_id": 8},
            {"clean_ids": [9, 4, 7], "noisy_ids": [3, 4, 7], "answer_id": 9, "distractor_id": 4}]
    class Tokenizer:
        pad_token_id = 0
    inputs = {label: prepare_inputs(rows, label + "_ids", Tokenizer(), "cpu") for label in ["clean", "noisy"]}
    batch = {label: capture_components(model, adapter, inputs[label], rows, heads) for label in inputs}
    for label in batch:
        assert batch[label]["reconstruction_max_abs_error"] < 1e-6
        assert batch[label]["scores"] == forward_scores(model, inputs[label], rows)
        for head in heads:
            assert batch[label]["attention"][head][1, 0] == 0
    if kind == "qwen2":
        torch.testing.assert_close(batch["clean"]["values"][0, 0], batch["clean"]["values"][0, 1], rtol=0, atol=0)
    outputs = {}
    for mode in ["reconstruct", "routing", "values", "both", "direct"]:
        with adapter.intervene(heads, replacements(batch, heads, mode)):
            outputs[mode] = forward_scores(model, inputs["noisy"], rows)
    assert outputs["reconstruct"]["margin"] == pytest.approx(batch["noisy"]["scores"]["margin"], abs=1e-6)
    assert outputs["both"]["margin"] == pytest.approx(outputs["direct"]["margin"], abs=1e-6)
    identical = {"clean": batch["clean"], "noisy": batch["clean"]}
    for mode in ["reconstruct", "routing", "values", "both"]:
        for head, value in replacements(identical, heads, mode).items():
            torch.testing.assert_close(value, batch["clean"]["z"][head], rtol=1e-5, atol=1e-6)
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_factorization_contrasts_and_paired_inference():
    row = {key + "_margin": value for key, value in dict(clean=10., noisy=4., routing=6., values=7.,
                    both=9., direct=9., zero_clean=8., zero_noisy=1.).items()}
    assert effects(row) == {"noise_gap": 6., "routing_gain": 2., "values_gain": 3., "both_gain": 5.,
                "direct_gain": 5., "routing_minus_values": -1., "interaction": 0.,
                "clean_ablation_cost": 2., "noisy_ablation_cost": 3., "noise_importance": 1.}
    row.update({key + "_correct": True for key in ["clean", "noisy", "routing", "values", "both", "zero_clean", "zero_noisy"]})
    summary = factorization_summary([{**row, "pair_id": "a"}, {**row, "pair_id": "a"}])
    assert summary["effects"]["both_gain"] == {"mean": 5., "low": 5., "high": 5., "n": 1}
