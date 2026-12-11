import copy

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from pilot.calibration import value_input_module
from pilot.data import make_dataset
from pilot.functional import (capture_sources, functional_summary, make_functional_dataset,
                              pair_values, prepare_functional_batches)
from pilot.heads import HeadAdapter
from pilot.run import forward_scores, prepare_inputs
from test_protocol import ToyTokenizer


def test_fresh_balanced_dataset_and_disjoint_donors():
    tokenizer = ToyTokenizer()
    old = make_dataset(tokenizer, dict(seed=42, discovery_examples=32, confirmation_examples=96,
                      max_length=128, noise_fraction=.3, perturbations=["token", "shuffle"]))
    rows = make_functional_dataset(tokenizer, old)
    assert rows == make_functional_dataset(tokenizer, old)
    old_queries = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in old}
    new_queries = [tuple(r["clean_ids"][r["prefix_length"]:]) for r in rows]
    assert len(set(new_queries)) == len(rows)
    assert not set(new_queries) & old_queries
    by_id = {r["id"]: r for r in rows}
    for row in rows:
        donor = by_id[row["donor_id"]]
        assert donor["split"] == row["split"] and donor["order"] == row["order"]
        assert not {row["answer_id"], row["distractor_id"]} & {donor["answer_id"], donor["distractor_id"]}
        assert row["clean_ids"][row["answer_position"]] == row["answer_id"]
        assert row["clean_ids"][row["distractor_position"]] == row["distractor_id"]
        assert (row["answer_position"] < row["distractor_position"]) == (row["order"] == 0)
    for split in ["discovery", "confirmation", "replication"]:
        subset = [r for r in rows if r["split"] == split]
        assert len({r["donor_id"] for r in subset}) == len(subset)
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair_id"] == b["pair_id"]
        assert a["answer_id"] == b["answer_id"] and a["distractor_id"] == b["distractor_id"]


def test_pair_bootstrap_unit_is_scenario_not_source_order():
    records = [{"pair_id": "a", "value": 0}, {"pair_id": "a", "value": 4},
               {"pair_id": "b", "value": 1}, {"pair_id": "b", "value": 3}]
    assert pair_values(records, lambda row: row["value"]) == [2, 2]
    with pytest.raises(ValueError):
        pair_values(records[:-1], lambda row: row["value"])
    enriched = []
    for i, row in enumerate(records):
        enriched.append({**row, "order": i % 2, "baseline_correct": True, "baseline_margin": 1.,
                         "forced_answer_margin": row["value"], "forced_distractor_margin": 0.,
                         "shuffled_answer_margin": 1., "shuffled_distractor_margin": 0.,
                         "forced_answer_correct": True, "forced_distractor_correct": False})
    result = functional_summary(enriched)
    assert result["identity_contrast"]["low"] == result["identity_contrast"]["high"] == 2
    assert result["specificity_contrast"]["mean"] == 1


@pytest.mark.parametrize("kind", ["gpt2", "qwen2"])
def test_source_capture_respects_padding_and_includes_value_bias(kind):
    torch.manual_seed(11)
    if kind == "gpt2":
        model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=41))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, hidden_size=32, intermediate_size=48, vocab_size=41))
    model.eval().requires_grad_(False)
    adapter = HeadAdapter(model)
    for layer in range(2):
        with torch.no_grad():
            value_input_module(adapter, layer).bias.fill_(.13)
    rows = [{"id": "a", "donor_id": "b", "clean_ids": [3, 5, 8, 10],
             "answer_position": 1, "distractor_position": 2, "answer_id": 5, "distractor_id": 8},
            {"id": "b", "donor_id": "a", "clean_ids": [9, 4, 7],
             "answer_position": 0, "distractor_position": 1, "answer_id": 9, "distractor_id": 4}]
    class Tokenizer:
        pad_token_id = 0
    inputs = prepare_inputs(rows, "clean_ids", Tokenizer(), "cpu")
    raw = {}
    handles = []
    for layer in range(2):
        def collect(module, args, output, layer=layer):
            raw[layer] = output.detach().clone()
        handles.append(value_input_module(adapter, layer).register_forward_hook(collect))
    with torch.inference_mode(), capture_sources(adapter, rows, 4) as sources:
        model(**inputs)
    for handle in handles:
        handle.remove()
    for layer in range(2):
        for i, row in enumerate(rows):
            for key in ["answer", "distractor"]:
                position = 4 - len(row["clean_ids"]) + row[key + "_position"]
                values = raw[layer][i, position]
                values = values[-32:] if kind == "gpt2" else values
                for head in range(4):
                    value_head = head if kind == "gpt2" else head // 2
                    torch.testing.assert_close(sources[layer][key][i, head], values[value_head * 8:(value_head + 1) * 8], rtol=0, atol=0)
    batches, cache = prepare_functional_batches(model, adapter, Tokenizer(), rows, 2)
    batch = batches[0]
    assert batch["donors"].tolist() == [1, 0]
    head = (1, 2)
    with adapter.intervene([head], {head: batch["natural"][1][:, 2]}):
        restored = forward_scores(model, inputs, rows)
    assert restored == batch["baseline"]
    replacement = cache[1]["answer"][:, 2]
    with adapter.intervene([head], {head: replacement}), adapter.capture() as changed:
        result_a = forward_scores(model, inputs, rows)
    torch.testing.assert_close(changed[1][:, 2], replacement, rtol=0, atol=0)
    with adapter.intervene([head], {head: replacement}):
        result_b = forward_scores(model, inputs, rows)
    assert result_a == result_b
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
