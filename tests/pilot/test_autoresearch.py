import copy
import json

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from pilot.autoresearch.cache import cached_scores, prepare_batches, validate_intervention
from pilot.autoresearch.data import donor_indices, make_calibration, make_transfer
from pilot.autoresearch.evaluate import summarize_task
from pilot.autoresearch.run import choose_size
from pilot.autoresearch.selector import choose_candidate, random_control, select_heads
from pilot.data import make_dataset
from pilot.heads import HeadAdapter
from test_protocol import ToyTokenizer


def test_transfer_data_separation_evidence_and_discovery_donors():
    tokenizer = ToyTokenizer()
    old = make_dataset(tokenizer, dict(seed=42, discovery_examples=32, confirmation_examples=96,
                        max_length=128, noise_fraction=.3, perturbations=["token", "shuffle"]))
    calibration = make_calibration(tokenizer, old)
    rows = make_transfer(tokenizer, old + calibration, 16)
    assert rows == make_transfer(tokenizer, old + calibration, 16)
    previous = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in old + calibration}
    queries = [tuple(r["clean_ids"][r["prefix_length"]:]) for r in rows]
    assert len(set(queries)) == len(rows) == 384
    assert not set(queries) & previous
    assert len({r["id"] for r in rows}) == len(rows)
    for task in ["ioi", "lookup"]:
        bank = [r for r in rows if r["task"] == task and r["split"] == "discovery"]
        recipients = [r for r in rows if r["task"] == task]
        for row, index in zip(recipients, donor_indices(recipients, bank)):
            donor = bank[index]
            assert donor["split"] == "discovery" and donor["order"] == row["order"]
            assert not {row["answer_id"], row["distractor_id"]} & {donor["answer_id"], donor["distractor_id"]}
    for row in rows:
        p = row["prefix_length"]
        for kind in ["token", "shuffle"]:
            assert len(row[kind + "_ids"]) == len(row["clean_ids"])
            assert row[kind + "_ids"][p:] == row["clean_ids"][p:]
            assert row[kind + "_ids"] != row["clean_ids"]
        if row["task"] == "lookup":
            registry = dict(row["registry"])
            assert len(registry) == 16 and registry[row["target_key"]] == row["answer"]


@pytest.mark.parametrize("kind", ["gpt2", "qwen2"])
def test_cached_interventions_match_dense_and_do_not_mutate_prefix(kind):
    torch.manual_seed(21)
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
    class Tokenizer:
        pad_token_id = 0
    rows = [{"clean_ids": [3, 5, 8, 10], "answer_id": 5, "distractor_id": 8},
            {"clean_ids": [9, 4, 7], "answer_id": 9, "distractor_id": 4}]
    batch = prepare_batches(model, adapter, Tokenizer(), rows, "clean", 2)[0]
    before = [[value.clone() for value in layer] for layer in batch["past"]]
    heads = [(0, 1), (1, 2)]
    for replacement in [{}, {h: batch["natural"][h[0]][[1, 0], h[1]] for h in heads}]:
        assert validate_intervention(model, adapter, batch, heads, replacement) < 1e-6
    for saved, layer in zip(before, batch["past"]):
        for expected, actual in zip(saved, layer):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    assert cached_scores(model, batch) == batch["baseline"]
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_selection_has_no_test_metric_and_keeps_all_declared_trials():
    ranking = [{"layer": 0, "head": h, "clean": c, "token": n}
               for h, c, n in [(0, 4, 0), (1, 3, 1), (2, 2, 2), (3, 1, 3), (4, 0, 4), (5, -1, -1)]]
    assert select_heads(ranking, "clean") == [(0, 0), (0, 1), (0, 2)]
    assert select_heads(ranking, "token") == [(0, 4), (0, 3), (0, 2)]
    assert select_heads(ranking, "balanced") == [(0, 2), (0, 1), (0, 3)]
    control = random_control(ranking, select_heads(ranking, "clean"))
    assert not set(control) & set(select_heads(ranking, "clean")) and len(set(control)) == 3
    scores = {"clean": {"clean_cost": 1., "token_cost": .2},
              "token": {"clean_cost": .5, "token_cost": 10.},
              "balanced": {"clean_cost": .9, "token_cost": .4}}
    assert choose_candidate(scores)[0] == "balanced"
    scores["balanced"]["clean_cost"] = .7
    assert choose_candidate(scores)[0] == "clean"
    with pytest.raises(ValueError):
        select_heads(ranking, "test")


def test_calibration_uses_both_models_and_predeclared_clean_gate():
    a = {f"lookup-{n}": {"clean": {"accuracy": 1.}} for n in [4, 16, 32]}
    b = copy.deepcopy(a)
    b["lookup-32"]["clean"]["accuracy"] = .5
    assert choose_size([a, b]) == 16
    for n in [4, 16]:
        b[f"lookup-{n}"]["clean"]["accuracy"] = .5
    with pytest.raises(ValueError):
        choose_size([a, b])


@pytest.mark.parametrize("conditions,alternative", [(("clean", "token", "shuffle"), "token"),
                                                   (("clean", "paraphrase", "layout"), "paraphrase")])
def test_relative_improvement_does_not_imply_a_direct_advantage(tmp_path, conditions, alternative):
    directory = tmp_path / "test"
    directory.mkdir()
    for name in ["clean", alternative, "balanced", "layer_random"]:
        rows = []
        for split in ["test", "replication"]:
            for condition in conditions:
                for pair in [0, 1]:
                    for order in [0, 1]:
                        baseline_logprob = -.1 if condition == "clean" else -.2
                        baseline_correct = not (split == "test" and condition != "clean" and pair == 1 and order == 0)
                        loss = (2. if condition == "clean" else 1.5) if name in {"clean", "balanced"} else 0.
                        if name == alternative:
                            loss = 1.
                        row = {"id": f"{split}-{pair}-{order}", "pair_id": f"{split}-{pair}",
                               "split": split, "condition": condition, "baseline_logprob": baseline_logprob,
                               "baseline_margin": 1., "baseline_correct": baseline_correct}
                        for method in ["resample", "zero"]:
                            row.update({method + "_logprob": baseline_logprob-loss,
                                        method + "_margin": 1.-loss, method + "_correct": False})
                        rows.append(row)
        (directory / (name + ".json")).write_text(json.dumps({"records": rows, "maximum_control_error": 0.}))
    result = summarize_task(tmp_path, {}, conditions, (alternative, "balanced", "layer_random"))
    for split in ["test", "replication"]:
        for condition in conditions[1:]:
            for method in ["resample", "zero"]:
                gaps = result["advantages_over_clean_selection"][alternative][split][condition][method]
                assert gaps["noisy_advantage"]["mean"] == pytest.approx(-.5)
                assert gaps["noise_specific_advantage"]["mean"] == pytest.approx(.5)
                assert gaps["noisy_advantage"]["n"] == 2
                assert gaps["unchanged_correct_advantage"]["n"] == (1 if split == "test" else 2)
                assert gaps["degraded_advantage"]["n"] == (1 if split == "test" else 0)
                if split == "replication":
                    assert gaps["degraded_advantage"]["mean"] is None
