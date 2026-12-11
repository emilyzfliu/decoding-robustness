import copy
import re

import pytest

from pilot.autoresearch.data import donor_indices
from pilot.autoresearch.formats import (CONDITIONS, calibration_gate, choose_candidate,
    make_calibration, make_transfer, scenario_key, select_heads)
from pilot.data import make_dataset
from test_protocol import ToyTokenizer


def test_format_meaning_pairing_freshness_and_discovery_donors():
    tokenizer = ToyTokenizer()
    previous = make_dataset(tokenizer, dict(seed=42, discovery_examples=32, confirmation_examples=96,
        max_length=128, noise_fraction=.3, perturbations=["token", "shuffle"]))
    calibration = make_calibration(tokenizer, previous)
    rows = make_transfer(tokenizer, previous + calibration, {"ioi": 0, "lookup": 16})
    assert rows == make_transfer(tokenizer, previous + calibration, {"ioi": 0, "lookup": 16})
    assert len(rows) == 768 and len(calibration) == 128
    old_scenarios = {scenario_key(r) for r in previous + calibration}
    pairs, queries = {}, set()
    for row in rows:
        key = scenario_key(row)
        assert key == row["scenario_key"] and key not in old_scenarios
        pairs.setdefault(key, []).append(row)
        prefix = row["clean_ids"][:row["prefix_length"]]
        assert len({row[kind + "_ids"][-1] for kind in CONDITIONS}) == 1
        for kind in CONDITIONS:
            assert row[kind + "_ids"][:row["prefix_length"]] == prefix
            query = tuple(row[kind + "_ids"][row["prefix_length"]:])
            assert query not in queries
            queries.add(query)
        assert "token_ids" not in row and "shuffle_ids" not in row
        if row["task"] == "ioi":
            event = row["event"]
            assert event["giver"] == row["distractor"] and event["recipient"] == row["answer"]
            assert f" by {event['giver']} to" in row["paraphrase_text"]
            assert f"Event: {event['giver']} {event['verb']} a {event['object']} to" in row["layout_text"]
            for kind in CONDITIONS:
                assert row[kind + "_text"].count(row["answer"]) == 1
                assert row[kind + "_text"].count(row["distractor"]) == 2
        else:
            declared = dict(row["registry"])
            paraphrase = {int(key): name for key, name in re.findall(r"ID (\d+) = (\w+)", row["paraphrase_text"])}
            layout = {int(key): name for name, key in re.findall(r"Name: (\w+) \| ID: (\d+)", row["layout_text"])}
            assert declared == paraphrase == layout and len(declared) == 16
            assert declared[row["target_key"]] == row["answer"]
            assert all(row[kind + "_text"].endswith(f"ID {row['target_key']}:") for kind in CONDITIONS)
    assert all(len(pair) == 2 and {r["order"] for r in pair} == {0, 1}
               and len({r["split"] for r in pair}) == 1 for pair in pairs.values())
    for task in ["ioi", "lookup"]:
        bank = [r for r in rows if r["task"] == task and r["split"] == "discovery"]
        chosen = [r for r in rows if r["task"] == task]
        for recipient, index in zip(chosen, donor_indices(chosen, bank)):
            donor = bank[index]
            assert donor["order"] == recipient["order"] and donor["split"] == "discovery"
            assert not {recipient["answer_id"], recipient["distractor_id"]} & {donor["answer_id"], donor["distractor_id"]}


def test_format_calibration_excludes_tasks_without_tuning_the_gap():
    a = {key: {kind: {"accuracy": 1.} for kind in CONDITIONS}
         for key in ["ioi-0", "lookup-4", "lookup-16", "lookup-32"]}
    b = copy.deepcopy(a)
    b["lookup-32"]["layout"]["accuracy"] = .5
    assert calibration_gate([a, b]) == {"ioi": 0, "lookup": 16}
    b["ioi-0"]["paraphrase"]["accuracy"] = .5
    assert calibration_gate([a, b]) == {"lookup": 16}
    for size in [4, 16]:
        b[f"lookup-{size}"]["clean"]["accuracy"] = .5
    with pytest.raises(ValueError, match="Neither task"):
        calibration_gate([a, b])


def test_format_selection_preserves_clean_gate_and_tie_break():
    ranking = [{"layer": 0, "head": head, "clean": clean, "paraphrase": variant}
        for head, clean, variant in [(0, 4, 0), (1, 3, 1), (2, 2, 2), (3, 1, 3), (4, 0, 4)]]
    assert select_heads(ranking, "paraphrase") == [(0, 4), (0, 3), (0, 2)]
    assert select_heads(ranking, "balanced") == [(0, 2), (0, 1), (0, 3)]
    scores = {name: {"clean_cost": 1., "paraphrase_cost": .5} for name in ["clean", "paraphrase", "balanced"]}
    assert choose_candidate(scores)[0] == "clean"
    scores["paraphrase"] = {"clean_cost": .7, "paraphrase_cost": 5.}
    assert choose_candidate(scores)[0] == "clean"
    scores["balanced"] = {"clean_cost": .9, "paraphrase_cost": .8}
    assert choose_candidate(scores)[0] == "balanced"
    with pytest.raises(ValueError):
        select_heads(ranking, "layout")
