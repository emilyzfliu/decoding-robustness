import random
import re

from pilot.autoresearch.data import make_lookup, names_for
from pilot.data import NAMES, OBJECTS, PLACES, PREFIXES, TEMPLATES, digest


CONDITIONS = ("clean", "paraphrase", "layout")
POLICIES = ("clean", "paraphrase", "balanced")
CALIBRATION = [("calibration", 70, 16)]
SPLITS = [("discovery", 80, 32), ("validation", 81, 32),
          ("test", 82, 64), ("replication", 83, 64)]
PAST_PARTICIPLE = {"gave": "given", "handed": "handed", "passed": "passed"}


def event_parts(row):
    clean = row["clean_text"].split("\n\n", 1)[1]
    match = re.search(r"\b(" + "|".join(NAMES) + r") (gave|handed|passed) a (" +
                      "|".join(OBJECTS) + r") to$", clean)
    if match is None or match.group(1) != row["distractor"]:
        raise ValueError("IOI giver does not match the recorded distractor")
    place = re.search(r"\bthe (" + "|".join(PLACES) + r")\b", clean).group(1)
    return clean, match, place


def scenario_key(row):
    if "registry" in row:
        return digest(["lookup", sorted(row["registry"]), row["target_key"]])
    _, match, place = event_parts(row)
    giver, verb, obj = match.groups()
    return digest(["ioi", row["answer"], giver, place, obj, verb])


def make_ioi(tokenizer, previous, splits):
    names, rows = names_for(tokenizer), []
    used, queries = {scenario_key(row) for row in previous}, previous_queries(previous)
    for split, seed, count in splits:
        rng = random.Random(seed)
        for index in range(count):
            for attempt in range(10000):
                answer, giver = rng.sample(sorted(names), 2)
                template = rng.choice([0, 1] if split == "discovery" else [2, 3])
                place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
                prefix = rng.choice(PREFIXES) + "\n\n"
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                candidates = []
                for order in [0, 1]:
                    first, second = (answer, giver) if order == 0 else (giver, answer)
                    text = TEMPLATES[template].replace("{a} and {b}", "{first} and {second}").format(
                        first=first, second=second, a=answer, b=giver, place=place, obj=obj)
                    suffix = tokenizer.encode(text, add_special_tokens=False)
                    candidates.append({"id": f"ioi-{split}-{index:04d}-{order}",
                        "pair_id": f"ioi-{split}-{index:04d}", "task": "ioi", "split": split,
                        "seed": seed, "order": order, "records": 0, "template": template,
                        "clean_ids": prefix_ids + suffix, "prefix_length": len(prefix_ids),
                        "clean_text": prefix + text, "answer": answer, "distractor": giver,
                        "answer_id": names[answer], "distractor_id": names[giver]})
                key = scenario_key(candidates[0])
                if key not in used and all(tuple(r["clean_ids"][len(prefix_ids):]) not in queries for r in candidates):
                    used.add(key)
                    queries.update(tuple(r["clean_ids"][len(prefix_ids):]) for r in candidates)
                    rows.extend(candidates)
                    break
            else:
                raise ValueError("Could not generate fresh semantic scenarios")
    return rows


def previous_queries(rows):
    queries = set()
    for row in rows:
        length = row["prefix_length"]
        for kind in CONDITIONS:
            if kind + "_ids" in row:
                queries.add(tuple(row[kind + "_ids"][length:]))
    return queries


def add_formats(tokenizer, rows, previous):
    used, scenarios = previous_queries(previous), {scenario_key(r) for r in previous}
    current_scenarios = {}
    for row in rows:
        prefix = row["clean_text"].split("\n\n", 1)[0] + "\n\n"
        clean = row["clean_text"][len(prefix):]
        if row["task"] == "ioi":
            _, match, place = event_parts(row)
            giver, verb, obj = match.groups()
            first, second = (row["answer"], giver) if row["order"] == 0 else (giver, row["answer"])
            paraphrase = clean[:match.start()] + f"a {obj} was {PAST_PARTICIPLE[verb]} by {giver} to"
            layout = f"People at the {place}: {first} and {second}.\nEvent: {giver} {verb} a {obj} to"
            row["event"] = {"giver": giver, "recipient": row["answer"], "object": obj,
                            "place": place, "verb": verb, "people": [first, second]}
        else:
            pairs = row["registry"]
            if dict(pairs)[row["target_key"]] != row["answer"] or len(dict(pairs)) != row["records"]:
                raise ValueError("Registry target is not uniquely defined")
            query = f"\n\nID {row['target_key']}:"
            paraphrase = "Registry:\n" + "; ".join(f"ID {key} = {name}" for key, name in pairs) + query
            layout = "Registry:\n" + "\n".join(f"Name: {name} | ID: {key}" for key, name in pairs) + query
        scenario = scenario_key(row)
        if scenario in scenarios or (scenario in current_scenarios and current_scenarios[scenario] != row["pair_id"]):
            raise ValueError("Semantic scenario overlaps an earlier split; change the protocol, not final outputs")
        current_scenarios[scenario] = row["pair_id"]
        row["scenario_key"] = scenario
        for kind, text in [("clean", clean), ("paraphrase", paraphrase), ("layout", layout)]:
            suffix = tokenizer.encode(text, add_special_tokens=False)
            if tuple(suffix) in used:
                raise ValueError("Formatted query overlaps an earlier prompt")
            used.add(tuple(suffix))
            ids = row["clean_ids"][:row["prefix_length"]] + suffix
            if kind == "clean" and ids != row["clean_ids"]:
                raise ValueError("Canonical tokenization changed")
            if len(ids) > 640:
                raise ValueError("Prompt exceeds 640 tokens; evidence is never truncated")
            row[kind + "_ids"], row[kind + "_text"] = ids, prefix + text
        if len({row[kind + "_ids"][-1] for kind in CONDITIONS}) != 1:
            raise ValueError("Formats must preserve the final prediction token")
        for key in ["token_ids", "shuffle_ids", "answer_position", "distractor_position"]:
            row.pop(key, None)
    return rows


def make_calibration(tokenizer, previous):
    rows = make_ioi(tokenizer, previous, CALIBRATION)
    for size in [4, 16, 32]:
        fresh = make_lookup(tokenizer, previous + rows, CALIBRATION, size)
        for row in fresh:
            row["id"] = f"n{size}-" + row["id"]
            row["pair_id"] = f"n{size}-" + row["pair_id"]
        rows.extend(fresh)
    return add_formats(tokenizer, rows, previous)


def calibration_gate(summaries):
    eligible = {}
    if all(s["ioi-0"][kind]["accuracy"] >= .75 for s in summaries for kind in CONDITIONS):
        eligible["ioi"] = 0
    sizes = [size for size in [4, 16, 32] if all(
        s[f"lookup-{size}"][kind]["accuracy"] >= .75 for s in summaries for kind in CONDITIONS)]
    if sizes:
        eligible["lookup"] = max(sizes)
    if not eligible:
        raise ValueError("Neither task passes the 75% accuracy gate in every format on both models")
    return eligible


def make_transfer(tokenizer, previous, eligible):
    rows = make_ioi(tokenizer, previous, SPLITS) if "ioi" in eligible else []
    if "lookup" in eligible:
        rows += make_lookup(tokenizer, previous + rows, SPLITS, eligible["lookup"])
    return add_formats(tokenizer, rows, previous)


def select_heads(ranking, policy, count=3):
    if policy not in POLICIES:
        raise ValueError(policy)
    def score(row):
        return min(row["clean"], row["paraphrase"]) if policy == "balanced" else row[policy]
    ranked = sorted(ranking, key=lambda row: (-score(row), row["layer"], row["head"]))
    return [(row["layer"], row["head"]) for row in ranked[:count]]


def choose_candidate(scores):
    floor = max(0., .8 * scores["clean"]["clean_cost"])
    eligible = [name for name in POLICIES if scores[name]["clean_cost"] >= floor]
    if not eligible:
        return "clean", "No candidate passed the clean-cost gate; retain baseline without a success claim."
    winner = max(eligible, key=lambda name: (scores[name]["paraphrase_cost"], -POLICIES.index(name)))
    return winner, "Maximum validation paraphrase cost; retain 80% of positive clean cost; ties favor clean."
