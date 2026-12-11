import random

from pilot.data import NAMES, PREFIXES, corrupt_prefix, digest
from pilot.functional import make_functional_dataset


SPLITS = [("discovery", 60, 16), ("validation", 61, 16),
          ("test", 62, 32), ("replication", 63, 32)]


def names_for(tokenizer):
    names = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in NAMES}
    return {name: ids[0] for name, ids in names.items() if len(ids) == 1}


def add_noise(tokenizer, rows):
    forbidden = set(tokenizer.all_special_ids) | set(names_for(tokenizer).values())
    for row in rows:
        prefix = row["clean_ids"][:row["prefix_length"]]
        for kind in ["token", "shuffle"]:
            seed = int(digest([row["seed"], row["pair_id"], kind])[:16], 16)
            row[kind + "_ids"] = corrupt_prefix(prefix, kind, .3, random.Random(seed),
                                      tokenizer.vocab_size, forbidden) + row["clean_ids"][row["prefix_length"]:]
    return rows


def make_ioi(tokenizer, previous, splits):
    rows, used = [], list(previous)
    for split, seed, count in splits:
        internal = "discovery" if split == "discovery" else "confirmation"
        counts = {key: count if key == internal else 0 for key in ["discovery", "confirmation", "replication"]}
        fresh = make_functional_dataset(tokenizer, used, counts,
                    {key: seed for key in counts})
        used.extend(fresh)
        for row in fresh:
            item = {key: value for key, value in row.items() if key != "donor_id"}
            suffix = row["id"].split("-", 1)[1]
            item.update(id="ioi-" + split + "-" + suffix,
                        pair_id="ioi-" + split + "-" + suffix.rsplit("-", 1)[0],
                        task="ioi", split=split, records=0)
            rows.append(item)
    return add_noise(tokenizer, rows)


def make_lookup(tokenizer, previous, splits, records):
    names = names_for(tokenizer)
    if len(names) < 8:
        raise ValueError("Need at least eight single-token names")
    used = {tuple(r["clean_ids"][r["prefix_length"]:]) for r in previous}
    rows = []
    prefix = " ".join(PREFIXES) + "\n\n"
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    for split, seed, count in splits:
        rng = random.Random(seed * 1000 + records)
        for index in range(count):
            for attempt in range(10000):
                keys = rng.sample(range(100, 1000), records)
                values = [rng.choice(sorted(names)) for _ in keys]
                target = rng.randrange(records)
                others = [i for i in range(records) if values[i] != values[target]]
                if not others:
                    continue
                distractor = rng.choice(others)
                candidates = []
                for order in [0, 1]:
                    positions = list(range(records))
                    if order:
                        positions.reverse()
                    registry = "Registry:\n" + "\n".join(f"ID {keys[i]}: {values[i]}" for i in positions)
                    query = f"\n\nID {keys[target]}:"
                    suffix = tokenizer.encode(registry + query, add_special_tokens=False)
                    candidates.append({"id": f"lookup-{split}-{index:04d}-{order}",
                        "pair_id": f"lookup-{split}-{index:04d}", "task": "lookup", "split": split,
                        "seed": seed, "order": order, "records": records,
                        "clean_ids": prefix_ids + suffix, "prefix_length": len(prefix_ids),
                        "clean_text": prefix + registry + query, "answer": values[target],
                        "distractor": values[distractor], "answer_id": names[values[target]],
                        "distractor_id": names[values[distractor]], "target_key": keys[target],
                        "registry": [[keys[i], values[i]] for i in positions]})
                query_keys = [tuple(r["clean_ids"][r["prefix_length"]:]) for r in candidates]
                if not used.intersection(query_keys):
                    used.update(query_keys)
                    rows.extend(candidates)
                    break
            else:
                raise ValueError("Could not generate unique registries")
    if max(len(r["clean_ids"]) for r in rows) > 512:
        raise ValueError("Lookup prompt exceeds 512 tokens; never truncate evidence")
    return add_noise(tokenizer, rows)


def make_calibration(tokenizer, previous):
    splits = [("calibration", 50, 16)]
    rows = make_ioi(tokenizer, previous, splits)
    for records in [4, 16, 32]:
        fresh = make_lookup(tokenizer, previous + rows, splits, records)
        for row in fresh:
            row["id"] = f"n{records}-" + row["id"]
            row["pair_id"] = f"n{records}-" + row["pair_id"]
        rows.extend(fresh)
    return rows


def make_transfer(tokenizer, previous, records):
    return make_ioi(tokenizer, previous, SPLITS) + make_lookup(tokenizer, previous, SPLITS, records)


def donor_indices(rows, bank):
    indices = []
    for row in rows:
        allowed = [i for i, donor in enumerate(bank)
                   if donor["task"] == row["task"] and donor["order"] == row["order"]
                   and not {row["answer_id"], row["distractor_id"]} &
                           {donor["answer_id"], donor["distractor_id"]}]
        if not allowed:
            raise ValueError("No disjoint-answer discovery donor")
        seed = int(digest([row["id"], 160])[:16], 16)
        indices.append(random.Random(seed).choice(allowed))
    return indices
