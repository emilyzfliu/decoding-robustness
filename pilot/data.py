"""Answer-preserving, position-aligned IOI prompts with noise in an irrelevant prefix."""
import hashlib
import json
import random


NAMES = ["Alice", "Bob", "Mary", "John", "David", "Sarah", "James", "Emma",
         "Michael", "Anna", "Peter", "Laura", "Daniel", "Kate", "Paul", "Lisa"]
PLACES = ["store", "garden", "office", "park", "school", "station", "market", "library"]
OBJECTS = ["book", "drink", "letter", "gift", "bag", "ticket", "key", "note"]
PREFIXES = [
    "The weather report described cloudy skies and a gentle breeze over the hills.",
    "An old newspaper mentioned the history of a small village near the coast.",
    "The museum displays paintings of mountains and photographs of distant towns.",
    "A travel guide describes quiet roads and tall trees beside a wide river.",
]
TEMPLATES = [
    "When {a} and {b} went to the {place}, {b} gave a {obj} to",
    "After {a} and {b} arrived at the {place}, {b} handed a {obj} to",
    "At the {place}, {a} and {b} met. Then {b} gave a {obj} to",
    "While {a} and {b} were at the {place}, {b} passed a {obj} to",
]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def corrupt_prefix(ids, kind, fraction, rng, vocab_size, forbidden):
    out = list(ids)
    n = min(len(ids), max(2, round(len(ids) * fraction)))
    positions = sorted(rng.sample(range(len(ids)), n))
    if kind == "token":
        for p in positions:
            replacement = rng.randrange(vocab_size)
            while replacement in forbidden or replacement == ids[p]:
                replacement = rng.randrange(vocab_size)
            out[p] = replacement
    elif kind == "shuffle":
        values = [ids[p] for p in positions]
        rng.shuffle(values)
        if values == [ids[p] for p in positions]:
            values = values[1:] + values[:1]
        for p, value in zip(positions, values):
            out[p] = value
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    if out == ids:
        raise ValueError("Corruption had no effect")
    return out


def make_dataset(tokenizer, config):
    names = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in NAMES}
    names = {name: ids[0] for name, ids in names.items() if len(ids) == 1}
    if len(names) < 8:
        raise ValueError("Need at least eight single-token names")
    rng = random.Random(config["seed"])
    rows, used = [], set()
    for split, count, templates in [("discovery", config["discovery_examples"], [0, 1]),
                                    ("confirmation", config["confirmation_examples"], [2, 3])]:
        for index in range(count):
            while True:
                a, b = rng.sample(sorted(names), 2)
                template = rng.choice(templates)
                values = dict(a=a, b=b, place=rng.choice(PLACES), obj=rng.choice(OBJECTS))
                query = TEMPLATES[template].format(**values)
                if query not in used:
                    used.add(query)
                    break
            prefix_text = rng.choice(PREFIXES) + "\n\n"
            prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
            suffix = tokenizer.encode(query, add_special_tokens=False)
            clean = prefix + suffix
            if len(clean) > config["max_length"]:
                raise ValueError("Prompt exceeds max_length; truncation is not allowed")
            for kind in config["perturbations"]:
                # Independent RNGs keep each corruption stable when other conditions are added.
                noise_seed = int(digest([config["seed"], split, index, kind])[:16], 16)
                noisy_prefix = corrupt_prefix(prefix, kind, config["noise_fraction"],
                                              random.Random(noise_seed), tokenizer.vocab_size,
                                              set(tokenizer.all_special_ids) | {names[a], names[b]})
                rows.append(dict(id=f"{split}-{index:04d}-{kind}", pair_id=f"{split}-{index:04d}",
                                 split=split, perturbation=kind, template=template,
                                 clean_ids=clean, noisy_ids=noisy_prefix + suffix,
                                 prefix_length=len(prefix), answer_id=names[a], distractor_id=names[b],
                                 answer=a, distractor=b, clean_text=prefix_text + query))
    return rows
