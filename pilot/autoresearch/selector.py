import random


POLICIES = ("clean", "token", "balanced")


def select_heads(discovery, policy, count=3):
    if policy not in POLICIES:
        raise ValueError(policy)
    def score(row):
        if policy == "balanced":
            return min(row["clean"], row["token"])
        return row[policy]
    ranked = sorted(discovery, key=lambda row: (-score(row), row["layer"], row["head"]))
    return [(row["layer"], row["head"]) for row in ranked[:count]]


def random_control(discovery, baseline):
    rng, reserved, heads = random.Random(160), set(baseline), []
    for layer, _ in baseline:
        pool = sorted((r["layer"], r["head"]) for r in discovery
                      if r["layer"] == layer and (r["layer"], r["head"]) not in reserved)
        chosen = rng.choice(pool)
        heads.append(chosen)
        reserved.add(chosen)
    return heads


def choose_candidate(validation):
    floor = max(0., .8 * validation["clean"]["clean_cost"])
    eligible = [name for name in POLICIES if validation[name]["clean_cost"] >= floor]
    if not eligible:
        return "clean", "No candidate met the clean-contribution gate; retain baseline without a success claim."
    winner = max(eligible, key=lambda name: (validation[name]["token_cost"], -POLICIES.index(name)))
    return winner, "Maximum validation token-noise resample cost, retaining at least 80% of positive baseline clean cost."
