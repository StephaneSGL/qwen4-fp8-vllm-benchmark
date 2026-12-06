"""Exhaustive CPU check of QSA's visible token SET across the short-context boundary."""

import json
from random import Random


def verify():
    group_size = 4
    max_groups = 512
    max_seen = 4100
    groups = range(max_seen // group_size)
    rng = Random(8781)
    patterns = {
        "rising": list(groups),
        "falling": list(reversed(groups)),
        "equal": [0] * len(groups),
        "seeded_ties": [rng.randrange(16) for _ in groups],
    }
    all_visible_cases = pruned_cases = 0
    first_pruned_count = None
    boundary = {}
    for seen in range(1, max_seen + 1):
        complete, open_tokens = divmod(seen, group_size)
        causal = set(range(seen))
        for label, scores in patterns.items():
            ranked = sorted(range(complete), key=lambda i: (-scores[i], i))
            selected = ranked[:max_groups]
            visible = {group_size * i + j for i in selected for j in range(group_size)}
            visible.update(range(group_size * complete, seen))
            if complete <= max_groups:
                assert visible == causal
                all_visible_cases += 1
            else:
                assert visible < causal and len(visible) == 2048 + open_tokens
                pruned_cases += 1
                if first_pruned_count is None:
                    first_pruned_count = seen
            if 2047 <= seen <= 2053 and label == "rising":
                boundary[seen] = {"closed_blocks": complete, "open_tokens": open_tokens,
                                  "visible_tokens": len(visible)}
    return {
        "checks": "CPU integer token sets; no floating-point kernel, model execution or timing",
        "visible_length_definition": "zero-based causal query position + 1",
        "group_size": group_size,
        "max_selected_groups": max_groups,
        "tested_lengths_inclusive": [1, max_seen],
        "seed": 8781,
        "score_patterns": list(patterns),
        "all_visible_cases": all_visible_cases,
        "pruned_cases": pruned_cases,
        "first_length_dropping_a_block": first_pruned_count,
        "boundary": boundary,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
