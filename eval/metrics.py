"""Rank metrics. `ranked` is a list of ids, `grades` maps id to relevance (2 = answer, 1 = related)."""

import math
import random


def answers(grades):
    return {mid for mid, grade in grades.items() if grade >= 2}


def recall_at(ranked, grades, k):
    wanted = answers(grades)
    return len(wanted.intersection(ranked[:k])) / len(wanted)


def reciprocal_rank(ranked, grades):
    wanted = answers(grades)
    return next((1 / rank for rank, mid in enumerate(ranked, 1) if mid in wanted), 0.0)


def ndcg_at(ranked, grades, k):
    def dcg(values):
        return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(values, 1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return dcg(grades.get(mid, 0) for mid in ranked[:k]) / ideal


def paired_interval(left, right, rounds=10_000, seed=7):
    """95% bootstrap interval for mean(left - right), resampling queries."""
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(left, right)]
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]
