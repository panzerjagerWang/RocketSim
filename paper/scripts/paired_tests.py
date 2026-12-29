"""Paired comparisons of binary outcomes with exact McNemar tests, Holm's adjustment and Wilson intervals.

    python paired_tests.py OUTCOMES.json PAIRS.json [--markdown]

OUTCOMES.json maps a method to its outcomes, one 0/1 per paired run, in the same order for every method:
    {"a": [1, 1, 0, ...], "b": [1, 0, 0, ...]}
Element i of every list must come from the same paired run (same seed index, same start, plant errors and
disturbances). PAIRS.json is one family of tests, fixed before the runs:
    [["a", "b"], ["a", "c"]]
For each pair the script prints the runs only a succeeded in, only b succeeded in, the exact two-sided p value and the
Holm-adjusted p value over the family; for each method its success count and Wilson 95% interval. No dependencies
beyond the standard library.
"""
import argparse
import json
import math


def mcnemar(a, b):
    """Runs only a succeeded in, only b succeeded in, and the exact two-sided binomial p value on the discordant runs."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return n10, n01, min(p, 1.0)


def holm(ps):
    """Holm's step-down adjustment, returned in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outcomes")
    ap.add_argument("pairs")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    out = {k: [bool(v) for v in vals] for k, vals in json.load(open(args.outcomes)).items()}
    pairs = json.load(open(args.pairs))
    n = {len(v) for v in out.values()}
    assert len(n) == 1, f"methods have different numbers of runs: { {k: len(v) for k, v in out.items()} }"
    n = n.pop()
    tests = [mcnemar(out[a], out[b]) for a, b in pairs]
    adj = holm([t[2] for t in tests])
    used = sorted({m for p in pairs for m in p})
    if args.markdown:
        print("| Method | Successes | Wilson 95% |\n|---|---|---|")
        for m in used:
            k = sum(out[m]); lo, hi = wilson(k, n)
            print(f"| {m} | {k} of {n} | {100 * lo:.1f} to {100 * hi:.1f}% |")
        print("\n| a | b | a only : b only | p | Holm p |\n|---|---|---|---|---|")
        for (a, b), (n10, n01, p), q in zip(pairs, tests, adj):
            print(f"| {a} | {b} | {n10} : {n01} | {p:.3g} | {q:.3g} |")
    else:
        print(json.dumps({"runs": n,
                          "methods": {m: {"successes": sum(out[m]), "wilson95": wilson(sum(out[m]), n)} for m in used},
                          "family": [dict(a=a, b=b, a_only=t[0], b_only=t[1], p=t[2], p_holm=q)
                                     for (a, b), t, q in zip(pairs, tests, adj)]}, indent=1))


if __name__ == "__main__":
    main()
