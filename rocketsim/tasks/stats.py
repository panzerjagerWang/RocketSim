# SPDX-License-Identifier: BSD-3-Clause
"""Paired statistics for comparing methods on the same episodes.

With ``conditions.evaluate_once`` environment i of seed s is the same episode
for every method (same start, same dispersions, same gusts), so two methods are
compared on pairs, not on two independent samples:

  wilson     95 % score interval of a success count (it stays inside [0, 1]
             and is not degenerate at 0/n or n/n, unlike the normal interval).
  mcnemar    exact two-sided McNemar test: of the pairs on which the two
             methods differ, b went to one and c to the other; under "no
             difference" b is Binomial(b + c, 1/2). Pairs on which both land or
             both fail carry no information and do not enter.

``load_outcomes`` reads the JSON files of one method and condition
and ``comparison`` / ``format_table`` turn them into the table of successes
with intervals and the paired test against a reference method. Plain Python:
the functions also run on results fetched from another machine.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
from typing import Mapping


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of k successes in n trials (z = 1.96: 95 %)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value of b against c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(method: Mapping, reference: Mapping) -> dict:
    """Paired test of two methods given as {episode key: success}. Only the keys
    both flew enter: ``plus`` the method lands and the reference fails, ``minus``
    the other way round."""
    common = method.keys() & reference.keys()
    b = sum(bool(method[i]) and not reference[i] for i in common)
    c = sum(bool(reference[i]) and not method[i] for i in common)
    return {"pairs": len(common), "plus": b, "minus": c, "p": mcnemar(b, c)}


def load_outcomes(directory) -> dict:
    """{(condition, method): {(seed, env): record}} from the result files of a directory."""
    cells: dict = collections.defaultdict(dict)
    for f in sorted(pathlib.Path(directory).glob("*.json")):
        d = json.loads(f.read_text())
        s = d["summary"]
        for e in d["episodes"]:
            cells[(s["condition"], s["mode"])][(s["seed"], e["env"])] = e
    return dict(cells)


def comparison(cells: Mapping, reference: str, conditions: list | None = None, methods: list | None = None) -> list[dict]:
    """One row per condition and method: successes, Wilson interval, mean touchdown
    speed and propellant left over the successes, and the paired test against
    ``reference`` (absent on the reference's own row)."""
    conds = conditions or list(dict.fromkeys(k[0] for k in cells))
    meths = methods or sorted({k[1] for k in cells}, key=lambda m: (m != reference, m))
    rows = []
    for cond in conds:
        ref = cells.get((cond, reference))
        ref_ok = {i: e["outcome_name"] == "success" for i, e in ref.items()} if ref else None
        for m in meths:
            cell = cells.get((cond, m))
            if not cell:
                continue
            ok = {i: e["outcome_name"] == "success" for i, e in cell.items()}
            wins = [e for e in cell.values() if e["outcome_name"] == "success"]
            k, n = len(wins), len(cell)
            lo, hi = wilson(k, n)
            mean = lambda key: sum(e.get(key, float("nan")) for e in wins) / k if k else float("nan")
            row = {"condition": cond, "method": m, "success": k, "episodes": n, "ci_low": lo, "ci_high": hi,
                   "touchdown_speed": mean("touchdown_speed"), "prop_left_kg": mean("prop_left_kg")}
            if ref_ok is not None and m != reference:
                row["vs_reference"] = paired(ok, ref_ok)
            rows.append(row)
    return rows


def format_table(rows: list[dict], reference: str, md: bool = False) -> str:
    """The rows of ``comparison`` as text (``md``: a Markdown table)."""
    head = ["condition", "method", "success [95 % CI]", "v_td (m/s)", "prop (kg)", f"vs {reference} (+:-, p)"]
    lines = []
    for r in rows:
        v = r.get("vs_reference")
        vs = "" if v is None else (f"+{v['plus']}:-{v['minus']}, p={v['p']:.3f}"
                                   + ("" if v["pairs"] == r["episodes"] else f" ({v['pairs']} pairs)"))
        lines.append([r["condition"], r["method"],
                      f"{r['success']}/{r['episodes']} [{100 * r['ci_low']:.0f}-{100 * r['ci_high']:.0f}]",
                      f"{r['touchdown_speed']:.2f}", f"{r['prop_left_kg']:.0f}", vs])
    if md:
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        return "\n".join(out + ["| " + " | ".join(l) + " |" for l in lines])
    w = [max(len(x[i]) for x in [head] + lines) for i in range(len(head))]
    return "\n".join("  ".join(f"{c:<{w[i]}}" for i, c in enumerate(l)).rstrip() for l in [head] + lines)
