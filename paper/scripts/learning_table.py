"""Learning-track results (prereg_learning_2026-11-19.md): per task, every learner's three training seeds against the
reference autopilot on the same 48 test episodes (family F1, Holm over the five learners), and the autopilot replayed
through the action interface against the autopilot (F2).

    python learning_table.py RUNS_DIR OUT.json
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_tests import holm, mcnemar, wilson  # noqa: E402

TASKS = ["recovery_terminal", "recovery_ship_terminal", "landing_moon_terminal"]
LEARNERS = ["ppo", "sac", "td3bc", "dagger", "ft"]
SEEDS = [0, 1, 2]


def episodes(d):
    eps = []
    for s in (101, 102, 103):
        f = next(Path(d, "test").glob(f"*__s{s}.json"))
        eps += json.loads(f.read_text())["episodes"]
    assert len(eps) == 48, d
    return eps


root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for t in TASKS:
    pilot = episodes(root / t / "pilot")
    replay = episodes(root / t / "replay")
    ok = lambda eps: [int(e["outcome_name"] == "success") for e in eps]  # noqa: E731
    p_ok = ok(pilot)
    row = {"pilot": {"success": sum(p_ok), "n": 48, "wilson": wilson(sum(p_ok), 48)},
           "replay": {"success": sum(ok(replay)), "n": 48, "wilson": wilson(sum(ok(replay)), 48)}}
    a, b, p = mcnemar(ok(replay), p_ok)
    row["replay"]["vs_pilot"] = {"only_replay": a, "only_pilot": b, "p": p}
    tests = []
    for L in LEARNERS:
        per_seed, pooled, both = [], [], []
        for s in SEEDS:
            eps = episodes(root / t / f"{L}_s{s}")
            o = ok(eps)
            per_seed.append(sum(o))
            pooled += o
            both += [(e, q) for e, q in zip(eps, pilot) if e["outcome_name"] == "success" and q["outcome_name"] == "success"]
        a, b, p = mcnemar(pooled, p_ok * len(SEEDS))
        tests.append(p)
        sec = {}
        if both:
            for k in ("miss_m", "touchdown_speed"):
                sec[k] = {"learner_median": statistics.median(e[k] for e, _ in both),
                          "pilot_median": statistics.median(q[k] for _, q in both), "n": len(both)}
        row[L] = {"per_seed": per_seed, "mean": sum(per_seed) / len(SEEDS), "min": min(per_seed), "max": max(per_seed),
                  "pooled": sum(pooled), "n_pooled": len(pooled), "wilson_pooled": wilson(sum(pooled), len(pooled)),
                  "vs_pilot": {"only_learner": a, "only_pilot": b, "p": p}, "both_completed": sec}
    for L, q in zip(LEARNERS, holm(tests)):
        row[L]["vs_pilot"]["p_holm"] = q
    res[t] = row
out.write_text(json.dumps(res, indent=1))
for t, row in res.items():
    print(f"== {t}: pilot {row['pilot']['success']}/48, replay {row['replay']['success']}/48 "
          f"(+{row['replay']['vs_pilot']['only_replay']}:-{row['replay']['vs_pilot']['only_pilot']}, p {row['replay']['vs_pilot']['p']:.3g})")
    for L in LEARNERS:
        r = row[L]
        print(f"   {L:7s} seeds {r['per_seed']} pooled {r['pooled']}/144 vs pilot +{r['vs_pilot']['only_learner']}:-"
              f"{r['vs_pilot']['only_pilot']} p_holm {r['vs_pilot']['p_holm']:.2g} {r['both_completed']}")
