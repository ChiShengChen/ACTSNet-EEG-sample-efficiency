"""H6, pre-specified before its data exist: BigCNN's decision threshold fails on unseen subjects
more often than EEGNet's (FINDINGS §11-§12).

Origin. Found exploring the v2 runs after the §10 tests (§11): on MDD, BigCNN produced threshold
failures in 31/300 runs against EEGNet's 8/300 (25-50 %: 22/180 vs 3/180), and EEGNet's BACC lead
at MDD 25-50 % came with equal AUC. Those runs have been seen, so they are not used here. This
test runs only on new runs (`scripts/run_h6.sh` -> results/dyn_h6), fixed below.

DATA (new; nothing in results/dyn_h6 existed when this file was written)
  corpus      MDD (mumtaz) -- the only corpus where test AUC reaches 0.9 (Cavanagh: 0/600 failures)
  models      EEGNet, BigCNN; scripts/train_logged.py unchanged, split protocol v2, warm-up 10,
              batch 32, class weight, 100 epochs (as results/dyn_v2)
  fractions   25 % and 50 % (where §11 saw the effect; 10 % and 100 % add little: 12 vs 5, 1 vs 1)
  draws       4-12 (nine; v2 used 1-3)        inits  1001, 1002, 1003 (v2 used 42, 123, 456)
  runs        2 models x 2 fractions x 9 draws x 10 folds x 3 inits = 1080
              results/dyn_h6/mumtaz_{model}_f{025,050}_d{4..12}/per_fold.json

DEFINITION (fixed in §11, not tuned here)
  threshold failure: test AUC >= 0.90 and AUC - BACC >= 0.20 (the model ranks the test windows well
  but the 0.5 threshold puts most of them in one class). A run with undefined AUC is not a failure.

UNIT  fold (10). Each fold has 2 fractions x 9 draws x 3 inits = 54 paired runs per model; a pair
      is the same (fraction, draw, fold, init) and must have identical training and validation
      subjects (checked; the test refuses to run otherwise).

TESTS (Holm over the two)
  H6a primary    d_f = BigCNN failures - EEGNet failures in fold f.
                 Exact one-sided sign-flip permutation test of sum(d_f) over all 2^10 sign
                 assignments: P = #{s : sum s_f |d_f| >= sum d_f} / 1024. Folds with d_f = 0 add
                 nothing; with k non-zero folds the smallest P is 2^-k.
  H6b secondary  d_f = mean BACC(EEGNet) - mean BACC(BigCNN) over the fold's 54 pairs; the same
                 one-sided sign-flip test.
  descriptive    ΔAUC (EEGNet - BigCNN) per fold, mean with 95 % fold-bootstrap CI (2000
                 resamples, seed 0); failures per fraction; run-level discordant pairs; failure
                 counts under two other definitions (AUC >= 0.85 & gap >= 0.15; AUC >= 0.95 &
                 gap >= 0.25).

DECISION
  H6 supported   Holm P(H6a) < 0.05.
  H6 falsified   sum(d_f) <= 0 (BigCNN does not fail more often than EEGNet).
  otherwise      inconclusive.
  "EEGNet's advantage is in the threshold, not in discrimination" may be claimed only if H6a and
  H6b are both significant after Holm AND the 95 % CI of ΔAUC lies inside [-0.02, +0.02];
  otherwise it is reported as not shown.

Power (from §11's rates, Poisson per fold, at alpha 0.05): ~0.96 with 9 draws. Effects found by
exploration tend to shrink on replication; at half the §11 effect it is lower.

Until all 1080 runs exist the script reports status only, no P value.

    source env.sh
    $P3_PY scripts/stats_h6.py --status      # completeness and pairing, no numbers
    $P3_PY scripts/stats_h6.py               # tests -> results/stats_h6.md/.json (only when complete)
    $P3_PY scripts/stats_h6.py --selftest
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np

P3 = Path(os.environ.get("P3_RESULTS", Path(__file__).resolve().parent.parent / "results"))
DYN = P3 / "dyn_h6"
MODELS = ("eegnet", "bigcnn")
FRACS = (25, 50)
DRAWS = tuple(range(4, 13))
INITS = (1001, 1002, 1003)
N_FOLDS = 10
DEF_MAIN = (0.90, 0.20)
DEF_SENS = ((0.85, 0.15), (0.95, 0.25))


def is_failure(r, auc_min=DEF_MAIN[0], gap_min=DEF_MAIN[1]):
    auc = r.get("auc")
    if auc is None or not np.isfinite(auc):
        return False
    return auc >= auc_min and auc - r["balanced_accuracy"] >= gap_min


def sign_flip_p(d):
    """Exact one-sided P of sum(d) under random signs of |d| (all 2^n assignments)."""
    d = np.asarray(d, dtype=float)
    obs = d.sum()
    a = np.abs(d)
    sums = np.array([np.dot(s, a) for s in itertools.product((1.0, -1.0), repeat=len(d))])
    return float(np.mean(sums >= obs - 1e-12))


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def load():
    """{(model, frac, draw, fold, init): record}, plus the list of missing run directories."""
    runs, missing = {}, []
    for m in MODELS:
        for fr in FRACS:
            for dr in DRAWS:
                p = DYN / f"mumtaz_{m}_f{fr:03d}_d{dr}" / "per_fold.json"
                if not p.exists():
                    missing.append(p.parent.name)
                    continue
                for r in json.load(open(p)):
                    runs[(m, fr, dr, r["fold"], r["seed"])] = r
    return runs, missing


def check(runs):
    """Completeness and pairing; returns a list of problems (empty = ready)."""
    problems = []
    keys = [(fr, dr, f, i) for fr in FRACS for dr in DRAWS for f in range(N_FOLDS) for i in INITS]
    for m in MODELS:
        absent = sum((m,) + k not in runs for k in keys)
        if absent:
            problems.append(f"{m}: {absent}/{len(keys)} runs missing")
    unpaired = 0
    for k in keys:
        e, b = runs.get(("eegnet",) + k), runs.get(("bigcnn",) + k)
        if e and b and (e["train_subjects"], e["val_subjects"]) != (b["train_subjects"], b["val_subjects"]):
            unpaired += 1
    if unpaired:
        problems.append(f"{unpaired} pairs with different training/validation subjects")
    return problems


def analyse(runs):
    pairs = [(fr, dr, f, i) for fr in FRACS for dr in DRAWS for f in range(N_FOLDS) for i in INITS]
    fail = {k: is_failure(r) for k, r in runs.items()}
    d_fail = np.array([sum(fail[("bigcnn",) + k] - fail[("eegnet",) + k] for k in pairs if k[2] == f)
                       for f in range(N_FOLDS)], dtype=float)
    mean_of = lambda m, f, key: np.mean([runs[(m,) + k][key] for k in pairs if k[2] == f])
    d_bacc = np.array([mean_of("eegnet", f, "balanced_accuracy") - mean_of("bigcnn", f, "balanced_accuracy")
                       for f in range(N_FOLDS)])
    d_auc = np.array([mean_of("eegnet", f, "auc") - mean_of("bigcnn", f, "auc") for f in range(N_FOLDS)])
    rng = np.random.default_rng(0)
    boot = [d_auc[rng.integers(0, N_FOLDS, N_FOLDS)].mean() for _ in range(2000)]
    p = [sign_flip_p(d_fail), sign_flip_p(d_bacc)]
    p_holm = holm(p)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    if p_holm[0] < 0.05:
        verdict = "supported"
    elif d_fail.sum() <= 0:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    threshold_claim = bool(p_holm[0] < 0.05 and p_holm[1] < 0.05 and -0.02 <= ci[0] and ci[1] <= 0.02)

    count = lambda m, fr=None, d=DEF_MAIN: sum(is_failure(runs[(m,) + k], *d) for k in pairs
                                              if fr is None or k[0] == fr)
    return {
        "verdict": verdict,
        "threshold_not_discrimination_claim": threshold_claim,
        "H6a": {"d_fold": d_fail.tolist(), "sum": float(d_fail.sum()), "p": p[0], "p_holm": p_holm[0]},
        "H6b": {"d_fold": d_bacc.tolist(), "mean": float(d_bacc.mean()), "p": p[1], "p_holm": p_holm[1]},
        "delta_auc": {"d_fold": d_auc.tolist(), "mean": float(d_auc.mean()), "ci95": ci},
        "failures": {m: {"total": count(m), **{f"{fr}%": count(m, fr) for fr in FRACS},
                         "sensitivity": {f"auc>={a},gap>={g}": count(m, None, (a, g)) for a, g in DEF_SENS}}
                     for m in MODELS},
        "discordant_pairs": {
            "bigcnn_only": sum(fail[("bigcnn",) + k] and not fail[("eegnet",) + k] for k in pairs),
            "eegnet_only": sum(fail[("eegnet",) + k] and not fail[("bigcnn",) + k] for k in pairs)},
        "n_pairs": len(pairs),
    }


def report(res):
    a, b, c, F = res["H6a"], res["H6b"], res["delta_auc"], res["failures"]
    lines = ["# H6 -- threshold failures, BigCNN vs EEGNet (pre-specified; scripts/stats_h6.py)", "",
             f"MDD, 25 + 50 %, draws {DRAWS[0]}-{DRAWS[-1]}, inits {', '.join(map(str, INITS))}; "
             f"{res['n_pairs']} paired runs per model; unit = fold (10).", "",
             "| | EEGNet | BigCNN |", "|---|---|---|",
             f"| threshold failures, all | {F['eegnet']['total']} | {F['bigcnn']['total']} |"]
    for fr in FRACS:
        lines.append(f"| ... at {fr} % | {F['eegnet'][f'{fr}%']} | {F['bigcnn'][f'{fr}%']} |")
    for k in F["eegnet"]["sensitivity"]:
        lines.append(f"| sensitivity {k} | {F['eegnet']['sensitivity'][k]} | {F['bigcnn']['sensitivity'][k]} |")
    lines += ["",
              f"- **H6a** (primary) BigCNN − EEGNet failures per fold {[int(x) for x in a['d_fold']]}, "
              f"sum {a['sum']:+.0f}: one-sided sign-flip P {a['p']:.4f}, Holm {a['p_holm']:.4f}",
              f"- **H6b** EEGNet − BigCNN mean BACC per fold, mean {b['mean']:+.3f}: one-sided P "
              f"{b['p']:.4f}, Holm {b['p_holm']:.4f}",
              f"- ΔAUC (EEGNet − BigCNN) {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]",
              f"- run-level discordant pairs: BigCNN only {res['discordant_pairs']['bigcnn_only']}, "
              f"EEGNet only {res['discordant_pairs']['eegnet_only']}", "",
              f"**Decision:** H6 {res['verdict']}. \"Advantage in the threshold, not in discrimination\": "
              f"{'claimed' if res['threshold_not_discrimination_claim'] else 'not shown'}."]
    return "\n".join(lines) + "\n"


def selftest():
    assert sign_flip_p([0] * 10) == 1.0
    assert abs(sign_flip_p([1, 1, 1] + [0] * 7) - 1 / 8) < 1e-12
    assert abs(sign_flip_p([1] * 10) - 1 / 1024) < 1e-12
    assert abs(sign_flip_p([2, -1, 0]) - 0.5) < 1e-12           # sums: 3, 1, -1, -3 -> P(>=1) = 1/2
    rng = np.random.default_rng(1)                              # vs Monte Carlo on random inputs
    for _ in range(20):
        d = rng.integers(-3, 6, 8).astype(float)
        mc = np.mean([(rng.choice([-1, 1], 8) * np.abs(d)).sum() >= d.sum() for _ in range(40000)])
        assert abs(mc - sign_flip_p(d)) < 0.01, (d, mc, sign_flip_p(d))
    assert holm([0.01, 0.04]) == [0.02, 0.04] and holm([0.03, 0.02]) == [0.04, 0.04]
    r = lambda auc, bacc: {"auc": auc, "balanced_accuracy": bacc}
    assert is_failure(r(0.998, 0.658)) and not is_failure(r(0.89, 0.5)) and not is_failure(r(0.95, 0.80))
    assert not is_failure(r(float("nan"), 0.5)) and is_failure(r(0.90, 0.70))
    print("selftest ok: sign-flip exact (4 hand cases, 20 Monte Carlo), Holm, failure definition")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="completeness and pairing only")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    runs, missing = load()
    problems = check(runs)
    print(f"H6: {len(runs)}/{2 * len(FRACS) * len(DRAWS) * N_FOLDS * len(INITS)} runs found; "
          f"{len(missing)} run directories missing")
    for pr in problems:
        print("  -", pr)
    if args.status or problems:
        if problems and not args.status:
            print("not complete or not paired -- no test computed")
        return
    res = analyse(runs)
    text = report(res)
    print(text)
    (P3 / "stats_h6.md").write_text(text, encoding="utf-8")
    json.dump(res, open(P3 / "stats_h6.json", "w"), indent=1)
    print(f"-> {P3 / 'stats_h6.md'}")


if __name__ == "__main__":
    main()
