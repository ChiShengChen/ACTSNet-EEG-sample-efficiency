"""Round-2 statistics for JMIR ms#107929 (Reviewer V #4, editor #3/#7).

One place that turns results/**/per_fold.json into every number the manuscript reports.

  * unit of analysis = cross-validation fold (BACC averaged over seeds within a fold)
  * paired Wilcoxon signed-rank, two-sided, EXACT: all 2^n sign assignments of the
    midranks of |d| are enumerated (n <= 15 here, so at most 32768). Zero differences
    are dropped before ranking (Wilcoxon 1945) and counted. No normal approximation.
  * Holm-Bonferroni over the pre-specified family
  * 95% CI of the mean paired difference: fold-level percentile bootstrap, 5000 resamples

    python r2_stats.py            # prints the family table; writes results/r2/family.json
"""
import json
import os
from itertools import product

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def load(d, key="balanced_accuracy"):
    """{fold: mean over seeds} for a results directory (relative to results/)."""
    p = os.path.join(ROOT, "results", d, "per_fold.json")
    if not os.path.exists(p):
        return None
    acc = {}
    for x in json.load(open(p)):
        acc.setdefault(x["fold"], []).append(x[key])
    return {f: float(np.mean(v)) for f, v in acc.items()}


def mean_sd(d, key="balanced_accuracy"):
    """Mean and SD over folds (seed-averaged within fold), as reported in the tables."""
    a = load(d, key)
    if a is None:
        return None
    v = np.array([a[f] for f in sorted(a)])
    return float(v.mean()), float(v.std(ddof=0)), len(v)


def n_seeds(d):
    p = os.path.join(ROOT, "results", d, "per_fold.json")
    return len({x["seed"] for x in json.load(open(p))}) if os.path.exists(p) else 0


def wilcoxon_exact(d):
    """Two-sided exact signed-rank P for paired differences d; returns (p, n_used, n_zero)."""
    d = np.asarray(d, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    n_zero = len(d) - len(nz)
    n = len(nz)
    if n == 0:
        return 1.0, 0, n_zero
    a = np.abs(nz)
    order = np.argsort(a)
    ranks = np.empty(n)
    i = 0
    while i < n:                                   # midranks for ties
        j = i
        while j + 1 < n and abs(a[order[j + 1]] - a[order[i]]) < 1e-12:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    w_obs = ranks[nz > 0].sum()
    mu = ranks.sum() / 2
    dev = abs(w_obs - mu)
    # distribution of W+ under H0 by dynamic programming over doubled ranks (exact, ties ok)
    r2 = np.rint(ranks * 2).astype(int)
    dist = np.zeros(r2.sum() + 1)
    dist[0] = 1.0
    for r in r2:
        new = dist.copy()
        new[r:] += dist[:-r] if r else dist
        dist = new
    dist /= dist.sum()
    w = np.arange(len(dist)) / 2
    p = float(dist[np.abs(w - mu) >= dev - 1e-9].sum())
    return min(1.0, p), n, n_zero


def boot_ci(d, n=5000, seed=0):
    rng = np.random.RandomState(seed)
    d = np.asarray(d)
    m = d[rng.randint(0, len(d), size=(n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(a_dir, b_dir, label):
    a, b = load(a_dir), load(b_dir)
    if a is None or b is None:
        return dict(label=label, a_dir=a_dir, b_dir=b_dir, missing=True)
    k = sorted(set(a) & set(b))
    av = np.array([a[i] for i in k]); bv = np.array([b[i] for i in k])
    d = av - bv
    p, n_used, n_zero = wilcoxon_exact(d)
    lo, hi = boot_ci(d)
    return dict(label=label, a_dir=a_dir, b_dir=b_dir, n=len(k), n_zero=n_zero, a=float(av.mean()),
                b=float(bv.mean()), delta=float(d.mean()), ci=(lo, hi), p=p, missing=False)


def holm(C):
    done = [c for c in C if not c.get("missing")]
    m = len(done)
    order = sorted(range(m), key=lambda i: done[i]["p"])
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, done[i]["p"] * (m - rank))
        prev = max(prev, adj)
        done[i]["p_holm"] = prev
    return m


def fmt_p(p):
    """JMIR style: two decimals, no leading zero; three when <.01 or within .005 of .05;
    '<.001' below that."""
    if p < 0.001:
        return "<.001"
    if p < 0.01 or 0.045 <= p < 0.055:             # three decimals where two would mislead
        return f"{p:.3f}"[1:]
    if p > 0.99:
        return ">.99"
    return f"{p:.2f}"[1:]


# ── where every run lives, and the formatting used by the manuscript ──────────
FRACS = [("f010", 0.10), ("f025", 0.25), ("f050", 0.50), ("f100", 1.00)]
_FULL = {
    "seed_iv": dict(v1="seed_iv", eegnet="planB/seed_iv_eegnet_f100", shallowconv="seed_iv_shallowconv",
                    bigcnn="planB/seed_iv_bigcnn_f100", tapnet="planB/seed_iv_tapnet_f100",
                    transformer="planB/seed_iv_transformer_f100",
                    bigcnnproto="planC/seed_iv_bigcnnproto_f100", ac_softmax="ablation/seed_iv_ac_softmax",
                    no_multiscale="planC/seed_iv_no_multiscale", episodic="planC/seed_iv_episodic"),
    "tuab": dict(v1="tuab", eegnet="planB/tuab_eegnet_f100", shallowconv="tuab_shallowconv",
                 bigcnn="planB/tuab_bigcnn_f100", tapnet="planB/tuab_tapnet_f100",
                 transformer="planB/tuab_transformer_f100"),
    "mumtaz": dict(v1="h1_recheck/mumtaz_v1_f100", eegnet="h1_recheck/mumtaz_eegnet_f100",
                   shallowconv="h1_recheck/mumtaz_shallowconv_f100", bigcnn="h1_recheck/mumtaz_bigcnn_f100",
                   tapnet="planB/mumtaz_tapnet_f100", transformer="planB/mumtaz_transformer_f100",
                   bigcnnproto="planC/mumtaz_bigcnnproto_f100", ac_softmax="planC/mumtaz_ac_softmax_f100",
                   no_multiscale="planC/mumtaz_no_multiscale", episodic="planC/mumtaz_episodic"),
    "cavanagh": dict(v1="cavanagh_v1", eegnet="planB/cavanagh_eegnet_f100", bigcnn="planB/cavanagh_bigcnn_f100",
                     tapnet="planB/cavanagh_tapnet_f100", transformer="planB/cavanagh_transformer_f100"),
}


def loc(ds, model, tag="f100"):
    """Results directory of (corpus, model, training fraction).

    Full-data runs are those of the previous round (their protocol did not change);
    every point below 100% and every ACTSNet-c run is a round-2 run in results/r2/.
    """
    if tag == "f100" and model in _FULL[ds]:
        return _FULL[ds][model]
    return f"r2/{ds}_{model}_{tag}"


def vec(d, key="balanced_accuracy"):
    """Fold-level values (seeds averaged within fold), ordered by fold. Fails if missing."""
    a = load(d, key)
    if a is None:
        raise FileNotFoundError(f"results/{d}/per_fold.json")
    return np.array([a[f] for f in sorted(a)])


def aulc(ds, model, key="balanced_accuracy"):
    """Area under the learning curve over 10-100%, divided by the interval width (0.9)."""
    ys = [vec(loc(ds, model, t), key).mean() for t, _ in FRACS]
    xs = [f for _, f in FRACS]
    return float(sum((xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) / 2 for i in range(3)) / 0.9)


DEC = 3   # decimals for balanced accuracy, AUROC and their differences, everywhere
#           (round 3, editor comment 4: three decimals, and every difference the manuscript
#           reports is the difference of the two values as displayed -- see shown())


def f(x):
    return f"{x:.{DEC}f}"


def f2(x):
    """Two decimals: proportions of small counts (sensitivity, specificity, recall)."""
    return f"{x:.2f}"


def shown(x):
    """The value as the manuscript displays it (rounded to DEC decimals)."""
    return float(f(x))


def diff_shown(a, b):
    """Difference of two means as displayed, so it can be recomputed from the tables."""
    return round(shown(a) - shown(b), DEC)


def fd(x):
    """Signed difference with a true minus sign; a value that rounds to zero has no sign."""
    s = f"{abs(x):.{DEC}f}"
    if float(s) == 0:
        return s
    return ("+" if x > 0 else "\u2212") + s


def m(d, key="balanced_accuracy"):
    return f(vec(d, key).mean())


def msd(d, key="balanced_accuracy"):
    v = vec(d, key)
    return f"{f(v.mean())} ({f(v.std(ddof=0))})"


def pair(a_dir, b_dir, key="balanced_accuracy"):
    """Paired comparison a - b at the fold level: exact Wilcoxon + bootstrap CI."""
    a, b = load(a_dir, key), load(b_dir, key)
    if a is None or b is None:
        raise FileNotFoundError(a_dir if a is None else b_dir)
    k = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in k])
    p, n_used, n_zero = wilcoxon_exact(d)
    lo, hi = boot_ci(d)
    return dict(n=len(k), a=float(np.mean([a[i] for i in k])), b=float(np.mean([b[i] for i in k])),
                delta=float(d.mean()), ci=(lo, hi), p=p, n_zero=n_zero,
                n_pos=int((d > 1e-12).sum()), n_neg=int((d < -1e-12).sum()))


# ── pre-specified family ──────────────────────────────────────────────────────
# Same 26 questions as the previous round, re-pointed at the round-2 runs where the
# learning-curve draws changed; the two ShallowConvNet comparisons trained at batch 256
# (SEED-IV, TUAB) are removed from the family (Reviewer V #5); the corrected-AC-branch
# comparisons are added (Reviewer V #1). Full-data rows are unchanged runs.
def family():
    F = lambda ds, m, t: f"r2/{ds}_{m}_{t}"                       # noqa: E731
    C = []
    add = lambda a, b, lab: C.append(compare(a, b, lab))           # noqa: E731
    add("seed_iv", "planB/seed_iv_eegnet_f100", "SEED-IV 100%: ACTSNet vs EEGNet")
    add("tuab", "planB/tuab_eegnet_f100", "TUAB 100%: ACTSNet vs EEGNet")
    add("h1_recheck/mumtaz_v1_f100", "h1_recheck/mumtaz_eegnet_f100", "MDD 100%: ACTSNet vs EEGNet")
    add("cavanagh_v1", "planB/cavanagh_eegnet_f100", "Cavanagh 100%: ACTSNet vs EEGNet")
    for t, pc in [("f010", "10%"), ("f025", "25%"), ("f050", "50%")]:
        add(F("seed_iv", "v1", t), F("seed_iv", "eegnet", t), f"SEED-IV {pc}: ACTSNet vs EEGNet")
        add(F("mumtaz", "v1", t), F("mumtaz", "eegnet", t), f"MDD {pc}: ACTSNet vs EEGNet")
    for t, pc in [("f010", "10%"), ("f025", "25%")]:
        add(F("mumtaz", "v1", t), F("mumtaz", "bigcnn", t), f"MDD {pc}: ACTSNet vs BigCNN")
        add(F("seed_iv", "v1", t), F("seed_iv", "bigcnn", t), f"SEED-IV {pc}: ACTSNet vs BigCNN")
        add(F("cavanagh", "v1", t), F("cavanagh", "bigcnn", t), f"Cavanagh {pc}: ACTSNet vs BigCNN")
    add("h1_recheck/mumtaz_v1_f100", "h1_recheck/mumtaz_shallowconv_f100", "MDD 100%: ACTSNet vs ShallowConvNet")
    add("seed_iv", "planB/seed_iv_tapnet_f100", "SEED-IV 100%: ACTSNet vs TapNet (adds LSTM branch)")
    add("seed_iv", "ablation/seed_iv_ac_softmax", "SEED-IV 100%: prototypical vs softmax head")
    add("seed_iv", "planC/seed_iv_no_multiscale", "SEED-IV 100%: with vs without multi-scale branch")
    add("seed_iv", "planC/seed_iv_episodic", "SEED-IV 100%: default vs disjoint support/query")
    add(F("seed_iv", "bigcnnproto", "f025"), F("seed_iv", "bigcnn", "f025"), "SEED-IV 25%: BigCNN proto vs softmax head")
    add(F("seed_iv", "bigcnnproto", "f050"), F("seed_iv", "bigcnn", "f050"), "SEED-IV 50%: BigCNN proto vs softmax head")
    add("planC/mumtaz_bigcnnproto_f100", "h1_recheck/mumtaz_bigcnn_f100", "MDD 100%: BigCNN proto vs softmax head")
    # corrected AC branch (ACTSNet-c) versus the released implementation
    for ds, name, full in [("seed_iv", "SEED-IV", "seed_iv"), ("mumtaz", "MDD", "h1_recheck/mumtaz_v1_f100"),
                           ("cavanagh", "Cavanagh", "cavanagh_v1"), ("tuab", "TUAB", "tuab")]:
        add(F(ds, "acfix", "f100"), full, f"{name} 100%: ACTSNet-c vs ACTSNet")
        add(F(ds, "acfix", "f010"), F(ds, "v1", "f010"), f"{name} 10%: ACTSNet-c vs ACTSNet")
    m = holm(C)
    return C, m


if __name__ == "__main__":
    C, m = family()
    print(f"{'comparison':<50}{'n':>3} {'A':>6} {'B':>6} {'Δ':>7} {'95% CI':>18} {'P':>6} {'P_Holm':>7}")
    for c in C:
        if c.get("missing"):
            print(f"{c['label']:<50}  (pending: {c['a_dir'] if load(c['a_dir']) is None else c['b_dir']})")
            continue
        # Δ as reported: the difference of the two displayed means (the CI and the P values come
        # from the unrounded fold-level differences); the unrounded mean difference stays in "delta".
        c["delta_displayed"] = diff_shown(c["a"], c["b"])
        print(f"{c['label']:<50}{c['n']:>3} {c['a']:>6.3f} {c['b']:>6.3f} {c['delta_displayed']:>+7.3f} "
              f"[{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] {fmt_p(c['p']):>6} {fmt_p(c['p_holm']):>7}"
              + (f"  ({c['n_zero']} zero)" if c["n_zero"] else ""))
    done = sum(1 for c in C if not c.get("missing"))
    print(f"\nfamily size {len(C)}; {done} available now (Holm computed over the available {m}).")
    os.makedirs(os.path.join(ROOT, "results", "r2"), exist_ok=True)
    json.dump(C, open(os.path.join(ROOT, "results", "r2", "family.json"), "w"), indent=1)
