"""Pre-specified statistics for Paper 3. Written 2026-11-29, while the v2 batch (gq #6756-6759)
was still running; see "Seen before this was written" at the end before reading any result.

Every inferential number in the paper comes from this file. Changing a test, a cell, a margin or
a decision rule after the data are in is an amendment: record it in FINDINGS with date and reason.
FINDINGS §8 holds the SHA-256 of this file and of analyze_dynamics.py (whose H5 definitions it
imports) at the time the specification was fixed.

CONVENTIONS (Paper 1 round 2, `ACTSNet_papers/r2_stats.py`, unless stated)
  * Unit of analysis: the cross-validation fold. Seeds/draws are averaged (or pooled) within fold.
  * Paired Wilcoxon signed-rank, EXACT: zero differences dropped (Wilcoxon 1945) and counted,
    midranks for ties, the null distribution of W+ enumerated by dynamic programming. Two-sided
    unless stated. Same algorithm as r2_stats.wilcoxon_exact (`--selftest` checks equality).
  * Effect size: matched-pairs rank-biserial r = (W+ - W-) / (W+ + W-).
  * 95 % CI of the mean paired difference: fold-level percentile bootstrap, 5000 resamples, seed 0.
  * Holm-Bonferroni within each family, over the FULL pre-specified family size m. A test whose
    data are missing counts as P = 1 (never rejected). (r2_stats computed Holm over the available
    tests only, which loosens the correction as tests drop out.)
  * Families are per hypothesis (deviation from PLAN §5's single ~20-test family: with 10 folds the
    smallest two-sided exact P is 0.002, so a 23-test family could only reject on 10/10 folds).
  * While a family is incomplete its P values are withheld (status only) unless --interim.

FAMILY H1 -- training (initialisation) variance, EEGNet vs BigCNN. Primary. m = 7.
  Data: split protocol v2, results/dyn_v2/{corpus}_{model}_f{frac}_d{draw}: draws 1-3 below 100 %,
  draw 0 at 100 %, inits 42/123/456, 10 folds. The two models saw identical subjects (asserted).
  Valid unit: a (fold, draw) whose inner-validation subjects (recorded `val_subjects`) hold >= 2
  classes. With one class the checkpoint rule cannot discriminate (FINDINGS §5-§6), so the spread
  across inits there is the selection rule's, not the model's. Fixed by the split, not by any
  outcome, and identical for both models.
  Per fold and model: pooled init SD = sqrt(mean over the fold's valid draws of the sample
  variance (ddof 1) of test balanced accuracy across the 3 inits). Folds without a valid unit drop.
  Test: d_f = SD_EEGNet - SD_BigCNN, two-sided exact Wilcoxon over folds.
  Cells: MDD 25, 50, 100 %; Cavanagh 10, 25, 50, 100 %.
  MDD 10 % is excluded by design: every unit has a single-class validation subject (30/30, split
  check of 2026-11-28, before any v2 result). It is reported descriptively.
  Decision rule (PLAN H1, falsification restricted to cells where the test can discriminate):
    falsified    if BigCNN's mean pooled init SD <= EEGNet's in >= 2 of the 3 cells at <= 25 %
                 (Cavanagh 10, Cavanagh 25, MDD 25), or BigCNN is significantly lower (Holm) in
                 any cell;
    supported    otherwise, if EEGNet is significantly lower (Holm) in >= 1 cell;
    inconclusive otherwise.

FAMILY H2 -- the linear ceiling: is a linear model on log band power non-inferior to EEGNet?
  Primary. m = 16 (4 corpora x 4 fractions).
  Non-inferiority at PLAN H2's own margin (linear reaches >= 95 % of EEGNet):
  d_f = L_f - 0.95 * E_f, one-sided exact Wilcoxon, alternative median(d) > 0.
  Linear model per cell: of LDA / logistic regression / linear SVM on the 95 log-variance features,
  the one with the highest mean inner-validation balanced accuracy over the cell's runs (never the
  test set; ties -> that order). Same rule as compare_linear.py.
  Pairing, so that both sides saw the same training subjects:
    MDD, Cavanagh  EEGNet = results/dyn_v2 (fold mean over draws x inits);
                   linear = results/linear_v2/{corpus}_{model}_logvar_f{frac}_d{draw}, run with
                   split protocol v2 (draw and inner split from (draw, fold)); fold mean over draws.
    SEED-IV, TUAB  EEGNet = Paper 1's published runs ($P1_RESULTS r2/{corpus}_eegnet_f{010,025,050},
                   planB/{corpus}_eegnet_f100); linear = results/linear_r2/{corpus}_{model}_logvar_f{frac},
                   run with Paper 1's round-2 split (class-stratified CRC32 draw and inner split,
                   both seeded by the run seed) and the same seeds; fold mean over seeds. These
                   EEGNet runs were reconstructed exactly from their logged `[gate]` lines
                   (SEED-IV 75/75/75/45, TUAB 30 x 4 runs), so the linear reruns see the same subjects.
  (The September linear runs under results/linear used the irreproducible hash() draw and are
  not paired below 100 %; FINDINGS §4. They are not used.)
  Decision rule (PLAN H2):
    supported  non-inferior (Holm) at 100 % on MDD and TUAB, and mean linear / mean EEGNet >= 0.95
               at every fraction on MDD and TUAB;
    falsified  linear trails EEGNet by more than 0.05 (mean fold difference) at 100 % on MDD;
    partial    otherwise. SEED-IV and Cavanagh are reported against the same rule.
  Descriptive (no correction): the two-sided difference test per cell, for "linear is better" claims.

FAMILY H5 -- training dynamics, EEGNet vs BigCNN. Supporting. m = 14 (2 metrics x the 7 H1 cells).
  Same runs, same valid units as H1. Definitions from analyze_dynamics.py with the parameters pinned
  here: smoothing 5, tail 20, settle tolerance 0.02, chance margin 0.05.
  H5a settle epoch: per fold, median settle epoch over the model's usable runs (valid unit and val
      plateau >= chance + 0.05). Folds where either model has none drop. Note: "usable" depends on
      the run's outcome, so this one is the weaker of the two.
  H5b checkpoint arbitrariness: per fold, sqrt(mean over valid units of the variance of the
      selected epoch across the 3 inits). All runs in valid units.
  Tests: EEGNet - BigCNN, two-sided exact Wilcoxon over folds.
  Reading (PLAN H5): consistent with H5 if EEGNet is significantly lower (Holm) on at least one
  metric in at least one cell and significantly higher nowhere.
  Not tested: fit epoch (training loss), because its direction was already seen (§7); descriptive.

FAMILY H4 -- ACTSNet's channel grouping. Supporting. m = 2. Data pending (PLAN §3E/§8).
  identity vs random multi-scale grouping, MDD and SEED-IV at 100 %, fold-level balanced accuracy,
  two-sided exact Wilcoxon; results/grouping/{corpus}_actsnet_{identity,random}_f100.

H3 is a descriptive criterion, not a test: |r| > 0.5 between EEGNet's depthwise spatial-spectral
weights (19 channels x 5 bands) and the LDA weights, computed by eegnet_filters.py (not yet written).

SEEN BEFORE THIS WAS WRITTEN (so the reader can discount accordingly)
  * All v1 results (FINDINGS §1-§4), including the H2 linear-vs-EEGNet table of §2 (unpaired draws).
  * v2, complete: MDD 10 % for EEGNet and BigCNN (means, variance components, fit epoch,
    first-eligible share; §7). MDD 10 % is excluded from H1/H5 on the design ground above, which
    was established before the v2 runs (§5, split check of 2026-11-28).
  * v2, partial: MDD 25 % BigCNN draws 1-2 and Cavanagh 10 % (EEGNet draw 1, BigCNN draws 1-2)
    were in the §7 tables (component SDs, first-eligible, fit epoch). No pooled-SD or settle-epoch
    test on any H1/H5 cell was computed before this file was written.

    source env.sh
    $P3_PY scripts/stats_paper3.py --status       # completeness only, no numbers
    $P3_PY scripts/stats_paper3.py                # tests of complete families -> results/stats_paper3.md/.json
    $P3_PY scripts/stats_paper3.py --selftest     # exact Wilcoxon vs Paper 1 / scipy, Holm
"""
import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_dynamics import subject_classes, summarise_run  # noqa: E402

P3 = Path(os.environ.get("P3_RESULTS", HERE.parent / "results"))
P1 = Path(os.environ.get("P1_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")))

INITS = [42, 123, 456]
LINEAR = ["lda", "logreg", "svm"]
NI_RATIO = 0.95
H5_PARAMS = Namespace(smooth=5, tail=20, tol=0.02, margin=0.05)
H1_CELLS = [("mumtaz", 25), ("mumtaz", 50), ("mumtaz", 100),
            ("cavanagh", 10), ("cavanagh", 25), ("cavanagh", 50), ("cavanagh", 100)]
H1_LOW = [("cavanagh", 10), ("cavanagh", 25), ("mumtaz", 25)]
H2_CELLS = [(ds, f) for ds in ("mumtaz", "cavanagh", "seed_iv", "tuab") for f in (10, 25, 50, 100)]
LABEL = {"mumtaz": "MDD", "cavanagh": "Cavanagh", "seed_iv": "SEED-IV", "tuab": "TUAB"}


# ── statistics ────────────────────────────────────────────────────────────────
def midranks(a, tol=1e-12):
    order = np.argsort(a)
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and abs(a[order[j + 1]] - a[order[i]]) < tol:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def signed_rank_exact(d):
    """Exact Wilcoxon signed-rank on paired differences: two-sided and one-sided (greater) P."""
    d = np.asarray(d, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    n_zero, n = len(d) - len(nz), len(nz)
    if n == 0:
        return {"p_two": 1.0, "p_greater": 1.0, "n_used": 0, "n_zero": n_zero, "rb": 0.0}
    ranks = midranks(np.abs(nz))
    w_plus, total = ranks[nz > 0].sum(), ranks.sum()
    mu = total / 2
    r2 = np.rint(ranks * 2).astype(int)              # doubled ranks: integers even with midranks
    dist = np.zeros(r2.sum() + 1)
    dist[0] = 1.0
    for r in r2:
        new = dist.copy()
        new[r:] += dist[:-r]
        dist = new
    dist /= dist.sum()
    w = np.arange(len(dist)) / 2
    return {"p_two": float(min(1.0, dist[np.abs(w - mu) >= abs(w_plus - mu) - 1e-9].sum())),
            "p_greater": float(min(1.0, dist[w >= w_plus - 1e-9].sum())),
            "n_used": n, "n_zero": n_zero, "rb": float((2 * w_plus - total) / total)}


def boot_ci(d, n=5000, seed=0):
    rng = np.random.RandomState(seed)
    d = np.asarray(d)
    m = d[rng.randint(0, len(d), size=(n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(ps):
    """Holm-adjusted P over the full family; None (missing) counts as P = 1."""
    p = np.array([1.0 if x is None else x for x in ps], dtype=float)
    m, adj, prev = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        prev = max(prev, min(1.0, p[i] * (m - rank)))
        adj[i] = prev
    return adj.tolist()


def paired_test(a, b, label, alternative="two-sided", shift=1.0):
    """a, b: {fold: value}. d = a - shift * b over common folds."""
    if a is None or b is None:
        return {"label": label, "missing": True}             # data not there yet
    ks = sorted(set(a) & set(b))
    if not ks:                                                # data there, no fold to compare
        return {"label": label, "missing": False, "testable": False, "n": 0, "p": None}
    av, bv = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
    d = av - shift * bv
    st = signed_rank_exact(d)
    return {"label": label, "missing": False, "testable": True, "n": len(ks), "a": float(av.mean()),
            "b": float(bv.mean()), "delta": float((av - bv).mean()),
            "ci_delta": boot_ci(av - bv), "rb": st["rb"], "n_zero": st["n_zero"],
            "alternative": alternative, "shift": shift,
            "p": st["p_greater"] if alternative == "greater" else st["p_two"]}


# ── data: split protocol v2 runs ──────────────────────────────────────────────
def load_v2(dyn, ds, model, frac):
    """{(fold, draw, seed): record} for a complete cell, else None."""
    draws = [0] if frac == 100 else [1, 2, 3]
    out, meta = {}, None
    for d in draws:
        run = dyn / f"{ds}_{model}_f{frac:03d}_d{d}"
        if not (run / "per_fold.json").exists():
            return None
        meta = json.load(open(run / "summary.json"))
        for r in json.load(open(run / "per_fold.json")):
            out[(r["fold"], d, r["seed"])] = dict(r, _run=str(run), _draw=d,
                                                  _n_classes=meta["n_classes"],
                                                  _warmup=int(meta.get("warmup_epochs", 0)))
    folds = {k[0] for k in out}
    if len(out) != len(folds) * len(draws) * len(INITS) or len(folds) < 2:
        return None
    return out


def valid_units(runs_a, runs_b, classes):
    """{(fold, draw): bool} -- inner-val set has >= 2 classes; asserts both models share subjects."""
    units = {}
    for (f, d, s), r in runs_a.items():
        rb = runs_b[(f, d, s)]
        assert r["val_subjects"] == rb["val_subjects"] and r["train_subjects"] == rb["train_subjects"], \
            f"models not paired at fold {f} draw {d} seed {s}"
        units[(f, d)] = len({classes[u] for u in r["val_subjects"]}) >= 2
    return units


def pooled_sd(runs, units, key):
    """{fold: sqrt(mean over valid draws of the across-init variance of `key`)}."""
    out = {}
    for f in sorted({u[0] for u in units}):
        vs = [np.var([runs[(f, d, s)][key] for s in INITS], ddof=1)
              for (ff, d), ok in units.items() if ff == f and ok]
        if vs:
            out[f] = float(np.sqrt(np.mean(vs)))
    return out


def settle_by_fold(runs, units, classes):
    per = {}
    for (f, d, s), r in runs.items():
        if not units[(f, d)]:
            continue
        hist = json.load(open(Path(r["_run"]) / "history" / f"f{f}_s{s}.json"))
        sm = summarise_run(hist, r, r["_n_classes"], r["_warmup"], classes, H5_PARAMS)
        if sm and sm["status"] == "usable":
            per.setdefault(f, []).append(sm["settle_epoch"])
    return {f: float(np.median(v)) for f, v in per.items()}


# ── data: linear and Paper 1 runs ─────────────────────────────────────────────
def fold_mean(paths, key="balanced_accuracy"):
    """Mean of `key` per fold over all records of the given per_fold.json files; + seed set."""
    acc, val, seeds = {}, [], set()
    for p in paths:
        if not Path(p).exists():
            return None, None, None
        for r in json.load(open(p)):
            acc.setdefault(r["fold"], []).append(r[key])
            seeds.add(r.get("seed"))
            if r.get("inner_val_balacc") is not None:
                val.append(r["inner_val_balacc"])
    return ({f: float(np.mean(v)) for f, v in acc.items()},
            float(np.mean(val)) if val else -1.0, seeds)


def h2_sides(ds, frac, dyn, lin_v2, lin_r2):
    """(linear {fold: bacc}, chosen model, EEGNet {fold: bacc}) for one H2 cell, or Nones."""
    if ds in ("mumtaz", "cavanagh"):
        e = load_v2(dyn, ds, "eegnet", frac)
        eeg = None if e is None else {f: float(np.mean([r["balanced_accuracy"] for k, r in e.items()
                                                       if k[0] == f])) for f in {k[0] for k in e}}
        draws = [0] if frac == 100 else [1, 2, 3]
        cands = {m: fold_mean([lin_v2 / f"{ds}_{m}_logvar_f{frac:03d}_d{d}" / "per_fold.json"
                               for d in draws]) for m in LINEAR}
        eeg_seeds = None
    else:
        rel = f"planB/{ds}_eegnet_f100" if frac == 100 else f"r2/{ds}_eegnet_f{frac:03d}"
        eeg, _, eeg_seeds = fold_mean([P1 / rel / "per_fold.json"])
        cands = {m: fold_mean([lin_r2 / f"{ds}_{m}_logvar_f{frac:03d}" / "per_fold.json"])
                 for m in LINEAR}
    if eeg is None or any(c[0] is None for c in cands.values()):
        return None, None, eeg                    # choose only once all three models are in
    best = max(LINEAR, key=lambda m: cands[m][1])  # ties -> LINEAR order
    lin, _, lin_seeds = cands[best]
    if eeg_seeds is not None:
        assert lin_seeds == eeg_seeds, f"{ds} {frac}%: linear seeds {lin_seeds} != EEGNet {eeg_seeds}"
    return lin, best, eeg


def load_folds(path):
    m, _, _ = fold_mean([path])
    return m


# ── families ──────────────────────────────────────────────────────────────────
def family_h1_h5(dyn):
    h1, h5, desc, cls = [], [], [], {}
    for ds, frac in sorted(set(H1_CELLS) | {("mumtaz", 10)}):
        if ds not in cls:
            cls[ds] = subject_classes(ds)
        a, b = load_v2(dyn, ds, "eegnet", frac), load_v2(dyn, ds, "bigcnn", frac)
        tag = f"{LABEL[ds]} {frac}%"
        if a is None or b is None:
            if (ds, frac) in H1_CELLS:
                h1.append({"label": f"{tag}: init SD, EEGNet - BigCNN", "missing": True})
                h5 += [{"label": f"{tag}: settle epoch, EEGNet - BigCNN", "missing": True},
                       {"label": f"{tag}: selected-epoch SD, EEGNet - BigCNN", "missing": True}]
            continue
        units = valid_units(a, b, cls[ds])
        sd_a = pooled_sd(a, units, "balanced_accuracy")
        sd_b = pooled_sd(b, units, "balanced_accuracy")
        info = {"valid_units": int(sum(units.values())), "units": len(units)}
        if (ds, frac) not in H1_CELLS:
            all_units = {k: True for k in units}
            desc.append({"label": f"{tag} (excluded by design)", **info,
                         "init_sd_all_units": [float(np.mean(list(pooled_sd(a, all_units, "balanced_accuracy").values()))),
                                               float(np.mean(list(pooled_sd(b, all_units, "balanced_accuracy").values())))]})
            continue
        h1.append({**paired_test(sd_a, sd_b, f"{tag}: init SD, EEGNet - BigCNN"), **info,
                   "cell": [ds, frac]})
        h5.append({**paired_test(settle_by_fold(a, units, cls[ds]), settle_by_fold(b, units, cls[ds]),
                                 f"{tag}: settle epoch, EEGNet - BigCNN"), **info, "cell": [ds, frac]})
        h5.append({**paired_test(pooled_sd(a, units, "best_epoch"), pooled_sd(b, units, "best_epoch"),
                                 f"{tag}: selected-epoch SD, EEGNet - BigCNN"), **info,
                   "cell": [ds, frac]})
    return h1, h5, desc


def family_h2(dyn, lin_v2, lin_r2):
    out, desc = [], []
    for ds, frac in H2_CELLS:
        lin, model, eeg = h2_sides(ds, frac, dyn, lin_v2, lin_r2)
        lab = f"{LABEL[ds]} {frac}%: linear >= {NI_RATIO} x EEGNet"
        t = paired_test(lin, eeg, lab, alternative="greater", shift=NI_RATIO)
        t.update({"linear_model": model, "cell": [ds, frac]})
        if t.get("testable"):
            t["ratio"] = t["a"] / t["b"]
            desc.append(paired_test(lin, eeg, f"{LABEL[ds]} {frac}%: linear - EEGNet (two-sided)"))
        out.append(t)
    return out, desc


def family_h4(grouping):
    out = []
    for ds in ("mumtaz", "seed_iv"):
        a = load_folds(grouping / f"{ds}_actsnet_identity_f100" / "per_fold.json")
        b = load_folds(grouping / f"{ds}_actsnet_random_f100" / "per_fold.json")
        out.append(paired_test(a, b, f"{LABEL[ds]} 100%: ACTSNet identity - random grouping"))
    return out


def decide_h1(T):
    by = {tuple(t["cell"]): t for t in T}
    low_le = sum(by[c]["a"] >= by[c]["b"] for c in H1_LOW     # a = EEGNet SD, b = BigCNN SD
                 if by[c].get("testable"))
    T = [t for t in T if t.get("testable")]
    big_sig = any(t["p_holm"] < 0.05 and t["delta"] > 0 for t in T)
    eeg_sig = any(t["p_holm"] < 0.05 and t["delta"] < 0 for t in T)
    if low_le >= 2 or big_sig:
        return f"falsified (BigCNN <= EEGNet in {low_le}/3 cells at <=25 %; BigCNN significantly lower: {big_sig})"
    return "supported" if eeg_sig else "inconclusive"


def decide_h2(T):
    by = {tuple(t["cell"]): t for t in T}
    if not all(t.get("testable") for t in T):
        return "undetermined (a cell has no comparable fold)"
    ni_full = all(by[(ds, 100)]["p_holm"] < 0.05 for ds in ("mumtaz", "tuab"))
    ratios = all(by[(ds, f)]["ratio"] >= NI_RATIO for ds in ("mumtaz", "tuab") for f in (10, 25, 50, 100))
    if by[("mumtaz", 100)]["delta"] < -0.05:
        return "falsified (linear trails EEGNet by > 0.05 at MDD 100 %)"
    return "supported" if (ni_full and ratios) else (
        f"partial (non-inferior at 100 % MDD+TUAB: {ni_full}; ratio >= {NI_RATIO} everywhere on MDD+TUAB: {ratios})")


def decide_h5(T):
    T = [t for t in T if t.get("testable")]
    lower = any(t["p_holm"] < 0.05 and t["delta"] < 0 for t in T)
    higher = any(t["p_holm"] < 0.05 and t["delta"] > 0 for t in T)
    return "consistent with H5" if lower and not higher else "not consistent with H5"


# ── report ────────────────────────────────────────────────────────────────────
def finish(name, T, decide, interim):
    complete = all(not t["missing"] for t in T)
    adj = holm([t.get("p") if not t["missing"] else None for t in T])
    for t, a in zip(T, adj):
        t["p_holm"] = a
    head = f"## {name} -- {sum(not t['missing'] for t in T)}/{len(T)} tests have data"
    lines = [head, ""]
    if not complete and not interim:
        lines += ["P values withheld until the family is complete (use --interim to override).", ""]
        lines += [f"- {t['label']}: {'pending' if t['missing'] else 'ready'}" for t in T]
        return lines + [""], None
    lines += ["| test | n | A | B | Δ (A−B) [95% CI] | r | P | P Holm |", "|---|---|---|---|---|---|---|---|"]
    for t in T:
        if t["missing"]:
            lines.append(f"| {t['label']} | — | | | | | pending | (1) |")
            continue
        if not t["testable"]:
            lines.append(f"| {t['label']} | 0 | | | | | not testable (no fold) | (1) |")
            continue
        extra = f" ({t['linear_model']})" if t.get("linear_model") else ""
        lines.append(
            f"| {t['label']}{extra} | {t['n']} | {t['a']:.3f} | {t['b']:.3f} | {t['delta']:+.3f} "
            f"[{t['ci_delta'][0]:+.3f}, {t['ci_delta'][1]:+.3f}] | {t['rb']:+.2f} | "
            f"{t['p']:.4f} | {t['p_holm']:.4f}{' *' if t['p_holm'] < 0.05 else ''} |")
    verdict = decide(T) if complete else "pending (family incomplete)"
    return lines + ["", f"**Decision:** {verdict}", ""], verdict


def selftest():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(300):                                   # tie-free: scipy exact as reference
        d = rng.normal(0.02, 0.05, rng.integers(5, 16))
        st = signed_rank_exact(d)
        worst = max(worst, abs(st["p_two"] - wilcoxon(d, method="exact").pvalue),
                    abs(st["p_greater"] - wilcoxon(d, alternative="greater", method="exact").pvalue))
    print(f"vs scipy exact (no ties, 300 cases): max |ΔP| = {worst:.2e}")
    p1 = os.environ.get("ACTSNET_P1", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, p1)
    from r2_stats import wilcoxon_exact
    worst = 0.0
    for _ in range(300):                                   # with ties and zeros: Paper 1 as reference
        d = np.round(rng.normal(0.01, 0.05, rng.integers(5, 16)), 2)
        worst = max(worst, abs(signed_rank_exact(d)["p_two"] - wilcoxon_exact(d)[0]))
    print(f"vs Paper 1 r2_stats.wilcoxon_exact (ties + zeros, 300 cases): max |ΔP| = {worst:.2e}")
    print("holm([0.01, 0.04, 0.03, None]) =", np.round(holm([0.01, 0.04, 0.03, None]), 4).tolist(),
          "(expect [0.04, 0.09, 0.09, 1.0])")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dyn", default=str(P3 / "dyn_v2"))
    ap.add_argument("--linear_v2", default=str(P3 / "linear_v2"))
    ap.add_argument("--linear_r2", default=str(P3 / "linear_r2"))
    ap.add_argument("--grouping", default=str(P3 / "grouping"))
    ap.add_argument("--out", default=str(P3 / "stats_paper3.md"))
    ap.add_argument("--status", action="store_true", help="completeness only, no numbers")
    ap.add_argument("--interim", action="store_true", help="show P values of incomplete families")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    dyn = Path(args.dyn)
    h1, h5, desc15 = family_h1_h5(dyn)
    h2, desc2 = family_h2(dyn, Path(args.linear_v2), Path(args.linear_r2))
    h4 = family_h4(Path(args.grouping))
    fams = [("H1 training variance (primary)", h1, decide_h1),
            ("H2 linear non-inferiority (primary)", h2, decide_h2),
            ("H5 training dynamics (supporting)", h5, decide_h5),
            ("H4 channel grouping (supporting)", h4, lambda T: "see table")]
    if args.status:
        for name, T, _ in fams:
            print(f"{name}: {sum(not t['missing'] for t in T)}/{len(T)} tests have data")
            for t in T:
                print(f"   {'ready  ' if not t['missing'] else 'pending'} {t['label']}")
        return

    lines = ["# Paper 3 -- pre-specified tests (scripts/stats_paper3.py)", ""]
    verdicts = {}
    for name, T, decide in fams:
        block, verdict = finish(name, T, decide, args.interim)
        lines += block
        verdicts[name] = verdict
    if all(not t["missing"] for t in h1 + h5):
        lines += ["## Descriptive (not tested)", ""]
        for d in desc15:
            lines.append(f"- {d['label']}: valid units {d['valid_units']}/{d['units']}; pooled init SD over "
                         f"all units EEGNet {d['init_sd_all_units'][0]:.3f}, BigCNN {d['init_sd_all_units'][1]:.3f}")
    if all(not t["missing"] for t in h2):
        for d in desc2:
            lines.append(f"- {d['label']}: Δ {d['delta']:+.3f} [{d['ci_delta'][0]:+.3f}, "
                         f"{d['ci_delta'][1]:+.3f}], P {d['p']:.4f} (uncorrected)")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"families": {n: T for n, T, _ in fams}, "verdicts": verdicts,
               "descriptive": {"h1_h5": desc15, "h2_two_sided": desc2}},
              open(Path(args.out).with_suffix(".json"), "w"), indent=1)
    print("\n".join(lines))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
