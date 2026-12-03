"""H2, the linear ceiling: how far do linear models on band power get, under the exact
protocol the deep models were trained with?

The claim under test (PLAN.md, H2) is that small-cohort clinical EEG decoding is nearly
linear in log band power, so a 5k-parameter CNN is already close to the ceiling and extra
capacity buys variance rather than accuracy. This script produces the linear side of that
comparison.

Protocol, copied from the Paper 1 drivers rather than reimplemented: the same cache, the
same LeaveOneGroupOut / GroupKFold(10) split rule, the same group-disjoint inner-validation
split, the same subject-level subsampling for the learning curve, the same three seeds, and
the same metrics dict. `per_fold.json` / `summary.json` therefore have the schema that
`stats_paper1.py`, `analyze_h1.py` and `plot_curves_matched.py` already read.

Features, per window, from the (N, C*S, T) cache the deep models ingest:

    logvar   log variance of each of the C*S = 95 (channel x sub-band) rows. The pipeline
             has already band-passed into 5 sub-bands and z-scored each row within the
             window, so this is log relative band power: the classical feature, and the one
             EEGNet's depthwise layer is built to learn (H3 compares the weights).
    cov      tangent-space projection of the 19x19 broadband covariance (Riemannian mean as
             the reference point, estimated on the inner-training fold only). The standard
             strong classical baseline; requires pyriemann, skipped with a note if absent.

Models: shrinkage LDA (Ledoit-Wolf), L2 logistic regression, linear SVM. All are fit on
standardised features with statistics estimated on the inner-training split only, so no
information crosses the subject boundary. The inner-validation split selects the one
hyperparameter each model has (C for LR/SVM), mirroring the deep models' use of it for
epoch selection.

    source env.sh
Which subjects each run sees (--split), so that the linear side is PAIRED with the deep runs
it is compared with in stats_paper3.py (H2, FINDINGS §8):

    v2  split protocol v2 of train_logged.py (imported, not copied): class-stratified CRC32 draw
        seeded by --draw_seed, inner split seeded by (draw_seed, fold). One run per (fold, draw):
        the linear models are deterministic, so there is no init seed. Pairs with the
        results/dyn_v2 EEGNet runs (MDD, Cavanagh). -> results/linear_v2/<tag>_d<draw>
    r2  Paper 1 round 2: class-stratified CRC32 draw and inner split, both seeded by the run
        seed (--seeds). Pairs with Paper 1's published EEGNet runs (SEED-IV, TUAB), whose draws
        were reconstructed exactly from their logged [gate] lines. -> results/linear_r2/<tag>

Both record n_train_windows / n_train_subjects per run, and v2 also the subject IDs, so the
pairing can be audited. Run with $P3_PY: the inner split is sklearn's GroupShuffleSplit, and the
pairing holds only with the sklearn the deep runs used. The September runs in results/linear
used the Paper 1 sampler of that time (Python hash() of subject names, salted per process) and
cannot be reproduced by this script (FINDINGS §4).

    source env.sh
    $P3_PY scripts/linear_ceiling.py --split v2 --draw_seed 1 --cache_dir $P3_DATA/mumtaz \\
        --model lda --train_frac 0.25 --class_weight
    $P3_PY scripts/linear_ceiling.py --split r2 --seeds 42 123 456 --cache_dir $P3_DATA/tuab \\
        --model svm --train_frac 0.1 --class_weight

CPU only; submit through gq with --cpu-only (scripts/run_linear_ceiling.sh).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

P1 = os.environ.get("ACTSNET_P1", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P1)
from run_loso import inner_split, load_cache, subsample_train_subjects  # noqa: E402
from actsnet.train import safe_auc  # noqa: E402

CS = {"C": None, "S": None}          # filled from meta.json


# ── features ────────────────────────────────────────────────────────────────────
# Both feature families are computed per window and do not depend on the split, so they are
# computed once per corpus and cached next to the results. Only the tangent-space reference
# point is fold-dependent, and that is fitted separately below. This is what makes TUAB
# (14965 windows) affordable on CPU.
_CACHE = {}


def _windowwise(X, kind, chunk=512):
    key = (id(X), kind)
    if key in _CACHE:
        return _CACHE[key]
    path = _CACHE.get("path")
    if path is not None:
        f = Path(path) / f"feat_{kind}.npy"
        if f.exists():
            _CACHE[key] = np.load(f)
            print(f"[feat] loaded {kind} from {f}", flush=True)
            return _CACHE[key]
    t = time.time()
    if kind == "logvar":
        out = np.empty((X.shape[0], X.shape[1]), dtype=np.float64)
        for a in range(0, X.shape[0], chunk):
            blk = np.asarray(X[a:a + chunk], dtype=np.float64)          # (b, C*S, T)
            out[a:a + chunk] = np.log(blk.var(axis=2) + 1e-12)
    else:                                                               # per-window covariance
        C, S = CS["C"], CS["S"]
        out = np.empty((X.shape[0], C, C), dtype=np.float64)
        for a in range(0, X.shape[0], min(chunk, 256)):
            blk = np.asarray(X[a:a + min(chunk, 256)], dtype=np.float64)
            b = blk.reshape(blk.shape[0], C, S, blk.shape[2]).sum(axis=2)   # (b, C, T)
            b = b - b.mean(axis=2, keepdims=True)
            cov = np.einsum("nct,ndt->ncd", b, b) / (b.shape[2] - 1)
            cov += np.eye(C) * 1e-6 * np.trace(cov, axis1=1, axis2=2)[:, None, None] / C
            out[a:a + min(chunk, 256)] = cov
    print(f"[feat] {kind} for {X.shape[0]} windows in {time.time() - t:.0f}s", flush=True)
    if path is not None:
        np.save(Path(path) / f"feat_{kind}.npy", out)
    _CACHE[key] = out
    return out


def feat_logvar(X, idx):
    """log variance per (channel, sub-band) row -> (n, C*S)."""
    return _windowwise(X, "logvar")[idx]


def _covs(X, idx):
    """Broadband covariance per window -> (n, C, C). Sub-bands are summed back first, so
    this is the covariance of the same broadband signal a classical pipeline would use."""
    return _windowwise(X, "cov")[idx]


def feat_cov(X, fit_idx, apply_idx):
    """Tangent-space features; the reference mean comes from `fit_idx` only."""
    from pyriemann.tangentspace import TangentSpace
    ts = TangentSpace(metric="riemann")
    ts.fit(_covs(X, fit_idx))
    return ts.transform(_covs(X, apply_idx))


# ── models ──────────────────────────────────────────────────────────────────────
def build_models(n_classes, class_weight):
    cw = "balanced" if class_weight else None
    grid = {
        "lda": [("lda", lambda: make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")))],
        "logreg": [(f"logreg_C{c:g}", (lambda c=c: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, max_iter=2000, class_weight=cw))))
            for c in (0.01, 0.1, 1.0, 10.0)],
        "svm": [(f"svm_C{c:g}", (lambda c=c: make_pipeline(
            StandardScaler(),
            LinearSVC(C=c, max_iter=5000, dual="auto", class_weight=cw, random_state=0))))
            for c in (0.001, 0.01, 0.1, 1.0)],
    }
    return grid


def scores(clf, F):
    """Probabilities where available, decision values otherwise (AUC only needs ranks)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(F)
    d = clf.decision_function(F)
    if d.ndim == 1:
        d = np.c_[-d, d]
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def metrics(y_true, y_pred, prob):
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": safe_auc(y_true, prob),
    }


# ── one fold ────────────────────────────────────────────────────────────────────
def split(tr, y, groups, args, seed, fold):
    """(inner_train, inner_val) under the requested protocol; see the module docstring."""
    if args.split == "v2":
        from train_logged import split_fold          # the deep runs' own definition
        return split_fold(tr, y, groups, args.train_frac, args.draw_seed, fold,
                          args.inner_val_frac)
    if args.train_frac < 1.0:                        # r2: Paper 1 round 2
        tr = subsample_train_subjects(tr, groups, args.train_frac, seed, y)
    return inner_split(tr, y, groups, args.inner_val_frac, seed)


def run_fold(X, y, groups, tr, te, args, seed, fold):
    inner_tr, inner_val = split(tr, y, groups, args, seed, fold)
    n_sub = len(set(groups[inner_tr].tolist()))
    print(f"[gate] seed={seed} inner_train={len(inner_tr)} windows / {n_sub} subjects",
          flush=True)
    audit = {"n_train_windows": int(len(inner_tr)), "n_train_subjects": n_sub}
    if args.split == "v2":
        audit.update({"train_subjects": sorted({str(u) for u in groups[inner_tr].tolist()}),
                      "val_subjects": sorted({str(u) for u in groups[inner_val].tolist()})})

    if args.features == "logvar":
        F_tr, F_val, F_te = (feat_logvar(X, i) for i in (inner_tr, inner_val, te))
    else:
        F_tr = feat_cov(X, inner_tr, inner_tr)
        F_val, F_te = (feat_cov(X, inner_tr, i) for i in (inner_val, te))

    y_tr, y_val, y_te = y[inner_tr], y[inner_val], y[te]
    # a degenerate draw (one class in the training subjects) cannot fit any classifier
    if len(np.unique(y_tr)) < 2:
        print("  [skip] inner-training split has a single class", flush=True)
        n_cls = len(np.unique(y))
        const = np.full(len(y_te), int(y_tr[0]))
        prob = np.full((len(y_te), n_cls), 1.0 / n_cls)
        m = metrics(y_te, const, prob)
        m.update({"inner_val_balacc": 0.5, "selected": "degenerate_single_class", **audit})
        return m

    best_name, best_val, best_clf = None, -1.0, None
    for name, factory in build_models(len(np.unique(y)), args.class_weight)[args.model]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = factory().fit(F_tr, y_tr)
            v = balanced_accuracy_score(y_val, clf.predict(F_val))
        if v > best_val:
            best_name, best_val, best_clf = name, v, clf

    m = metrics(y_te, best_clf.predict(F_te), scores(best_clf, F_te))
    m.update({"inner_val_balacc": float(best_val), "selected": best_name, **audit})
    return m


def main():
    ap = argparse.ArgumentParser(description="Linear ceiling under the Paper 1 protocol")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--model", default="lda", choices=["lda", "logreg", "svm"])
    ap.add_argument("--features", default="logvar", choices=["logvar", "cov"])
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--split", required=True, choices=["v2", "r2"],
                    help="which deep runs the linear runs are paired with (module docstring)")
    ap.add_argument("--draw_seed", type=int, default=None, help="--split v2 only")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                    help="--split r2 only: Paper 1's run seeds")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--inner_val_frac", type=float, default=0.2)
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--loso_max", type=int, default=20)
    ap.add_argument("--n_folds", type=int, default=10)
    ap.add_argument("--max_folds", type=int, default=None)
    args = ap.parse_args()
    if (args.split == "v2") != (args.draw_seed is not None):
        sys.exit("--draw_seed is required with --split v2 and meaningless with --split r2")

    X, y, groups = load_cache(args.cache_dir)
    # window-level features are shared by every fraction and model of this corpus
    fdir = Path(os.environ.get("P3_RESULTS", "results")) / "featcache" / \
        os.path.basename(os.path.normpath(args.cache_dir))
    fdir.mkdir(parents=True, exist_ok=True)
    _CACHE["path"] = str(fdir)
    meta_p = os.path.join(args.cache_dir, "meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        CS["C"], CS["S"] = meta["C"], meta["S"]
    elif args.features == "cov":
        sys.exit("meta.json needed for --features cov (C and S)")

    n_subjects = int(len(np.unique(groups)))
    ds = os.path.basename(os.path.normpath(args.cache_dir))
    frac_tag = f"f{int(round(args.train_frac * 100)):03d}"
    tag = f"{ds}_{args.model}_{args.features}_{frac_tag}"
    if args.split == "v2":
        tag += f"_d{args.draw_seed}"
    out_dir = Path(args.output_dir or os.path.join(
        os.environ.get("P3_RESULTS", "results"), f"linear_{args.split}", tag))
    out_dir.mkdir(parents=True, exist_ok=True)

    if n_subjects <= args.loso_max:
        splitter, proto = LeaveOneGroupOut(), f"LOSO ({n_subjects} folds)"
    else:
        splitter, proto = GroupKFold(n_splits=args.n_folds), f"GroupKFold({args.n_folds})"
    folds = list(splitter.split(X, y, groups))
    if args.max_folds is not None:
        folds = folds[:args.max_folds]

    seeds = [None] if args.split == "v2" else args.seeds   # v2: deterministic, one run per fold
    print(f"[{tag}] X={X.shape} subjects={n_subjects} | {proto} | split={args.split} "
          f"| seeds={seeds} | draw seed={args.draw_seed}")
    per_fold, t0 = [], time.time()
    for seed in seeds:
        for fi, (tr, te) in enumerate(folds):
            m = run_fold(X, y, groups, tr, te, args, seed, fi)
            m.update({"seed": seed, "draw_seed": args.draw_seed, "fold": fi,
                      "n_test": int(len(te))})
            per_fold.append(m)
            print(f"  seed {seed} fold {fi:2d} | BalAcc {m['balanced_accuracy']:.4f} "
                  f"AUC {m['auc']:.4f} ({m['selected']}, innerVal {m['inner_val_balacc']:.3f})",
                  flush=True)

    def agg(k):
        v = np.array([r[k] for r in per_fold], dtype=np.float64)
        return float(v.mean()), float(v.std())

    summary = {
        "dataset": ds, "model": args.model, "features": args.features,
        "protocol": proto, "n_subjects": n_subjects, "x_shape": list(X.shape),
        "split": args.split, "draw_seed": args.draw_seed,
        "seeds": seeds, "train_frac": args.train_frac,
        "class_weight": args.class_weight,
        "balanced_accuracy": agg("balanced_accuracy"), "auc": agg("auc"),
        "cohen_kappa": agg("cohen_kappa"), "weighted_f1": agg("weighted_f1"),
        "runtime_s": time.time() - t0,
    }
    json.dump(per_fold, open(out_dir / "per_fold.json", "w"), indent=2)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
    mu, sd = summary["balanced_accuracy"]
    print(f"[{tag}] BalAcc {mu:.4f} +/- {sd:.4f} | {summary['runtime_s']:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
