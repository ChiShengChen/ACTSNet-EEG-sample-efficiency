"""Every number in the round-2 manuscript and response letter, read from the result files.

The manuscript generator (make_revision_docx.py) and the letter builder (build_response.py)
contain no typed result: wherever a value appears, the source text holds an expression
between ⟦ and ⟧ that is evaluated here against results/**/per_fold.json through r2_stats.
A missing file raises, so neither document can be built with a stale or absent value.

Short corpus keys: seed, mdd, cav, tuab. Model keys: v1 (ACTSNet as released), acfix
(ACTSNet-c), eegnet, bigcnn, tapnet, transformer, shallowconv, bigcnnproto, ac_softmax,
no_multiscale, episodic.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import r2_stats as S                                             # noqa: E402

DS = dict(seed="seed_iv", mdd="mumtaz", cav="cavanagh", tuab="tuab")
BA, AU = "balanced_accuracy", "auc"
TAGS = ["f010", "f025", "f050", "f100"]
MINUS = "−"


def L(ds, model, tag="f100"):
    return S.loc(DS[ds], model, tag)


# ── single values ────────────────────────────────────────────────────────────
def v(ds, model, tag="f100", key=BA):
    return float(S.vec(L(ds, model, tag), key).mean())


def b(ds, model, tag="f100"):
    return S.m(L(ds, model, tag))


def bs(ds, model, tag="f100"):
    return S.msd(L(ds, model, tag))


def sd(ds, model, tag="f100"):
    """SD across folds, as printed in the tables."""
    return bs(ds, model, tag).split("(")[1].rstrip(")")


def a(ds, model, tag="f100"):
    return S.m(L(ds, model, tag), AU)


def as_(ds, model, tag="f100"):
    return S.msd(L(ds, model, tag), AU)


def bD(d, key=BA):
    return S.m(d, key)


def bsD(d, key=BA):
    return S.msd(d, key)


def aulc(ds, model):
    return S.f(S.aulc(DS[ds], model))


def f(x):
    return S.f(x)


def fd(x):
    return S.fd(x)


def span(vals, signed=False):
    """'lo–hi' of a list of numbers (or one value if they print alike)."""
    lo, hi = min(vals), max(vals)
    g = fd if signed else f
    return g(lo) if g(lo) == g(hi) else f"{g(lo)} to {g(hi)}" if signed else f"{g(lo)}–{g(hi)}"


# ── paired comparisons (exact Wilcoxon at the fold level) ────────────────────
_cache = {}


def cmpD(d1, d2, key=BA):
    k = (d1, d2, key)
    if k not in _cache:
        _cache[k] = S.pair(d1, d2, key)
    return _cache[k]


def cmp(ds, m1, m2, tag="f100", key=BA):
    return cmpD(L(ds, m1, tag), L(ds, m2, tag), key)


def _p(p, eq=True):
    s = S.fmt_p(p)
    if not eq:
        return s
    return "P" + s if s[0] in "<>" else "P=" + s


def dl(ds, m1, m2, tag="f100", key=BA):
    return fd(cmp(ds, m1, m2, tag, key)["delta"])


def pv(ds, m1, m2, tag="f100", key=BA):
    return _p(cmp(ds, m1, m2, tag, key)["p"])


def pr(ds, m1, m2, tag="f100", key=BA):
    return _p(cmp(ds, m1, m2, tag, key)["p"], eq=False)


def _ci(c):
    return f"95% CI {fd(c['ci'][0]).lstrip('+')} to {fd(c['ci'][1]).lstrip('+')}"


def ci(ds, m1, m2, tag="f100", key=BA):
    return _ci(cmp(ds, m1, m2, tag, key))


def dlD(d1, d2, key=BA):
    return fd(cmpD(d1, d2, key)["delta"])


def pvD(d1, d2, key=BA):
    return _p(cmpD(d1, d2, key)["p"])


def prD(d1, d2, key=BA):
    return _p(cmpD(d1, d2, key)["p"], eq=False)


def ciD(d1, d2, key=BA):
    return _ci(cmpD(d1, d2, key))


def deltas(ds, m1, m2, tags=TAGS, key=BA):
    return [cmp(ds, m1, m2, t, key)["delta"] for t in tags]


def gain(ds, model):
    """Balanced accuracy at 100% minus at 10% of the training subjects."""
    return v(ds, model, "f100") - v(ds, model, "f010")


# ── the pre-specified family ─────────────────────────────────────────────────
FAM, NFAM = S.family()
assert not any(c.get("missing") for c in FAM), "family incomplete"
_FAMIDX = {(c["a_dir"], c["b_dir"]): c for c in FAM}


def fam(ds, m1, m2, tag="f100"):
    return _FAMIDX[(L(ds, m1, tag), L(ds, m2, tag))]


def holm(ds, m1, m2, tag="f100"):
    return "adjusted " + _p(fam(ds, m1, m2, tag)["p_holm"])


def holmD(d1, d2):
    return "adjusted " + _p(_FAMIDX[(d1, d2)]["p_holm"])


def n_significant():
    return sum(1 for c in FAM if c["p_holm"] < 0.05)


def family_rows():
    rows = []
    for c in FAM:
        z = f" ({c['n_zero']} zero)" if c["n_zero"] else ""
        rows.append([c["label"], f"{c['n']}{z}", f(c["a"]), f(c["b"]),
                     f"{fd(c['delta'])} ({fd(c['ci'][0]).lstrip('+')} to {fd(c['ci'][1]).lstrip('+')})",
                     _p(c["p"], eq=False), _p(c["p_holm"], eq=False)])
    return rows


# ── run-level counts (collapsed or inverted runs) ────────────────────────────
def runs(d):
    return json.load(open(os.path.join(ROOT, "results", d, "per_fold.json")))


def n_runs(d):
    return len(runs(d))


def n_below(d, thr=0.5, key=BA):
    return sum(1 for x in runs(d) if x[key] < thr)


def min_run(d, key=BA):
    return f(min(x[key] for x in runs(d)))


def median_fold(d, key=BA):
    return f(float(np.median(S.vec(d, key))))


# ── subject-level operating characteristics (binary corpora, --dump_preds runs) ─
_subj = {}


def subject(d):
    """Window probabilities -> per-subject mean; AUROC with subject-bootstrap CI (2000)."""
    if d in _subj:
        return _subj[d]
    from sklearn.metrics import roc_auc_score, roc_curve
    sp, sy = {}, {}
    for r in runs(d):
        for s, p, y in zip(r["subjects"], r["prob1"], r["labels"]):
            sp.setdefault(s, []).append(p)
            sy[s] = y
    subs = sorted(sp)
    p = np.array([np.mean(sp[s]) for s in subs])
    y = np.array([sy[s] for s in subs])
    rng = np.random.RandomState(0)
    idx = np.arange(len(y))
    boot = []
    for _ in range(2000):
        bi = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[bi])) == 2:
            boot.append(roc_auc_score(y[bi], p[bi]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    fpr, tpr, thr = roc_curve(y, p)
    ty = float(thr[np.argmax(tpr - fpr)])

    def at(t):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        npos, nneg = int(y.sum()), int((1 - y).sum())
        return dict(sens=f"{f(tp / npos)} ({tp}/{npos})", spec=f"{f(tn / nneg)} ({tn}/{nneg})",
                    acc=f"{f((tp + tn) / len(y))} ({tp + tn}/{len(y)})")
    _subj[d] = dict(n=len(y), npos=int(y.sum()), auroc=f(roc_auc_score(y, p)),
                    ci=f"{f(lo)}–{f(hi)}", hi=f(hi), half=at(0.5), youden=at(ty), thr=f(ty))
    return _subj[d]


# ── auxiliary result files ───────────────────────────────────────────────────
def h5(ds, model, cond):
    return S.m(f"r2/h5_{DS[ds]}_{model}", cond)


COND = ["clean", "noise0.25", "noise0.50", "noise1.00", "chdrop0.2", "chdrop0.4"]


def h5_row(ds, model):
    return [h5(ds, model, c) for c in COND]


def h5_delta(ds, cond):
    return fd(cmpD(f"r2/h5_{DS[ds]}_v1", f"r2/h5_{DS[ds]}_eegnet", cond)["delta"])


def h5_deltas(ds, conds):
    return [cmpD(f"r2/h5_{DS[ds]}_v1", f"r2/h5_{DS[ds]}_eegnet", c)["delta"] for c in conds]


_OC = json.load(open(os.path.join(ROOT, "results", "ocular_control.json")))["features"]


def oc(feat, what="auroc"):
    x = _OC[feat]
    if what == "auroc":
        return f"{x['auroc_direction_free']:.2f}"
    if what == "p":
        return _p(x["mannwhitney_p"])
    return f"{x[what]:.1f}"


def cost(ds, model, field, nd=2):
    rows = json.load(open(os.path.join(ROOT, "results", "planC", f"compute_cost_{DS[ds]}.json")))["rows"]
    x = [r for r in rows if r["model"] == model][0][field]
    if field == "params":
        return f"{x:,}"
    if field.endswith("mem_mb"):
        return f"{x / 1024:.1f}"
    return f"{x:.{nd}f}"


def cost_ratio(ds, m1, m2, field):
    rows = {r["model"]: r for r in json.load(open(os.path.join(
        ROOT, "results", "planC", f"compute_cost_{DS[ds]}.json")))["rows"]}
    return rows[m1][field] / rows[m2][field]


def ica_counts():
    """(recordings, recordings with >=1 component removed, mean removed per recording)."""
    n = [int(m.group(1)) for m in re.finditer(
        r"removed (\d+) of", open(os.path.join(ROOT, "results", "r2", "build_mumtaz_ica.log")).read())]
    return len(n), sum(1 for k in n if k > 0), f"{np.mean(n):.1f}"


def retained(part, full):
    """Reduced-montage accuracy as a percentage of the full-montage accuracy."""
    return f"{100 * S.vec(part).mean() / S.vec(full).mean():.1f}%"


DG = "diag_tuab_acfix_f025_s456_f6.json"     # one inverted ACTSNet-c run on TUAB, re-run


def diag(name):
    return json.load(open(os.path.join(ROOT, "results", "r2", name)))


# ── summaries over several models or points ──────────────────────────────────
REF = ["v1", "eegnet", "bigcnn", "tapnet"]                 # the four models of Figure 3
ALL = ["v1", "acfix", "eegnet", "bigcnn", "tapnet", "transformer"]


def spread(ds, models=REF, tag="f100"):
    x = [v(ds, m, tag) for m in models]
    return max(x) - min(x)


def prel(p, rel):
    """'P≥.16' / 'P≤.02'; a bound that prints as '<.001' or '>.99' keeps its own sign."""
    s = S.fmt_p(p)
    return "P" + s if s[0] in "<>" else f"P{rel}{s}"


def pmin(ds, m1, others, tags=TAGS):
    """'P≥x': x = smallest raw P among the comparisons of m1 with each of `others` at `tags`."""
    return prel(min(cmp(ds, m1, o, t)["p"] for o in others for t in tags), "≥")


def pmax(ds, m1, others, tags=TAGS):
    """'P≤x': x = largest raw P among those comparisons."""
    return prel(max(cmp(ds, m1, o, t)["p"] for o in others for t in tags), "≤")


def pmaxall(m1, m2, tag="f100"):
    """'P≤x' over the four corpora."""
    return prel(max(cmp(d, m1, m2, tag)["p"] for d in DS), "≤")


SWEEP = ["default", "grp2", "grp5", "lr2e3", "lr5e4", "pdim256", "pdim64"]


def points(m1, m2, skip=()):
    """Deltas m1 - m2 at all 16 corpus x fraction points, except those in `skip`."""
    return [cmp(ds, m1, m2, t)["delta"] for ds in DS for t in TAGS if (ds, t) not in skip]


def n_pos(x):
    return sum(1 for d in x if d > 0)


def n_neg(x):
    return sum(1 for d in x if d < 0)


def maxabs(x):
    return f(max(abs(d) for d in x))


def collapsed(d_default, d_other, thr=0.5):
    """Folds in which a run of `d_default` fell below `thr`, and their fold means in both."""
    bad = sorted({x["fold"] for x in runs(d_default) if x[BA] < thr})
    a_, b_ = S.load(d_default), S.load(d_other)
    return dict(n=len(bad), default=span([a_[k] for k in bad]), other=span([b_[k] for k in bad]))


def recalls(d, seed=42):
    """Per-class recall pooled over the folds of one seed (a --dump_preds run)."""
    y = np.concatenate([x["labels"] for x in runs(d) if x["seed"] == seed])
    p = np.concatenate([x["preds"] for x in runs(d) if x["seed"] == seed])
    return [float((p[y == k] == k).mean()) for k in sorted(set(y.tolist()))]


def ratio(ds, m1, m2, field):
    return f"{cost_ratio(ds, m1, m2, field):.1f}"


def sig_list():
    """The comparisons that remain significant after Holm correction, as one sentence part."""
    return "; ".join(f"{c['label']} ({_p(c['p_holm'])})" for c in FAM if c["p_holm"] < 0.05)


# ── supplementary analyses under the modified protocol (EEGNet-anatomy project) ──
# Read from that project's result files; path override: P3_RESULTS.
# Order: P3_RESULTS, the sibling project (the source), then the copy shipped in results/p3
# (written by revision/sync_p3.py; this is what the appendix and the public repository hold).
_P3SRC = os.path.join(os.path.dirname(ROOT), "EEGNet_anatomy", "results")
P3 = os.environ.get("P3_RESULTS", _P3SRC if os.path.isdir(_P3SRC) else os.path.join(ROOT, "results", "p3"))
P3DS = dict(mdd="MDD", cav="Cavanagh", seed="SEED-IV", tuab="TUAB")
P3PCT = [10, 25, 50, 100]
_p3 = {}


def _p3json(rel):
    if rel not in _p3:
        _p3[rel] = json.load(open(os.path.join(P3, rel)))
    return _p3[rel]


def p3_h2(ds, pct):
    """Pre-specified non-inferiority test, linear model vs EEGNet (a = linear, b = EEGNet)."""
    hit = [c for c in _p3json("stats_paper3.json")["families"]["H2 linear non-inferiority (primary)"]
           if c["label"].startswith(f"{P3DS[ds]} {pct}%:")]
    assert len(hit) == 1 and not hit[0]["missing"], (ds, pct)
    return hit[0]


def p3_h2_cells(sig=True):
    return [(d, q) for d in P3DS for q in P3PCT if (p3_h2(d, q)["p_holm"] < 0.05) == sig]


def p3_h2_row(ds):
    return [P3DS[ds]] + [f"{f(p3_h2(ds, q)['a'])} / {f(p3_h2(ds, q)['b'])}"
                         + ("*" if p3_h2(ds, q)["p_holm"] < 0.05 else "") for q in P3PCT]


def p3_runs(sub, ds, model, pct):
    draws = (0,) if pct == 100 else (1, 2, 3)
    out = []
    for d in draws:
        out += _p3json(os.path.join(sub, f"{DS[ds]}_{model}_f{pct:03d}_d{d}", "per_fold.json"))
    assert len(out) == 30 * len(draws), (sub, ds, model, pct, len(out))
    return out


def p3_v2(ds, model, pct, key=BA):
    """Mean over folds (runs averaged within fold) under the modified protocol."""
    r = p3_runs("dyn_v2", ds, model, pct)
    return float(np.mean([np.mean([x[key] for x in r if x["fold"] == k]) for k in sorted({x["fold"] for x in r})]))


def p3_shift(ds, model, pct):
    """Modified protocol minus the main analysis (unpaired; different subject draws)."""
    return p3_v2(ds, model, pct) - v(ds, model, f"f{pct:03d}")


def p3_shifts():
    return [p3_shift(d, m, q) for d in ("mdd", "cav") for m in ("eegnet", "bigcnn") for q in (10, 25, 50)]


def p3_v2_row(ds, model, name):
    return [P3DS[ds], name] + [f"{b(ds, model, f'f{q:03d}')} / {f(p3_v2(ds, model, q))}" for q in P3PCT]


def p3_lock(pct, ds="mdd", model="eegnet"):
    """Runs logged under the main checkpoint rule: checkpoint taken at epoch 1 or 2."""
    r = p3_runs("dyn", ds, model, pct)
    early = [x[BA] for x in r if x["best_epoch"] <= 2]
    rest = [x[BA] for x in r if x["best_epoch"] > 2]
    return dict(n=len(early), total=len(r), early=float(np.mean(early)) if early else None,
                rest=float(np.mean(rest)))


def p3_h6():
    return _p3json("stats_h6.json")


def p3_p(p):
    return _p(p)


# ── template filling ─────────────────────────────────────────────────────────
_SLOT = re.compile(r"⟦(.+?)⟧", re.S)
_NS = {k: val for k, val in globals().items() if not k.startswith("_")}


def fill(s):
    """Replace every ⟦expression⟧ in `s` by str(eval(expression))."""
    def sub(mo):
        try:
            return str(eval(mo.group(1), _NS))
        except Exception as e:                      # name the slot that failed
            raise RuntimeError(f"cannot fill ⟦{mo.group(1)}⟧: {e!r}") from e
    return _SLOT.sub(sub, s)
