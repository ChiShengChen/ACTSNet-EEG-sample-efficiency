"""Diagnose the inverted test predictions of ACTSNet-c on TUAB (round 2).

In results/r2/tuab_acfix_f025 and _f050, 5 of 60 runs have a test AUROC far below 0.5
(0.18-0.29) although their inner-validation balanced accuracy is 0.72-0.78. This script
re-runs one of them through the unmodified run_loso.run_fold (same seed, same preceding
folds, so the random state is the same) and then asks, on the selected checkpoint:

  A  test, support = class-balanced sample of all training subjects   (what was reported)
  B  test, support = the inner-training support used for checkpoint selection
  C  inner validation, support as in A
  D  test, support as in A but redrawn with other support seeds
  E  test, support as in A, prototypes = plain class means (no attention weights)
  F  how concentrated the prototype attention is (largest weight, effective sample size)

    python diag_acfix_tuab.py --frac 0.25 --seed 456 --fold 6
"""
import argparse
import json
import os
import types

import numpy as np
import torch
import torch.nn.functional as F

import crossover
import run_loso as R

ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=456)
ap.add_argument("--fold", type=int, default=6)
ap.add_argument("--out", default=None)
a = ap.parse_args()

args = types.SimpleNamespace(
    epochs=100, batch_size=64, lr=1e-3, inner_val_frac=0.2, eval_every=5, class_weight=True,
    train_frac=a.frac, branch="ac", head="proto", encoder="actsnet", multiscale="on",
    ac_fix="pool_norm", episodic=False, dump_preds=False, n_groups=3, prototype_dim=128,
    latent_dim_u=64, dropout=0.1)
device = torch.device("cuda")
X, y, groups = R.load_cache("prep_cache/tuab")
folds = list(R.GroupKFold(n_splits=10).split(X, y, groups))

cap = {}
_build, _sub, _inner = crossover.build_model, R.subsample_train_subjects, R.inner_split


def build(*k, **kw):
    cap["model"] = _build(*k, **kw)
    return cap["model"]


def sub(*k, **kw):
    cap["train_idx"] = _sub(*k, **kw)
    return cap["train_idx"]


def inner(*k, **kw):
    cap["inner_tr"], cap["inner_val"] = _inner(*k, **kw)
    return cap["inner_tr"], cap["inner_val"]


crossover.build_model, R.subsample_train_subjects, R.inner_split = build, sub, inner

R.set_seed(a.seed)
for fi in range(a.fold + 1):                       # preceding folds advance the random state
    tr, te = folds[fi]
    tm = R.run_fold(X, y, groups, tr, te, 2, args, device, a.seed)
    print(f"[{fi + 1}/{a.fold + 1}] fold {fi} BACC {tm['balanced_accuracy']:.4f} "
          f"AUC {tm['auc']:.4f} innerVal {tm['inner_val_balacc']:.3f}", flush=True)

model, train_idx = cap["model"], cap["train_idx"]
inner_tr, inner_val = cap["inner_tr"], cap["inner_val"]
model.eval()
L = lambda idx: R.make_loader(X, y, idx, 64, False)          # noqa: E731
keep = lambda m: {k: round(float(m[k]), 4) for k in ("balanced_accuracy", "auc")}   # noqa: E731
out = {"frac": a.frac, "seed": a.seed, "fold": a.fold, "reported": keep(tm),
       "inner_val_at_selection": round(float(tm["inner_val_balacc"]), 4)}

supA = R.balanced_support_idx(train_idx, y, 5000, a.seed)
supB = R.balanced_support_idx(inner_tr, y, 5000, a.seed)
out["A_test_fullsupport"] = keep(R.eval_full(model, L(supA), L(te), device))
out["B_test_innertrain_support"] = keep(R.eval_full(model, L(supB), L(te), device))
out["C_innerval_fullsupport"] = keep(R.eval_full(model, L(supA), L(inner_val), device))
out["D_test_other_support_seeds"] = [
    keep(R.eval_full(model, L(R.balanced_support_idx(train_idx, y, 5000, s)), L(te), device))
    for s in range(5)]


@torch.no_grad()
def embed(idx):
    e = [model.encode(xb.to(device)) for xb, _ in L(idx)]
    return torch.cat(e, 0)


@torch.no_grad()
def attention(emb, lab):
    res = {}
    for k in range(2):
        M = emb[lab == k]
        w = F.softmax(torch.tanh(F.linear(M, model.proto.V[k])) @ model.proto.w[k], dim=0).squeeze(1)
        res[k] = dict(n=int(len(w)), max_weight=round(float(w.max()), 4),
                      effective_n=round(float(1.0 / (w ** 2).sum()), 1),
                      emb_norm_mean=round(float(M.norm(dim=1).mean()), 3),
                      emb_norm_max=round(float(M.norm(dim=1).max()), 3))
    return res


with torch.no_grad():
    eA, lA = embed(supA), torch.as_tensor(y[supA]).to(device)
    eB, lB = embed(supB), torch.as_tensor(y[supB]).to(device)
    pA, pB = model.proto.compute_prototypes(eA, lA), model.proto.compute_prototypes(eB, lB)
    mean_proto = torch.stack([eA[lA == k].mean(0) for k in range(2)])
    eq, lq = embed(te), y[te]
    out["F_attention_fullsupport"] = attention(eA, lA)
    out["F_attention_innertrain_support"] = attention(eB, lB)
    out["proto_shift_A_vs_B"] = [round(float((pA[k] - pB[k]).norm()), 3) for k in range(2)]
    out["proto_gap"] = {"A": round(float((pA[0] - pA[1]).norm()), 3),
                        "B": round(float((pB[0] - pB[1]).norm()), 3),
                        "class_means": round(float((mean_proto[0] - mean_proto[1]).norm()), 3)}
    lp = model.proto.classify(eq, mean_proto)
    out["E_test_mean_prototypes"] = keep(R._metrics(
        lq, lp.argmax(1).cpu().numpy(), torch.exp(lp).cpu().numpy()))

p = a.out or f"results/r2/diag_tuab_acfix_f{int(a.frac * 100):03d}_s{a.seed}_f{a.fold}.json"
json.dump(out, open(p, "w"), indent=1)
print(json.dumps(out, indent=1))
print("wrote", p)
