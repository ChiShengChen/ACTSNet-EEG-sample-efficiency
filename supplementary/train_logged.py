"""Experiments B and C (PLAN.md): training runs that log their dynamics and separate the
two randomness sources Paper 1 confounded.

Why this exists as a new script rather than a patch to the Paper 1 drivers: those files
produced the results in the submitted manuscript and in the public repository, so they stay
byte-identical. Everything that defines the protocol -- cache loading, fold construction,
inner-validation split, subject subsampling, trainability gate, metrics -- is imported from
them, so a run here is the same experiment plus logging.

Two additions:

  --draw_seed   Paper 1 seeded the training-subject draw, the inner-validation split and the
                model initialisation with the same number, so "SD across seeds" mixed "which
                subjects" with "which initialisation". Here everything that decides WHICH
                SUBJECTS a run sees -- the draw and the inner-validation split -- is a function
                of (--draw_seed, fold) only, and --seeds controls initialisation and shuffling
                only. The three inits of a (fold, draw) cell therefore train and select on the
                same subjects, and so does every model: runs are paired across models. That
                lets the variance be decomposed into fold, draw and init (H1).
  --log_history per-epoch train loss, running train accuracy (train mode, over the epoch's
                batches), inner-validation balanced accuracy, gradient norm and the running best
                epoch, written per (fold, seed) -- the raw material for H5.

Split protocol v2 (2026-11-28, FINDINGS §4-§5). The first batch (results/dyn, jobs 1055/1056) used
v1: the inner split was seeded by the init seed, so the "init" spread also swapped about a third
of the training subjects, and the Sept-2026 Paper 1 sampler hashed subject names with Python's
per-process-salted hash(), so its draws can be neither recovered nor paired. v2 uses the current
Paper 1 sampler (CRC32 of the fold's subject list, class-stratified: `y` is passed) seeded by
--draw_seed, and seeds `inner_split` from (draw_seed, fold). The inner split itself is still
Paper 1's GroupShuffleSplit(test_size=0.2): at MDD 10 % that leaves one inner-validation subject,
kept deliberately so the protocol matches Paper 1. Each run records its training and
inner-validation subject IDs so the pairing can be audited (strip them before releasing TUAB
results, which are under a data-use agreement). v2 runs go to results/dyn_v2.

Checkpoint rule (2026-11-28, FINDINGS §6). The checkpoint is the epoch with the best
inner-validation balanced accuracy (strict improvement), as in Paper 1, but only epochs after
--warmup_epochs (default 10) are eligible. With a single single-class inner-validation subject
(MDD 10 %) an untrained model that predicts that class everywhere scores 1.0 at epoch 1 and can
never be displaced; in the v1 runs that froze 16/90 MDD 10 % runs at an untrained checkpoint
(test BACC 0.49). Replaying the v1 histories, a 10-epoch warm-up leaves no run selected while
its running train accuracy is below 0.75 (5 epochs still left 4); training accuracy reaches
0.75 by epoch 2-6 (median) in every cell. Warm-up epochs are trained and logged as usual.

Checkpoints (--save_ckpt) are what the feature-anatomy scripts read later (H3, H4).

    source env.sh
    python scripts/train_logged.py --cache_dir $P3_DATA/mumtaz --model eegnet \\
        --train_frac 0.25 --draw_seed 1 --seeds 42 123 456 --log_history --save_ckpt best

Every GPU run goes through gq (see scripts/run_variance.sh).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

P1 = os.environ.get("ACTSNET_P1", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P1)
sys.path.insert(0, os.path.join(P1, "pipeline"))
sys.path.insert(0, os.environ.get("ACTSNET_V1", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ACTSNetv1")))

from run_loso import (  # noqa: E402
    load_cache, make_loader, inner_split, class_weight_from, subsample_train_subjects,
    trainability_gate,
)
from run_loso_baseline import eval_clf  # noqa: E402
from actsnet.train import set_seed  # noqa: E402
from baselines import BASELINES  # noqa: E402


CHECKPOINT_RULE = "best inner-val balanced accuracy, strict improvement, epochs > warmup_epochs"
SPLIT_PROTOCOL = ("v2: class-stratified CRC32 subject draw seeded by draw_seed; inner "
                  "GroupShuffleSplit seeded by (draw_seed, fold); init seed = init + shuffle only")


def inner_seed(draw_seed, fold):
    """Seed of the inner-validation split: a function of (draw, fold), never of the init seed.

    SeedSequence is process-independent (unlike hash() of strings) and gives unrelated streams
    for neighbouring (draw, fold) pairs, so the held-out positions do not repeat across folds.
    """
    return int(np.random.SeedSequence([draw_seed, fold]).generate_state(1)[0])


def split_fold(tr, y, groups, frac, draw_seed, fold, inner_val_frac):
    """Which subjects a run trains and selects on. Depends on (draw_seed, fold) only."""
    if frac < 1.0:
        tr = subsample_train_subjects(tr, groups, frac, draw_seed, y)
    return inner_split(tr, y, groups, inner_val_frac, inner_seed(draw_seed, fold))


def train_fold(X, y, groups, tr, te, n_classes, args, device, seed, fold):
    inner_tr, inner_val = split_fold(tr, y, groups, args.train_frac, args.draw_seed, fold,
                                     args.inner_val_frac)
    trainability_gate(inner_tr, groups, args.batch_size, seed,
                      f"{args.model}_f{args.train_frac}_d{args.draw_seed}")

    set_seed(seed)                                   # initialisation + shuffling only
    model = BASELINES[args.model](
        n_chans=X.shape[1], n_classes=n_classes, n_times=X.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    cw = class_weight_from(y[inner_tr], n_classes, device) if args.class_weight else None

    tr_loader = make_loader(X, y, inner_tr, args.batch_size, True, drop_last=True)
    val_loader = make_loader(X, y, inner_val, args.batch_size, False)
    te_loader = make_loader(X, y, te, args.batch_size, False)

    history, best, best_state, best_epoch = [], -1.0, None, -1
    for ep in range(1, args.epochs + 1):
        model.train()
        losses, gnorms, n_seen, n_correct = [], [], 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=cw)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            gnorms.append(float(gn))
            n_correct += int((logits.argmax(1) == yb).sum())
            n_seen += len(yb)
        vm = eval_clf(model, val_loader, device)
        if ep > args.warmup_epochs and vm["balanced_accuracy"] > best:
            best, best_epoch = vm["balanced_accuracy"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if args.log_history:
            history.append({
                "epoch": ep,
                "train_loss": float(np.mean(losses)) if losses else None,
                "train_acc": n_correct / n_seen if n_seen else None,
                "val_balacc": vm["balanced_accuracy"],
                "grad_norm": float(np.mean(gnorms)) if gnorms else None,
                "best_epoch_so_far": best_epoch,
            })

    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    tm = eval_clf(model, te_loader, device)
    tm.update({"inner_val_balacc": best, "best_epoch": best_epoch,
               "n_train_windows": int(len(inner_tr)),
               "n_train_subjects": int(len(set(groups[inner_tr].tolist()))),
               "train_subjects": sorted({str(u) for u in groups[inner_tr].tolist()}),
               "val_subjects": sorted({str(u) for u in groups[inner_val].tolist()})})
    return tm, history, best_state, last_state


def main():
    ap = argparse.ArgumentParser(description="Logged training runs for the variance and "
                                             "dynamics experiments")
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--model", required=True, choices=list(BASELINES))
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=10,
                    help="epochs trained but not eligible for checkpoint selection")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                    help="initialisation / shuffling seeds")
    ap.add_argument("--draw_seed", type=int, default=42,
                    help="seeds the training-subject draw and the inner-validation split, "
                         "independently of --seeds")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--inner_val_frac", type=float, default=0.2)
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--loso_max", type=int, default=20)
    ap.add_argument("--n_folds", type=int, default=10)
    ap.add_argument("--max_folds", type=int, default=None)
    ap.add_argument("--log_history", action="store_true")
    ap.add_argument("--save_ckpt", default="none", choices=["none", "best", "best,last"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        # FINDINGS §3: a silent CPU fallback cost a smoke test 11x its runtime. Ask for
        # --device cpu explicitly if that is what you want.
        sys.exit(f"--device cuda requested but {sys.executable} has torch "
                 f"{torch.__version__} without CUDA; use $P3_PY (env.sh) or --device cpu")
    if not 0 <= args.warmup_epochs < args.epochs:
        sys.exit(f"--warmup_epochs {args.warmup_epochs} leaves no epoch to select from "
                 f"(--epochs {args.epochs})")
    device = torch.device(args.device)
    X, y, groups = load_cache(args.cache_dir)
    n_classes = int(len(np.unique(y)))
    n_subjects = int(len(np.unique(groups)))
    ds = os.path.basename(os.path.normpath(args.cache_dir))
    frac_tag = f"f{int(round(args.train_frac * 100)):03d}"
    tag = f"{ds}_{args.model}_{frac_tag}_d{args.draw_seed}"
    out_dir = Path(args.output_dir or os.path.join(
        os.environ.get("P3_RESULTS", "results"), "dyn_v2", tag))
    (out_dir / "history").mkdir(parents=True, exist_ok=True)
    if args.save_ckpt != "none":
        (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    if n_subjects <= args.loso_max:
        splitter, proto = LeaveOneGroupOut(), f"LOSO ({n_subjects} folds)"
    else:
        splitter, proto = GroupKFold(n_splits=args.n_folds), f"GroupKFold({args.n_folds})"
    folds = list(splitter.split(X, y, groups))
    if args.max_folds is not None:
        folds = folds[:args.max_folds]

    print(f"[{tag}] X={X.shape} classes={n_classes} subjects={n_subjects} | {proto} "
          f"| device={device} | init seeds={args.seeds} | draw seed={args.draw_seed}",
          flush=True)

    per_fold, t0 = [], time.time()
    for seed in args.seeds:
        for fi, (tr, te) in enumerate(folds):
            tm, hist, best_state, last_state = train_fold(
                X, y, groups, tr, te, n_classes, args, device, seed, fi)
            tm.update({"seed": seed, "draw_seed": args.draw_seed, "fold": fi,
                       "n_test": int(len(te))})
            per_fold.append(tm)
            if args.log_history:
                json.dump(hist, open(out_dir / "history" / f"f{fi}_s{seed}.json", "w"))
            if args.save_ckpt != "none" and best_state is not None:
                torch.save(best_state, out_dir / "ckpt" / f"best_f{fi}_s{seed}.pt")
                if args.save_ckpt == "best,last":
                    torch.save(last_state, out_dir / "ckpt" / f"last_f{fi}_s{seed}.pt")
            print(f"  seed {seed} fold {fi:2d} | BalAcc {tm['balanced_accuracy']:.4f} "
                  f"AUC {tm['auc']:.4f} (innerVal {tm['inner_val_balacc']:.3f} "
                  f"@epoch {tm['best_epoch']})", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def agg(k):
        v = np.array([r[k] for r in per_fold], dtype=np.float64)
        return float(v.mean()), float(v.std())

    summary = {
        "dataset": ds, "model": args.model, "protocol": proto, "n_classes": n_classes,
        "n_subjects": n_subjects, "x_shape": list(X.shape), "seeds": args.seeds,
        "draw_seed": args.draw_seed, "train_frac": args.train_frac, "epochs": args.epochs,
        "batch_size": args.batch_size, "class_weight": args.class_weight,
        "split_protocol": SPLIT_PROTOCOL,
        "checkpoint_rule": CHECKPOINT_RULE, "warmup_epochs": args.warmup_epochs,
        "balanced_accuracy": agg("balanced_accuracy"), "auc": agg("auc"),
        "best_epoch": agg("best_epoch"), "runtime_s": time.time() - t0,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                         if torch.cuda.is_available() else None),
    }
    json.dump(per_fold, open(out_dir / "per_fold.json", "w"), indent=2)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
    mu, sd = summary["balanced_accuracy"]
    print(f"[{tag}] BalAcc {mu:.4f} +/- {sd:.4f} | {summary['runtime_s']:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
