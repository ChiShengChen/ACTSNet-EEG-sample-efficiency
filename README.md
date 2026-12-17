# ACTSNet — analysis code for the small-sample clinical/affective EEG study

This repository contains **the code that produced every number reported in the
manuscript**, together with the per-fold results those numbers were computed from.

> **Relationship to `ChiShengChen/ACTSNetv1`.** That repository holds the ACTSNet
> *architecture* and a legacy training/evaluation pair. It does **not** contain the
> preprocessing pipeline, the cross-validation protocol, the baselines, or any of the
> analyses reported in the manuscript — those live here. Two scripts in that repository
> must not be used to reproduce the paper; see [Deprecated code paths](#deprecated-code-paths).

---

## What is here

| Path | Role |
|---|---|
| `pipeline/` | Raw EDF/`.mat` → `(N, C, S, T)` cache. `eeg_prep.py` (core), `montages.py` (channel selection incl. the 7-channel frontal montage), `build_{tuab,seediv,mumtaz,cavanagh}.py` (per-corpus adapters) |
| `run_loso.py` | ACTSNet driver: subject-grouped CV, inner-validation model selection, train-as-support evaluation, ablation switches |
| `run_loso_baseline.py` | Same protocol, same folds, same seeds, for the softmax baselines |
| `baselines.py` | EEGNet, ShallowConvNet, BigCNN (capacity-matched control), EEGTransformer |
| `crossover.py` | Encoder × head factorial: BigCNN trunk + prototypical head, and the multi-scale-branch ablation |
| `r2_stats.py` | The statistics of the revised manuscript: exact paired Wilcoxon tests on fold-level values, Holm–Bonferroni over the comparison family (Table 12), bootstrap CIs |
| `revision/r2_numbers.py` | One function per reported value; the manuscript's text and tables are filled from it |
| `stats_paper1.py` | First-revision statistics (rank-biserial, 26-comparison family), kept for the record |
| `analyze_h1.py` | Learning curves and AULC |
| `revision_tables.py` | AUROC, robustness and diagnostic tables recomputed from stored per-fold results |
| `bench_compute.py` | Training time, single-window inference latency, memory; encoder cost separated from support-set overhead |
| `scripts/run_*.sh` | The exact commands used, one script per experiment family |
| `results/` | `per_fold.json` and `summary.json` for every run reported in the paper |

## Quick start

The analyses that only re-read the stored per-fold results need nothing but Python:

```bash
python r2_stats.py                   # Table 12: the 32-comparison family (exact Wilcoxon, Holm, bootstrap CIs)
python stats_paper1.py               # first revision: the 26-comparison family of that round
python stats_paper1.py --unit seedfold   # the originally submitted (inflated-n) analysis
python analyze_h1.py mumtaz          # learning curve + AULC, with the arithmetic shown
python revision_tables.py            # AUROC / robustness / diagnostic tables
```

Re-training needs the ACTSNet architecture and the preprocessed caches:

```bash
git clone https://github.com/ChiShengChen/ACTSNetv1   # next to this repository
export ACTSNET_V1=../ACTSNetv1                        # or wherever you put it

export SEEDIV_ROOT=/path/to/SEED_IV/eeg_raw_data      # corpus roots, per dataset
python pipeline/build_seediv.py                       # -> prep_cache/seed_iv/

PY=python bash scripts/run_h1_seediv.sh               # or call run_loso.py directly
```

Preprocessed caches are **not** redistributed: they are 32 GB, and TUAB/TUEV are covered
by a Temple University data use agreement. Rebuild them with `pipeline/build_*.py`; the
exact arguments used for the paper are in the `scripts/run_*.sh` files. Corpus roots and
the interpreter are read from the environment (`SEEDIV_ROOT`, `TUAB_ROOT`, `MUMTAZ_ROOT`,
`CAV_ROOT`, `ACTSNET_V1`, `PY`), so no local path is baked into the code.

## Which files produce which table

Table and figure numbers are those of the revised manuscript (third revision, December 2026;
release `jmir-r3`). Every value is computed from `results/**/per_fold.json`; the map from
(corpus, model, training fraction) to a directory is `r2_stats.loc`.

| Manuscript item | Result folders | Regenerate |
|---|---|---|
| Table 2, all training subjects | the folders in `r2_stats._FULL` (`results/seed_iv`, `results/tuab`, `results/cavanagh_v1`, `results/h1_recheck/mumtaz_*_f100`, `results/planB/*_f100`, `results/*_shallowconv`), `results/r2/*_acfix_f100` | `revision/r2_numbers.py`: `b`, `a`, `dl`, `pv` |
| Tables 3–6 and Figure 3, learning curves | `results/r2/<corpus>_<model>_f010\|f025\|f050`, and the full-data folders above | `FIGDIR=figures python plot_curves_matched.py`; `r2_numbers.aulc` |
| Table 7, encoder × head | `results/r2/*_bigcnnproto_f*`, `results/r2/mumtaz_ac_softmax_f*`, `results/planC/*_bigcnnproto_f100`, `results/planC/mumtaz_ac_softmax_f100`, `results/ablation/seed_iv_ac_softmax`, `results/r2/*_bigcnnproto_episodic` | `r2_numbers.cmp` |
| Table 8, component ablations | `results/planC/*_no_multiscale`, `results/planC/*_episodic`, `results/r2/*_acfix_f100`, `results/r2/*_acfix_nonorm_f100`, the TapNet and softmax-head folders above | `r2_numbers.cmp` |
| Subject-level MDD analysis | `results/r2/mumtaz_v1_preds_bs32` | `r2_numbers.subject` |
| Seven-channel frontal montage | `results/h4/`, `results/planB/*_frontal7_*` | `r2_numbers.retained` |
| Ocular features | `results/ocular_control.json` | `ocular_control.py` |
| Table 9, ICA sensitivity analysis | `results/r2/mumtaz_ica_*` | `r2_numbers.cmpD` |
| Table 10, test-time robustness | `results/r2/h5_*` | `r2_numbers.h5_row` |
| Hyperparameter sensitivity | `results/sweep/` | `r2_numbers.bD` |
| Table 11, computational cost | `results/planC/compute_cost_*.json` | `bench_compute.py` |
| Table 12, the comparison family | all of the above | `python r2_stats.py` (prints the 32 rows; writes `results/r2/family.json`) |
| Table 13, checkpoint rule | `results/p3/` | `r2_numbers.p3_v2_row`, `p3_lock` |
| Figure 1 | — | `python3 figures/src/make_arch.py` (needs `cairosvg`) |
| Figure 2 | `results/seed_iv_v1_preds` | `build_confmat.py` |

The first-revision tables can still be regenerated with `stats_paper1.py`, `analyze_h1.py`
and `revision_tables.py`; their numbering is that of the first revision.

## Protocol guarantees

These are the properties a reader should be able to check directly in the code:

- **No test-set model selection.** Checkpoints are selected on a group-disjoint inner
  validation split (`run_loso.py`, `best_balacc` updated only from `ival_loader`); the
  test fold is touched once, after selection, for the final evaluation.
- **No label leakage at evaluation.** Test-time prototypes are built from *training*
  embeddings only (`full_support` is drawn from `train_idx`), never from the query set.
- **Class-stratified support set.** `balanced_support_idx()` samples up to 5000 training
  embeddings with every class guaranteed present, which matters for class-block-ordered
  caches where a naive first-N sample would be single-class.
- **Subject-disjoint splits throughout.** Folds and the inner validation split are formed
  over subject groups, never over windows.
- **Trained from scratch.** No pretrained encoder or checkpoint is loaded anywhere in
  `run_loso.py` / `run_loso_baseline.py`; no result in the manuscript uses pretraining.
- **Trainability gate.** Every fold logs `inner_train windows → batches/epoch` and aborts
  if a configuration would yield zero batches. See [Corrections](#corrections).

## Deprecated code paths

Two scripts in `ChiShengChen/ACTSNetv1` implement neither the protocol described in the
manuscript nor the one used here, and **must not** be used to reproduce it:

- `actsnet/evaluate.py` — `evaluate_model()` passes the evaluation set as its own support
  set together with its ground-truth labels, so prototypes are built from the labels of
  the samples being classified.
- `actsnet/train.py` — partitions data with `random_split` over *windows*, placing
  segments from the same subject on both sides of the split.

Neither produced any reported result. They are retained there only as the original
single-file demo and are being marked deprecated in that repository.

`run_eegfm_benchmark.py` in that repository uses the EEG-FM-Bench splits and caches, not
the preprocessing described in the manuscript, and its README numbers (SEED-IV 0.3008,
TUAB 0.7457) are therefore **not** the manuscript's numbers (0.35, 0.77) and should not be
compared with them. The pipeline in this repository is the authoritative one for the paper.

## Revision runs (September 2026)

Every model was re-run at a matched batch size after a training-budget defect was found
(see Corrections). The new results live alongside the originals so the two can be compared:

| Directory | Content |
|---|---|
| `results/h1_recheck/` | Mumtaz learning curves, all models at batch 32 (supersedes `results/h1/mumtaz_*` baselines) |
| `results/planB/` | SEED-IV / TUAB / Cavanagh baselines at batch 64, TapNet learning curves, frontal-7 on Mumtaz and Cavanagh |
| `results/planC/` | encoder × head crossover (`*_bigcnnproto_*`), multi-scale-branch ablation, episodic training, compute cost (`compute_cost_*.json`) |
| `results/ocular_control.json` | ocular-contamination control on the raw Mumtaz recordings (`ocular_control.py`) |
| `results/stats_matched_family.txt` | the Holm-corrected comparison family recomputed on these runs (`stats_paper1.py`) |

New switches in `run_loso.py`: `--encoder {actsnet,bigcnn}`, `--multiscale {on,off}`, `--episodic`.
Every fold logs the number of batches per epoch (aborting on zero) and the peak VRAM.
`scripts/submit_all.sh` shows how the runs were queued on a shared GPU scheduler.

### A property of the AC branch

While running the multi-scale-branch ablation we found that the Attentional Convolution
branch, as implemented (instance normalisation without affine parameters followed by an
average over the same time axis), produces an identically zero output at inference; see
`revision_tables.py` and the paper's Methods. All ACTSNet results therefore reflect the
multi-scale branch and the prototypical head. The architecture file in `ACTSNetv1` is
unchanged so that the published model can be reproduced exactly.

## Second revision runs (November 2026)

The learning curves were re-run with training-subject subsets drawn independently in every
fold and stratified by class, and three
analyses were added. Everything is in `results/r2/`; full-data runs whose protocol did not
change stay where they were (the map from corpus, model and fraction to a directory is
`r2_stats.loc`).

| Directory | Content |
|---|---|
| `results/r2/<corpus>_<model>_f010\|f025\|f050` | learning-curve points with the training subjects drawn independently in every fold and stratified by class (Mumtaz 10 seeds, SEED-IV 5, Cavanagh and TUAB 3) |
| `results/r2/*_acfix_*`, `*_acfix_nonorm_*` | ACTSNet-c: ACTSNet with a corrected AC branch (`run_loso.py --ac_fix pool_norm`; `no_norm` is the sensitivity variant) |
| `results/r2/*_bigcnnproto_episodic` | BigCNN with the prototypical head, disjoint support and query sets |
| `results/r2/mumtaz_ica_*` | Mumtaz after ICA removal of ocular components (`pipeline/build_mumtaz.py --ica`) |
| `results/r2/mumtaz_v1_preds_bs32` | batch-32 predictions used for the subject-level analysis |
| `results/r2/h5_*` | test-time robustness, three seeds |
| `results/r2/family.json` | the family of 32 comparisons, written by `r2_stats.py` |

`r2_stats.py` computes every test in the manuscript: two-sided exact paired Wilcoxon tests on
fold-level values (seeds averaged within fold), Holm–Bonferroni over the family, and
fold-level bootstrap confidence intervals. `revision/r2_numbers.py` holds the functions that
format each reported value from these files. `diag_acfix_tuab.py` reproduces the unstable
ACTSNet-c runs on TUAB at 25% and 50% (`results/r2/diag_tuab_acfix_f025_s456_f6.json`).
`scripts/run_r2.sh` lists the exact commands.

The corrected AC branch is defined in `crossover.py` (`_ACEncoderFixed`), so the
architecture file in `ACTSNetv1` is still unchanged.

## Checkpoint-rule sensitivity analysis (December 2026)

The manuscript section "Checkpoint Selection With Few Training Subjects" (Table 13) reads
`results/p3/` through the `p3_*` functions of `revision/r2_numbers.py`. EEGNet and BigCNN were
retrained on Mumtaz and Cavanagh with two changes: the checkpoint is selected among epochs
11-100, and the training-subject subset and the inner validation split are fixed per
(draw, fold). Their values are not interchangeable with the other tables.

| Path | Content |
|---|---|
| `results/p3/dyn` | EEGNet with the selected epoch logged, main checkpoint rule (the early-checkpoint counts). A separate set of runs: three subset draws and three seeds per fold, drawn with the sampler of the first revision, which did not stratify by class |
| `results/p3/dyn_v2` | EEGNet and BigCNN on Mumtaz and Cavanagh under the modified protocol |
| `supplementary/train_logged.py` | the trainer with the modified protocol and a per-epoch log |

The per-fold files here carry no subject lists.

## Third revision (December 2026, release `jmir-r3`)

No run was added or repeated. What changed is how the values are reported and described.

- **Three decimals, and differences from the displayed values.** `r2_stats.DEC = 3`. Balanced
  accuracy, AUROC and AULC are reported to three decimals, and every difference between two
  means is the difference between the two values as displayed (`r2_stats.diff_shown`), so that
  it can be recomputed from the tables. Confidence intervals and P values are computed from
  the unrounded fold-level differences. `family.json` keeps the unrounded mean difference in
  `delta` and the reported one in `delta_displayed`.
- **History of the comparison family.** Of the 32 comparisons, 19 were among the 21 of the
  initial submission (the other 2, ShallowConvNet at batch size 256, were removed), 5 were
  added in the first revision and the 8 comparisons of ACTSNet-c with ACTSNet in the second.
  `revision/r2_numbers.py` records this as `stage` 0, 1 or 2 for each comparison.
- **Validation and checkpoint selection, as implemented.** The training fraction is drawn
  first (`run_loso.subsample_train_subjects`, class-stratified); the inner validation split
  then takes 20% of the retained subjects, rounded up, without stratification
  (`inner_split`, `GroupShuffleSplit`). With one training subject (SEED-IV at 10%) the split
  falls back to 20% of that subject's windows. The retained checkpoint is the earliest epoch
  with the highest validation balanced accuracy. Validation ran after every epoch in
  `run_loso_baseline.py` and after every fifth epoch in `run_loso.py` (`--eval_every 5` in
  `scripts/`), because each validation pass of a prototypical model re-encodes the support
  set. Four early sets of SEED-IV runs with `run_loso.py` used the default of every epoch:
  `results/seed_iv` (full-data ACTSNet), `results/ablation/seed_iv_*`, `results/sweep/` and
  `results/h4/seed_iv_frontal7` (`scripts/run_h1_seediv.sh`, `run_h2h3_ablation.sh`,
  `run_extras.sh`, `run_h4_frontal7.sh`). `run_h5.py` validates both models every fifth
  epoch. `r2_numbers.nval` and `nval_windows` give the validation counts stated in the
  manuscript.
- **Figures.** `figures/` holds Figures 1–3 as submitted. Figure 1 is drawn by
  `figures/src/make_arch.py`; Figure 3 by `plot_curves_matched.py` (the TUAB panel now starts
  at 0.45, so that the chance line lies inside it, and the Cavanagh panel at 0.42, so that
  every ±1 SD bar is shown in full).
- **Model sets in summary statements.** Ranges "across models" in the Abstract and in the
  learning-curve Results cover the five models of Tables 3–6 and Figure 3 (`REF` in
  `revision/r2_numbers.py`). The learning-curve runs of the transformer are in `results/r2`
  but are not tabulated in the manuscript; its full-data values are in Table 2.

## Corrections

While preparing the revision we found and fixed a defect that invalidated part of the
originally submitted low-data results:

`run_h1_mumtaz.sh` passed `--batch_size 256` to the baselines, but the Mumtaz cache holds
only ~20 windows per subject; at 10% and 25% of training subjects the inner-training set
(80 and 200 windows) was smaller than one batch, and with `drop_last=True` each epoch
yielded **zero** batches. Those baselines were therefore evaluated at their random
initialisation and never trained, which is why their scores were identical across two
different training fractions. Corrected runs (all models at a matched batch size) are in
`results/h1_recheck/`; `revision_tables.py --table dup` reproduces both the evidence and
the corrected curve. A trainability gate now aborts any run that would repeat this.

## Provenance

ACTSNet was originally proposed in the first author's 2021 National Taiwan University
master's thesis on MDD EEG classification for TMS treatment-response prediction
(Chen, Chi-Sheng; DOI [10.6342/NTU202101201](https://doi.org/10.6342/NTU202101201);
<https://tdr.lib.ntu.edu.tw/handle/123456789/82206>). The thesis introduced the
architecture and evaluated it on a private clinical cohort.

What is new in the present study, relative to the thesis: public-corpus validation under
a leakage-free subject-grouped protocol; the sample-efficiency question and the learning-
curve analysis; the size-matched capacity control and the encoder × head factorial; the
component ablations with correction for multiple comparisons; the reduced-montage and
test-time robustness analyses; and the preprocessing pipeline and evaluation code in this
repository. No result from the thesis is reused.

## Environment

Python 3.11, PyTorch 2.9.1+cu128 (memory-mapped caches and a lazy dataset since the revision), MNE 1.11, scikit-learn 1.7, SciPy 1.17; single RTX 3090.
Seeds 42/123/456 are fixed per run and recorded in every `summary.json`.
