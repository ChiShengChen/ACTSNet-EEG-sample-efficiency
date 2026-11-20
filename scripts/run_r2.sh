#!/usr/bin/env bash
# ============================================================================
# Round 2 of the revision (November 2026) -- 重跑佇列
#
#   A  編輯 5 / V5   MDD subject-level 改用 batch-32(--dump_preds)
#   B  V2            學習曲線:逐折獨立 + 依類別分層抽樣 + 增加重複
#                    (Mumtaz 10 seeds、SEED-IV 5、Cavanagh 3、TUAB 3)
#   C  V1 / 編輯 9   修正版 AC branch(--ac_fix pool_norm;no_norm 為敏感度)
#   D  V10           BigCNN + prototypical head,support/query 不相交(--episodic)
#   E  V5            Table 9 robustness 補成 3 seeds
#   F  V9            ICA 去眼動後的 Mumtaz(prep_cache/mumtaz_ica)
#
# 產物寫到 results/r2/,不覆蓋前一輪。全部經 gq submit;已有 summary.json 的略過。
#   bash scripts/run_r2.sh          提交
#   DRY=1 bash scripts/run_r2.sh    只列出
# 優先序用 -p:小 cohort(結論所在)先跑,TUAB 最後。
# ============================================================================
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
PY=${PY:-python}
DRY=${DRY:-0}
LEDGER=results/r2/gq_submitted.tsv
mkdir -p results/r2; touch "$LEDGER"
n=0

sub() {  # prio gqargs out cmd...
  local prio=$1 gqargs=$2 out=$3; shift 3
  [ -f "$out/summary.json" ] && return
  grep -q "	$out	" "$LEDGER" && return          # 已提交過
  local name="r2-$(basename "$out")"
  n=$((n+1))
  if [ "$DRY" = 1 ]; then echo "[-p $prio $gqargs] $name"; return; fi
  mkdir -p "$out"
  # shellcheck disable=SC2086
  id=$(gq submit -p "$prio" $gqargs -n "$name" -- bash -c "$* > $out/run.log 2>&1" 2>&1 | grep -oE '#?[0-9]+' | head -1)
  printf '%s\t%s\t%s\t%s\n' "$(date +%F_%T)" "$out" "${id:-?}" "-p $prio $gqargs" >> "$LEDGER"
  echo "submitted ${id:-?}  $name"
}

FR=(0.10 0.25 0.50); TG=(f010 f025 f050)
bs_of()   { case $1 in mumtaz*) echo 32;; *) echo 64;; esac; }
cw_of()   { case $1 in seed_iv) echo "";; *) echo "--class_weight";; esac; }
seeds_of(){ case $1 in mumtaz) echo "42 123 456 789 1011 2024 31 7 99 5";;
                       seed_iv) echo "42 123 456 789 1011";; *) echo "42 123 456";; esac; }
prio_of() { case $1 in mumtaz) echo 6;; seed_iv) echo 5;; cavanagh) echo 3;; tuab) echo 1;; esac; }
# 宣告 = 實測峰值 + ~20%(2026-11-12 量得:v1 3.8G、EEGNet 1.4G、BigCNN 0.7G;TUAB 沿用上一輪)
g_base()  { case $1 in tuab) echo "-g 6G -c 2 -m 16";; *) echo "-g 2G -c 2 -m 8";; esac; }
g_v1()    { case $1 in tuab) echo "-g 8G -c 2 -m 16";; *) echo "-g 5G -c 2 -m 8";; esac; }
g_tap()   { case $1 in seed_iv) echo "-g 4G -c 2 -m 8";; tuab) echo "-g 7G -c 2 -m 16";; *) echo "-g 7G -c 2 -m 8";; esac; }
V1="$PY -u run_loso.py --epochs 100 --eval_every 5"
BL="$PY -u run_loso_baseline.py --epochs 100"

# ---- A: MDD batch-32 predictions for the subject-level analysis ------------
sub 9 "-g 6G -c 2 -m 8" results/r2/mumtaz_v1_preds_bs32 \
  $V1 --cache_dir prep_cache/mumtaz --seeds 42 123 456 --batch_size 32 --class_weight \
  --dump_preds --output_dir results/r2/mumtaz_v1_preds_bs32

# ---- F: ICA-corrected Mumtaz (full data, batch 32) --------------------------
sub 8 "-g 6G -c 2 -m 8" results/r2/mumtaz_ica_v1 \
  $V1 --cache_dir prep_cache/mumtaz_ica --seeds 42 123 456 --batch_size 32 --class_weight \
  --dump_preds --output_dir results/r2/mumtaz_ica_v1
for m in eegnet bigcnn; do
  sub 8 "-g 4G -c 2 -m 8" results/r2/mumtaz_ica_$m \
    $BL --cache_dir prep_cache/mumtaz_ica --model $m --seeds 42 123 456 --batch_size 32 \
    --class_weight --output_dir results/r2/mumtaz_ica_$m
done

# ---- D: BigCNN + proto, disjoint support/query ------------------------------
sub 8 "-g 6G -c 2 -m 8" results/r2/mumtaz_bigcnnproto_episodic \
  $V1 --cache_dir prep_cache/mumtaz --seeds 42 123 456 --batch_size 32 --class_weight \
  --encoder bigcnn --episodic --output_dir results/r2/mumtaz_bigcnnproto_episodic
sub 2 "-g 6G -c 2 -m 8" results/r2/seed_iv_bigcnnproto_episodic \
  $V1 --cache_dir prep_cache/seed_iv --seeds 42 123 456 --batch_size 64 \
  --encoder bigcnn --episodic --output_dir results/r2/seed_iv_bigcnnproto_episodic

# ---- B + C: stratified per-fold learning curves ----------------------------
for ds in mumtaz seed_iv cavanagh tuab; do
  bs=$(bs_of $ds); cw=$(cw_of $ds); sd=$(seeds_of $ds); p=$(prio_of $ds)
  for i in 0 1 2; do
    f=${FR[$i]}; t=${TG[$i]}; c="--cache_dir prep_cache/$ds --seeds $sd --batch_size $bs $cw --train_frac $f"
    sub $p "$(g_v1 $ds)"  results/r2/${ds}_v1_$t      $V1 $c --output_dir results/r2/${ds}_v1_$t
    for m in eegnet bigcnn transformer; do
      [ $m = transformer ] && [ $ds != tuab ] && gb="-g 4G -c 2 -m 8" || gb="$(g_base $ds)"
      sub $p "$gb" results/r2/${ds}_${m}_$t $BL $c --model $m --output_dir results/r2/${ds}_${m}_$t
    done
    sub $p "$(g_tap $ds)" results/r2/${ds}_tapnet_$t  $V1 $c --branch lstm --output_dir results/r2/${ds}_tapnet_$t
    # C: corrected AC branch on the same draws
    sub $p "$(g_v1 $ds)"  results/r2/${ds}_acfix_$t   $V1 $c --ac_fix pool_norm --output_dir results/r2/${ds}_acfix_$t
    # 2x2 crossover cells that were also drawn with the old sampler
    if [ $ds = mumtaz ] || [ $ds = seed_iv ]; then
      sub $((p-1)) "$(g_v1 $ds)" results/r2/${ds}_bigcnnproto_$t $V1 $c --encoder bigcnn --output_dir results/r2/${ds}_bigcnnproto_$t
    fi
    if [ $ds = mumtaz ]; then
      sub $((p-1)) "$(g_v1 $ds)" results/r2/${ds}_ac_softmax_$t $V1 $c --head softmax --output_dir results/r2/${ds}_ac_softmax_$t
    fi
  done
  # C: corrected AC branch at full data (3 seeds, as every other full-data row)
  c="--cache_dir prep_cache/$ds --seeds 42 123 456 --batch_size $bs $cw"
  sub $p "$(g_v1 $ds)" results/r2/${ds}_acfix_f100 $V1 $c --ac_fix pool_norm --output_dir results/r2/${ds}_acfix_f100
  if [ $ds = mumtaz ] || [ $ds = seed_iv ]; then
    sub $((p-1)) "$(g_v1 $ds)" results/r2/${ds}_acfix_nonorm_f100 $V1 $c --ac_fix no_norm --output_dir results/r2/${ds}_acfix_nonorm_f100
  fi
done

# ---- E: test-time robustness with 3 seeds ----------------------------------
for ds in mumtaz seed_iv; do
  for m in v1 eegnet; do
    sub 4 "-g 6G -c 2 -m 8" results/r2/h5_${ds}_$m \
      $PY -u run_h5.py --cache_dir prep_cache/$ds --model $m --seeds 42 123 456 \
      --batch_size $(bs_of $ds) $(cw_of $ds) --output_dir results/r2/h5_${ds}_$m
  done
done

echo "共 $n 個 job$( [ "$DRY" = 1 ] && echo '(dry run)' )"
