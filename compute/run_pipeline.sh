#!/bin/bash
# Полный конвейер (после 01, 02 и 03_tune.py): оценка, кривые, эффективность, экстраполяция, важность, срезы
set -e
cd "$(dirname "$0")"
for p in A C; do python3 04_evaluate.py $p > results/eval_log_$p.txt 2>&1; echo "eval $p done"; done
for p in A C; do python3 04b_mlp_curves.py $p > results/curves_log_$p.txt 2>&1; echo "curves $p done"; done
for p in A C; do python3 05_data_efficiency.py $p > results/dataeff_log_$p.txt 2>&1; echo "dataeff $p done"; done
for p in A C; do python3 06_extrapolation.py $p > results/extrap_log_$p.txt 2>&1; echo "extrap $p done"; done
for p in A C; do python3 07_importance.py $p > results/importance_log_$p.txt 2>&1; echo "importance $p done"; done
for p in A C; do python3 08_trends.py $p > results/trends_log_$p.txt 2>&1; echo "trends $p done"; done
echo PIPELINE_DONE
