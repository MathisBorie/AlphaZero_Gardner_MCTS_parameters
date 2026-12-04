#!/bin/zsh
# Population C avec 2x et 4x le budget : un seul run de 24 M demi-coups, sauvegardé à 12 M
# (avec des hyperparamètres constants, c'est exactement un run de 12 M).
set -e
PY=~/venv-rl/bin/python
cd "$(dirname "$0")"
$PY mini_tournoi.py train --cond C --budget 2.4e7 --out runs/C24 --sauvegardes 1.2e7 2>&1 | grep --line-buffered -v Warning > runs/log_C24.txt
$PY mini_tournoi.py eval --runs runs/A runs/B runs/C runs/C24:final_12M.pkl runs/C24 --out runs/eval2.json 2>&1 | grep --line-buffered -v Warning > runs/log_eval2.txt
for f in final_12M final; do
  for i in 0 1 2 3; do
    $PY mini_tournoi.py exploit --cible runs/C24/$f.pkl --agent $i --budget 6e5 --out runs/X_C24_${f}_$i 2>&1 | grep -v Warning > runs/log_X_C24_${f}_$i.txt
  done
done
echo FINI > runs/FINI2
