#!/bin/zsh
# Mini-étude A / B / C à budget égal (6 M demi-coups), puis évaluation et exploiteurs.
set -e
PY=~/venv-rl/bin/python
cd "$(dirname "$0")"
mkdir -p runs
for c in A B C; do
  $PY mini_tournoi.py train --cond $c --budget 6e6 --out runs/$c 2>&1 | grep -v Warning > runs/log_$c.txt
done
$PY mini_tournoi.py eval --runs runs/A runs/B runs/C --out runs/eval.json 2>&1 | grep -v Warning > runs/log_eval.txt
for cible in "A 0" "B 0" "C 0" "C 1" "C 2" "C 3"; do
  set -- ${=cible}
  $PY mini_tournoi.py exploit --cible runs/$1/final.pkl --agent $2 --budget 6e5 --out runs/X_$1$2 2>&1 | grep -v Warning > runs/log_X_$1$2.txt
done
echo FINI > runs/FINI
