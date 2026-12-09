#!/bin/zsh
# Mini-étude A / B / C à budget égal (6 M demi-coups), puis évaluation et exploiteurs.
set -e
PY=~/venv-rl/bin/python
cd "$(dirname "$0")"
mkdir -p resultats
for c in A B C; do
  $PY mini_tournoi.py train --cond $c --budget 6e6 --out resultats/$c 2>&1 | grep -v Warning > resultats/log_$c.txt
done
$PY mini_tournoi.py eval --runs resultats/A resultats/B resultats/C --out resultats/eval.json 2>&1 | grep -v Warning > resultats/log_eval.txt
for cible in "A 0" "B 0" "C 0" "C 1" "C 2" "C 3"; do
  set -- ${=cible}
  $PY mini_tournoi.py exploit --cible resultats/$1/final.pkl --agent $2 --budget 6e5 --out resultats/X_$1$2 2>&1 | grep -v Warning > resultats/log_X_$1$2.txt
done
echo FINI > resultats/FINI
