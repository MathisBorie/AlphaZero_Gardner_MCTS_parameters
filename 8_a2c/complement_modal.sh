#!/usr/bin/env bash
# Ajoute les runs A2C au tournoi Elo principal, avec la méthode déjà utilisée pour les joueurs ajoutés après coup :
# tournoi_complement (3_versions_gpu/gpu_modal.py). Les nouveaux joueurs jouent contre les 266 joueurs du tournoi
# (PPO à 1/2/4/8 M, PPO + MCTS, aléatoire, glouton, minimax2, Pgx, Pgx + MCTS 8/32), puis tout le classement
# Bradley-Terry est recalculé. À lancer depuis la racine du dépôt (branche a2c), avec le compte Modal qui possède
# le volume « gardner-runs ».
#
#   bash 8_a2c/complement_modal.sh <dossier runs_a2c décompressé de poids_a2c_tournoi.zip (40 runs, poids allégés)>
set -euo pipefail
SRC=${1:?dossier runs_a2c}
VOL=gardner-runs
SAUV=8_a2c/resultats/sauvegarde_tournoi_$(date +%Y%m%d_%H%M)
mkdir -p "$SAUV"

# 1. sauvegarde des fichiers du tournoi actuel (tournoi_complement les réécrit dans le volume)
modal volume get "$VOL" /tournoi/resultats.json "$SAUV/resultats.json"
modal volume get "$VOL" /tournoi/elo.json "$SAUV/elo.json"

# 2. copie des runs A2C dans le volume : poids et resume.json du représentant à 1, 2, 4 et 8 M (pas les etat.pkl)
for d in "$SRC"/*_A2C*_b8M_s*_gpu; do
  [ -f "$d/final.pkl" ] && [ -f "$d/resume.json" ] || { echo "incomplet, ignoré : $d"; continue; }
  run=$(basename "$d")
  tmp=$(mktemp -d)/$run
  mkdir -p "$tmp"
  cp "$d/final.pkl" "$d/resume.json" "$tmp/"
  for p in pt_1M pt_2M pt_4M; do
    if [ -f "$d/$p/final.pkl" ] && [ -f "$d/$p/resume.json" ]; then
      mkdir -p "$tmp/$p"; cp "$d/$p/final.pkl" "$d/$p/resume.json" "$tmp/$p/"
    fi
  done
  modal volume put "$VOL" "$tmp" "/$run"
  echo "envoyé : $run"
done

# 3. complément du tournoi (GPU T4 sur Modal, même moteur outils/tournoi_elo.py que le tournoi principal)
modal run 3_versions_gpu/gpu_modal.py::tournoi_complement

# 4. rapatriement du nouveau classement
modal volume get "$VOL" /tournoi/elo.json 8_a2c/resultats/elo_avec_a2c.json
modal volume get "$VOL" /tournoi/resultats.json 8_a2c/resultats/resultats_avec_a2c.json
echo "classement : 8_a2c/resultats/elo_avec_a2c.json (ancien tournoi sauvegardé dans $SAUV)"
