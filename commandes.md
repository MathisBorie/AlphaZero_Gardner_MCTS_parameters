# Commandes de calcul (lancées ou à lancer)

Les calculs Modal ont été lancés par Zakariya depuis son Mac, sur son propre compte (`boumenadz59`), en suivant la
section « Variante » ci-dessous. Je n'ai lancé moi-même que des calculs locaux sur CPU (fusion, analyses, figures),
qui ne coûtent rien.

Tarif utilisé pour les estimations : T4 Modal ≈ 0,59 $/h (à vérifier sur ta page de facturation, sans compter le CPU et la mémoire).

| # | calcul | où | estimé | réel |
|---|---|---|---|---|
| 0 | fusion des tournois, B − A, figures (T3, T4, T5 sur 5 graines) | CPU local | 0 $ (20 s) | 0 $ |
| 1 | T1 : 20 runs A et B, graines 5 à 14 | Modal T4 (compte boumenadz59) | ~3,5 h de GPU ≈ 2 à 2,5 $ | 3,1 h de GPU mesurées (8,2 à 10,8 min par run) ; montant en $ à relever |
| 2 | T5 : tournoi neuf `tournoi_chef` (80 nouveaux réseaux + 6 références, 59 088 parties) | Modal T4 (compte boumenadz59) | ≈ 0,3 à 0,6 $ | montant en $ à relever |
| 3 | (optionnel) test T2 : A_AZ_MB512 et C_STAB_AZ_MB2048, 3 graines chacun | Modal T4 | 6 runs × ~25 min ≈ 2,5 h ≈ 1,5 $ | – |

Total pour 1 et 2 : **3 à 4 $** sur les 30 $.

## Préparer le clone (une fois)

```bash
DEPOT=~/CHEMIN/VERS/AlphaZero_Gardner_MCTS_parameters        # ton dépôt (à adapter)
cd "$DEPOT/.."
git clone --branch refacto/arborescence https://github.com/MathisBorie/AlphaZero_Gardner_MCTS_parameters travail_revue
cd travail_revue
unzip -o ~/Downloads/revue_T1_T6.zip                         # fichiers livrés (mêmes chemins que le dépôt)
pip install -e ".[tout]"                                     # facultatif : voir la ligne PYTHONPATH ci-dessous
export PYTHONPATH="$PWD"            # INDISPENSABLE : sinon `import outils` prend ton dépôt (installation éditable)
export DOSSIER_PGX="$DEPOT/baselines"                        # gardner_chess_v0.ckpt, requis par l'image Modal
python -c "import outils.chemins as c; print(c.RACINE)"      # doit afficher …/travail_revue
```

Attention : si tu relances `pip install -e` dans le clone, ton dépôt n'est plus le paquet installé. Le plus simple
est de ne pas le faire et de compter sur `PYTHONPATH`. Sinon, refais `pip install -e .` dans ton dépôt à la fin.

## 1. T1 : lancer les 20 runs (en arrière-plan sur Modal)

```bash
IDS="A_b8M_s5_gpu B_b8M_s5_gpu A_b8M_s6_gpu B_b8M_s6_gpu A_b8M_s7_gpu B_b8M_s7_gpu A_b8M_s8_gpu B_b8M_s8_gpu \
A_b8M_s9_gpu B_b8M_s9_gpu A_b8M_s10_gpu B_b8M_s10_gpu A_b8M_s11_gpu B_b8M_s11_gpu A_b8M_s12_gpu B_b8M_s12_gpu \
A_b8M_s13_gpu B_b8M_s13_gpu A_b8M_s14_gpu B_b8M_s14_gpu"
python 3_versions_gpu/gpu_modal.py lancer --ids $IDS         # redéploie l'app avec outils/ du clone, puis spawn ×20
```
Le redéploiement embarque le correctif de `tournoi_elo.py`. Le code d'entraînement est identique, octet pour octet
(`git diff 7899dad -- outils/ligue.py` est vide). Suivi : tableau de bord Modal, app `gardner-ligue`. Avec 10
conteneurs, compte ~25 min de temps réel.

Rapatrier quand tout est fini (`--ids` est indispensable, car `lancer` ne met pas le statut à « lancee ») :
```bash
python 3_versions_gpu/gpu_modal.py rapatrier --ids $IDS     # doit afficher 20 lignes « finie » ; met etat.json à jour
```

## 2. T5 : tournoi complémentaire, puis analyse

On ajoute les 80 nouveaux réseaux au tournoi des 266 joueurs, en partant de la copie versionnée de ce tournoi :
la fusion locale vérifie que le nouveau fichier prolonge exactement ces parties.
```bash
modal volume cp gardner-runs /tournoi/resultats.json /tournoi/resultats_avant_T5.json   # sauvegarde
modal volume cp gardner-runs /tournoi/elo.json /tournoi/elo_avant_T5.json
modal volume put gardner-runs 4_tournoi_elo/resultats/resultats.json /tournoi/resultats_266.json
modal run 3_versions_gpu/gpu_modal.py::tournoi_complement --source resultats_266.json --partenaires-mcts 10
# (si ta version de modal refuse --partenaires-mcts : --partenaires_mcts)
```
La première ligne du journal doit lister **80 nouveaux joueurs** (A_s5@1M … B_s14@8M), et uniquement ceux-là. Si la
liste contient autre chose, arrête (Ctrl-C) et préviens-moi. Le volume contient peut-être des runs que je ne vois pas.

```bash
modal volume get gardner-runs /tournoi/resultats.json 4_tournoi_elo/resultats/resultats_t5.json
python 4_tournoi_elo/fusion_tournois.py                      # échelle unique, 455 joueurs
python 4_tournoi_elo/b_contre_a.py --graines 0-14 --out 4_tournoi_elo/resultats/b_contre_a_15.json
ECHELLE=fusion python rapport/figures.py                     # fichiers *_fusion et chiffres_fusion.json (B − A sur 15 graines)
```
Ensuite, mettre à jour les deux phrases marquées `% T5 :` dans `rapport/rapport_propose.tex`. Le tableau 1 garde
5 graines par version pour rester homogène ; le texte du §5.3 cite les 15 graines.

## 3. (Optionnel) Test de l'explication T2

Ce test ajoute deux variantes à `outils/ligue.py`, juste après la boucle `for _v in ("A", "B", "C_STAB", "PRINC_SP")`.
C'est un ajout pur : les variantes et les runs existants ne changent pas.
```python
VARIANTES["A_AZ_MB512"] = dict(VARIANTES["A_AZ"], taille_mb=512,
                               desc="A_AZ avec des mini-lots de 512 (autant de pas par transition que C_STAB_AZ, à 1,5x près)")
VARIANTES["C_STAB_AZ_MB2048"] = dict(VARIANTES["C_STAB_AZ"], taille_mb=None, moyenne=None,
                                     desc="C_STAB_AZ avec des mini-lots de 2048 et sans moyenne des poids")
```
Ensuite, ajouter dans etat.json `A_AZ_MB512_b8M_s{0,1,2}_gpu` et `C_STAB_AZ_MB2048_b8M_s{0,1,2}_gpu`, avec budget_x 0
comme les runs AZ existants, puis `lancer --ids …`. Les ancres de fin de run (score contre Pgx) suffisent pour
conclure, sans passer par le tournoi.

## Variante : tout sur ton propre compte Modal (sans accès au volume d'origine)

Les poids des 266 anciens joueurs ne sont que dans le volume d'origine, donc `tournoi_complement` n'est pas possible
ici. À la place, on organise un **tournoi neuf** entre les 80 nouveaux réseaux (20 runs × 4 sauvegardes) et les
6 références (aléatoire, glouton, minimax 2, Pgx, Pgx + 8, Pgx + 32). Les références sont des programmes fixes,
identiques d'un compte à l'autre : `fusion_tournois.py` s'en sert pour relier ces parties aux 589 376 parties
existantes, dans un seul ajustement.

Réserve à écrire dans le rapport : les graines 5 à 14 ne sont reliées aux graines 0 à 4 que par les références.
Un éventuel biais touche de la même façon les nouvelles graines de A et de B, donc il se compense en grande partie
dans B − A. On donne aussi B − A sur les seules graines 5 à 14, et la mesure par les ancres (score contre Pgx,
même protocole pour les 15 graines) en contrôle.

Coût estimé : runs ≈ 2 à 2,5 $, tournoi neuf (~60 000 parties) ≈ 0,3 à 0,6 $, construction de l'image la
première fois ≈ quelques centimes.

Commandes (sans commentaires, pour zsh) :
```bash
python3 -m modal profile current
cd ../travail_revue
export PYTHONPATH="$PWD"
export DOSSIER_PGX="$DEPOT/baselines"
ls "$DOSSIER_PGX"
python3 3_versions_gpu/gpu_modal.py lancer --ids $IDS
```
Attendre que les 20 runs soient finis (tableau de bord Modal, app `gardner-ligue`, ~25 min), puis :
```bash
python3 3_versions_gpu/gpu_modal.py rapatrier --ids $IDS
python3 -m modal run --detach 3_versions_gpu/gpu_modal.py::tournoi_chef --parties-phase2 30000 --tours 2
```
Le tournoi tourne sur Modal (~30 à 60 min), même si tu fermes le terminal. Quand l'app affiche « fini » :
```bash
python3 -m modal volume get gardner-runs /tournoi/resultats.json 4_tournoi_elo/resultats/resultats_perso.json
python3 4_tournoi_elo/fusion_tournois.py --t5
python3 4_tournoi_elo/b_contre_a.py --graines 0-14 --out 4_tournoi_elo/resultats/b_contre_a_15.json
python3 4_tournoi_elo/b_contre_a.py --graines 5-14
python3 4_tournoi_elo/b_contre_a.py --ancres --graines 0-14
```


## Ce qui a réellement été lancé (9 décembre 2026, Mac de Zakariya, zsh, Python 3.9)
```bash
cd ~/travail_revue
export PYTHONPATH="$PWD"
export DOSSIER_PGX="$PWD/baselines"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
python3 3_versions_gpu/gpu_modal.py lancer --ids ${=IDS}
python3 3_versions_gpu/gpu_modal.py rapatrier --ids ${=IDS}
python3 -m modal run --detach 3_versions_gpu/gpu_modal.py::tournoi_chef --parties-phase2 30000 --tours 2
python3 -m modal volume get gardner-runs /tournoi/etat.json etat_tournoi.json
python3 -m modal volume get gardner-runs /tournoi/resultats.json 4_tournoi_elo/resultats/resultats_perso.json
```
Pourquoi ces adaptations :
- sous zsh, `$IDS` n'est pas découpé en mots, il faut écrire `${=IDS}` ;
- sous Python 3.9, le client Modal est limité à la version 1.2.6, d'où `MODAL_IMAGE_BUILDER_VERSION=2025.06` ;
- le modèle Pgx a été téléchargé avec `pgx._src.utils._download`, car `dm-haiku` refuse Python 3.9.

Analyse (CPU local) :
```bash
python3 4_tournoi_elo/fusion_tournois.py --t5
python3 4_tournoi_elo/b_contre_a.py --graines 0-14 --out 4_tournoi_elo/resultats/b_contre_a_15.json
python3 4_tournoi_elo/b_contre_a.py --graines 5-14
python3 4_tournoi_elo/b_contre_a.py --ancres --graines 0-14
ECHELLE=fusion python3 rapport/figures.py
```
