# Réorganisation du dépôt

Branche `refacto/arborescence`, copie de `claude/friendly-davinci-hz4a8u` (@ b9b0e12, l'état le plus récent, qui
contient `main` + le rapport LaTeX). **`main` et les autres branches n'ont pas été modifiées** : aucune fusion
dedans, aucune suppression, aucun force-push. L'ancien ordre reste consultable tel quel sur ces branches.

Règle suivie : **un dossier par partie de `rapport/rapport.tex`**, qui regroupe son code, ses résultats bruts et ses
figures intermédiaires ; **tout ce qui sert à plusieurs parties est dans `outils/`**.
Les fichiers ont été déplacés par `git mv` dans un commit sans aucune modification de contenu (historique conservé :
`git log --follow`), puis les scripts ont été branchés sur `outils/` dans des commits séparés.

## 1. Arborescence

```
outils/                          boîte à outils partagée (paquet Python : pip install -e .)
  chemins.py                     où est chaque dossier ; parcours de tous les runs comme l'ancien runs_kaggle/*/*
  jeu.py                         environnement Pgx en lot, masquer, empiler, prendre, reinit_si_fini, materiel
  reseau.py                      BlocResiduel, ActeurCritique, politique(reseau, params, température)
  adversaires.py                 coup_aleatoire, coup_glouton, en_lot
  matchs.py                      parties(pol0, pol1, cle, n), match
  recherche.py                   fonction récurrente de la recherche Gumbel MuZero (mctx)
  elo.py                         lire_elo, agreger, bradley_terry, bootstrap
  agents.py                      catalogue des agents publiés, poids, évaluateurs, modèle Pgx
  pdf.py                         palette, styles, tableau, figure, pied de page des rapports intermédiaires
  ligue.py                       moteur d'entraînement : variantes, PPO par siège (python -m outils.ligue)
  tournoi_elo.py                 moteur du tournoi Elo (lancé sur Modal par 3_versions_gpu/gpu_modal.py)
notebooks/                       intro JAX + Pgx, PPO pédagogique (autonomes ; une cellule renvoie vers outils/)
1_mini_etude/                    étude préliminaire A / B / C
  mini_tournoi.py, lancer_mini.sh, lancer_c24.sh, courbes.py
  resultats/                     runs A, B, C, C24, exploiteurs X_*, eval*.json, figures/
2_campagne_cpu/                  §9 + annexe : campagne exploratoire sur les CPU de Kaggle (28 variantes)
  pilote.py, etat.json, PASSATION.md, bilan.py, courbes_dash.py, rapport_pdf.py, tournoi_fig.py
  resultats/                     ligue-002 … ligue-068 (noyaux Kaggle), bilan.json
  rapport_intermediaire/         rapport_variantes.pdf, fig/, dash/ (tableau de bord)
3_versions_gpu/                  §4-5 : protocole commun, 9 versions × 5 graines sur GPU
  gpu_modal.py, rapport_versions.py
  resultats/modal/               runs Modal PPO (38)
  resultats/kaggle_gpu/          ligue-059, ligue-060 (graines 0 et 1 sur GPU Kaggle)
  rapport_intermediaire/         rapport_versions.pdf, fig/ (schémas des versions)
4_tournoi_elo/                   §6 : tournoi et classement Elo
  lecture_tournoi.py, analyse_elo.py, tableau_croise.py
  resultats/                     elo.json, elo_avec_az.json, resultats.json, croise_*.csv, …
  fig/                           elo_*.png, croise_*.png
5_mcts_au_jeu/                   §7 : la recherche au moment de jouer — analyse_mcts.py, fig/
6_alphazero/                     §8 : la recherche pendant l'entraînement — analyse_az.py, fig/, resultats/modal/ (20 runs *_AZ_*)
7_jouer/                         appli locale (jouer.py, page.html), agents/ (16 agents), export_web/ (export vers docs/ + tests)
rapport/                         rapport final LaTeX, figures.py, fig/, tableaux
docs/                            site GitHub Pages (inchangé)
pyproject.toml                   paquet outils/ et dépendances (extras : pgx, rapports, modal, tout)
```

## 2. Correspondance ancien → nouveau chemin

| Ancien | Nouveau |
|---|---|
| `experiences/ligue.py` | `outils/ligue.py` (`python -m outils.ligue …`) |
| `experiences/tournoi_elo.py` | `outils/tournoi_elo.py` |
| `experiences/mini_tournoi.py`, `lancer_mini.sh`, `lancer_c24.sh`, `courbes.py` | `1_mini_etude/` |
| `experiences/runs/` | `1_mini_etude/resultats/` |
| `experiences/kaggle/{pilote.py, etat.json, PASSATION.md, bilan.py, courbes_dash.py, rapport_pdf.py, tournoi_fig.py}` | `2_campagne_cpu/` |
| `experiences/kaggle/bilan.json` | `2_campagne_cpu/resultats/bilan.json` |
| `experiences/kaggle/dash/`, `kaggle/rapport/rapport_variantes.pdf` | `2_campagne_cpu/rapport_intermediaire/` |
| `experiences/runs_kaggle/ligue-0XX/` | `2_campagne_cpu/resultats/ligue-0XX/` (sauf 059, 060 → `3_versions_gpu/resultats/kaggle_gpu/`) |
| `experiences/kaggle/rapport_versions.py`, `kaggle/rapport/rapport_versions.pdf` | `3_versions_gpu/` |
| `experiences/modal/gpu_modal.py` | `3_versions_gpu/gpu_modal.py` |
| `experiences/runs_kaggle/modal/<run>` | `3_versions_gpu/resultats/modal/<run>` ; `*_AZ_*` → `6_alphazero/resultats/modal/` |
| `experiences/modal/lecture_tournoi.py`, `analyse_elo.py`, `tableau_croise.py` | `4_tournoi_elo/` |
| `experiences/runs_kaggle/tournoi/` | `4_tournoi_elo/resultats/` |
| `experiences/analyse_mcts.py` | `5_mcts_au_jeu/` |
| `experiences/analyse_az.py` | `6_alphazero/` |
| `experiences/kaggle/rapport/fig/*.png` | rangées avec le script qui les produit : `2_campagne_cpu/…/fig`, `3_versions_gpu/…/fig`, `4_tournoi_elo/fig`, `5_mcts_au_jeu/fig`, `6_alphazero/fig` |
| `experiences/jouer/` | `7_jouer/` |
| `experiences/web/` | `7_jouer/export_web/` |
| `experiences/baselines/`, `experiences/modal/baselines/` (non versionnés) | `baselines/` à la racine (ou variable `DOSSIER_PGX`) |

## 3. Doublons supprimés

| Code dupliqué | Copies avant | Maintenant |
|---|---|---|
| `BlocResiduel`, `ActeurCritique` | `ligue.py`, `mini_tournoi.py`, `jouer.py` | `outils/reseau.py` (la copie de `jouer.py` ne différait que par l'initialisation, sans effet sur des poids chargés) |
| `masquer`, `empiler`, `prendre`, `reinit_si_fini`, `materiel`, environnement en lot | `ligue.py`, `mini_tournoi.py` | `outils/jeu.py` |
| `coup_aleatoire`, `coup_glouton`, `en_lot` | `ligue.py`, `mini_tournoi.py` | `outils/adversaires.py` |
| `pol_reseau` | `ligue.py`, `mini_tournoi.py` | `outils/reseau.politique` |
| `match` (+ `cont`, `corps`), `match_r` du tournoi | `ligue.py`, `mini_tournoi.py`, `tournoi_elo.py` | `outils/matchs.py` |
| fonction récurrente MCTS `rec` | `jouer.py`, `tournoi_elo.py`, `generer_references.py` | `outils/recherche.py` |
| `agreger` / `matrices`, Bradley-Terry, bootstrap | `tournoi_elo.py`, `tableau_croise.py` | `outils/elo.py` |
| lecture de `elo.json` | `analyse_elo.py`, `analyse_mcts.py`, `analyse_az.py` | `outils/elo.lire_elo` |
| chargement des agents publiés | `jouer.py`, `exporter.py`, `generer_references.py` (via `import jouer`) | `outils/agents.py` |
| palette, styles, tableau, figure, pied de page PDF | `rapport_pdf.py`, `rapport_versions.py` (qui l'importait via `sys.path`) | `outils/pdf.py` |
| 15 constantes de chemins, 8 `sys.path.insert` | partout | `outils/chemins.py` ; plus aucun `sys.path.insert` |

Volontairement **non fusionnés** :
- les fonctions de `mini_tournoi.py` qui dépendent de sa configuration (8 blocs contre 16 dans la ligue, facteur
  d'échantillon 1,08 contre 1,04…) : `avant_blocs`, `rollout`, `gae_par_siege`, `perte_ppo`, `tailles`, `iteration`,
  `entrainer`… La mini-étude reste reproductible à l'identique ;
- les homonymes sans rapport (`lire`, `ecrire`, `sauver`, `charger`, `groupe`, `agreger` de `rapport_pdf.py`, `main`…) ;
- les notebooks, versions pédagogiques autonomes.

## 4. Infrastructure

- **Kaggle** (`2_campagne_cpu/pilote.py`) : le noyau reçoit une archive zip du paquet `outils/` (au lieu de `ligue.py`
  seul) et lance `python -m outils.ligue` (vérifié : script de noyau généré, archive extraite dans un dossier vide,
  `outils` chargé depuis l'archive).
- **Modal** (`3_versions_gpu/gpu_modal.py`) : `outils/` est copié dans l'image (`/root/code/outils`,
  `PYTHONPATH=/root/code`) ; les résultats rapatriés vont dans `3_versions_gpu/resultats/modal/` ou
  `6_alphazero/resultats/modal/` selon le run. Non relancé (campagne finie, compte Modal).

## 5. Vérifications

Même environnement pour l'ancien et le nouveau code (Python 3.13, jax 0.12.1, flax 0.12.12, pgx 2.6.0, mctx 0.0.71).

| Vérification | Résultat |
|---|---|
| `compileall` et `--help` de chaque script, `python -m outils.ligue liste` | OK |
| 11 scripts d'analyse et de rapport, rejoués dans l'ancien et le nouvel arbre | 35 fichiers produits identiques octet pour octet (JSON : hors chemins absolus et texte d'aide recopiés dedans), dont `rapport_variantes.pdf` et toutes les figures de `rapport/` ; figures et tableaux des 3 `analyse_*` identiques ; sorties console identiques aux chemins près |
| Réseau et recherche MCTS contre `references.json.gz` (généré par l'ancien code) | recherche : 80/80 identiques (coup, visites, π′) ; réseau : écart 1,3e-5, le même qu'avec l'ancien code sur cette machine |
| Test du site `node 7_jouer/export_web/tests/test.mjs` | « tout est identique » |
| Appli locale `7_jouer/jouer.py` | page servie, partie lancée contre A_s0@8M avec recherche 8×8 |
| Entraînements à graine fixe (≈ 33 000 demi-coups), ancien contre nouveau code : ligue A (self-play), ligue B (anciennes versions), mini-étude A, mini-étude C (population de 4), exploiteur | **poids `final.pkl` identiques bit à bit**, journaux (pertes, évaluations) et `resume.json` identiques hors durées |

## 6. Problèmes déjà présents dans le code d'origine (non corrigés)

- `tableau_croise.py` plante (`KeyError: 'A@8M+M8x8'`) : `elo.json` contient maintenant des joueurs MCTS que la
  fonction `groupe` ne prévoit pas. Même erreur avant et après.
- `rapport_versions.py` échouait si on lançait `rapport_pdf.py` avant : ce dernier efface du dossier de figures
  commun les PNG qu'il ne produit pas, dont `elo_echelle.png`. Comme chaque partie a maintenant son dossier de
  figures, il fonctionne (effet de bord de la séparation, pas de changement de code).
- Les commentaires de `docs/js/*.js` citent encore `experiences/…` (le site n'a pas été touché).
- Le modèle AlphaZero de Pgx (`gardner_chess_v0.ckpt`) se télécharge depuis Google Drive : impossible dans
  l'environnement de vérification, donc les chemins de code qui l'utilisent (ancre « pgx », tournoi) ont été vérifiés
  par lecture et par les tests ci-dessus, pas par exécution.
