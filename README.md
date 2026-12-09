# Échecs de Gardner 5×5 : contre qui entraîner l'agent ?

Projet du cours INF8250AE (apprentissage par renforcement, Polytechnique Montréal).
Mathis Borie, Thomas Chanu, Zakariya Boumenad, Rahim Ouedraogo.

**▶ [Jouer contre nos IA](https://mathisborie.github.io/Gardner_Minichess_RL/)** (dans le navigateur, rien à installer) ·
**[Rapport (PDF)](rapport/rapport.pdf)**

[![Jouer contre nos IA](docs/capture.png)](https://mathisborie.github.io/Gardner_Minichess_RL/)

Nous entraînons des agents PPO aux échecs de Gardner ([Pgx](https://github.com/sotetsuk/pgx), JAX) avec un budget
fixe de 8 M demi-coups, et nous comparons les adversaires d'entraînement. Les agents sont classés par un tournoi
Elo de 362 896 parties (aléatoire = 0, 5 graines par version).

| Version | Contre qui l'agent s'entraîne | Elo à 8 M |
|---|---|---|
| A | lui-même (self-play) | 551 ± 34 |
| B | lui-même, et 25 % du temps ses anciennes versions | **583 ± 23** |
| C | les autres membres d'une population de 4 | 244 ± 60 |
| C_STAB | population de 4 stabilisée | 519 ± 28 |
| PRINC_SP | lui-même et des aides qui cherchent ses faiblesses | 558 ± 10 |
| A + recherche (32 simulations) | — | **820 ± 57** |
| *Modèle AlphaZero de Pgx (référence)* | — | *558* |

Le self-play reste difficile à battre. Ce qui rapporte le plus, c'est la recherche au moment de jouer :
+245 Elo, sans réentraîner.

## Organisation du dépôt

Un dossier par partie du [rapport](rapport/rapport.tex) : chacun contient son code, ses résultats bruts et ses
figures intermédiaires. Ce qui sert à plusieurs parties est dans `outils/`.

| Dossier | Partie du rapport | Contenu |
|---|---|---|
| [`outils/`](outils/__init__.py) | §4 Protocole commun | boîte à outils partagée : réseau, jeu, adversaires, matchs, recherche MCTS, Elo, chemins, moteur d'entraînement (`ligue.py`) et de tournoi (`tournoi_elo.py`) |
| `notebooks/` | — | prise en main : JAX et Pgx, PPO pédagogique (autonomes, exécutables sur Kaggle) |
| `1_mini_etude/` | étude préliminaire | self-play / snapshots / population à budget égal (`mini_tournoi.py`) |
| `2_campagne_cpu/` | §9 et annexe | 28 variantes sur les CPU de Kaggle : pilote, bilan, rapport intermédiaire |
| `3_versions_gpu/` | §5 Quelle distribution d'adversaires ? | 9 versions × 5 graines sur GPU (Modal, Kaggle) |
| `4_tournoi_elo/` | §6 Tournoi et classement Elo | résultats bruts du tournoi, analyses, tableaux croisés |
| `5_mcts_au_jeu/` | §7 La recherche au moment de jouer | effet des réglages MCTS (n simulations, m coups) |
| `6_alphazero/` | §8 La recherche pendant l'entraînement | runs AlphaZero et comparaison avec PPO |
| `7_jouer/` | — | jouer en local contre nos agents, export des poids vers le site |
| `rapport/` | — | rapport LaTeX, figures et tableaux (`figures.py`) |
| `docs/` | — | le site GitHub Pages ([détails](7_jouer/export_web/LISEZMOI.md)) |

[`REORGANISATION.md`](REORGANISATION.md) donne la correspondance avec l'ancienne arborescence (`experiences/`).

## Reproduire

```bash
pip install -e ".[tout]"      # outils/ + jax, flax, optax, pgx 2.6.0, mctx, dm-haiku, reportlab, modal
```

Entraîner une version (ici B, graine 0, points de contrôle à 1, 2 et 4 M) :

```bash
python -m outils.ligue train --var B --budget 8e6 --graine 0 --points 1e6 2e6 4e6 --out runs/B_s0
python -m outils.ligue liste  # toutes les versions et variantes
```

Analyses, figures et rapport :

```bash
python 4_tournoi_elo/analyse_elo.py --fig 4_tournoi_elo/fig
python 5_mcts_au_jeu/analyse_mcts.py --fig 5_mcts_au_jeu/fig
python 6_alphazero/analyse_az.py --fig 6_alphazero/fig
python rapport/figures.py
```

Jouer en local, ou régénérer le site :

```bash
python 7_jouer/jouer.py
python 7_jouer/export_web/exporter.py && node 7_jouer/export_web/tests/test.mjs
```
