# Échecs de Gardner 5×5 : contre qui entraîner l'agent ?

Projet du cours INF8250AE (apprentissage par renforcement, Polytechnique Montréal).
Mathis Borie, Thomas Chanu, Zakariya Boumenad, Rahim Ouedraogo.

**▶ [Jouer contre nos IA](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)** (dans le navigateur, rien à installer) ·
**[Rapport (PDF)](rapport/rapport.pdf)**

[![Jouer contre nos IA](docs/capture.png)](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)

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

## Reproduire

```bash
pip install pgx jax flax optax mctx dm-haiku matplotlib
```

```bash
python experiences/ligue.py train --var B --budget 8e6 --graine 0 --points 1e6 2e6 4e6 --out runs/B_s0
```

```bash
python rapport/figures.py
```

| Dossier | Contenu |
|---|---|
| `experiences/ligue.py` | entraînement de toutes les versions (`--var A`, `B`, `C_STAB`…) |
| `experiences/tournoi_elo.py` | tournoi et classement Elo |
| `experiences/runs_kaggle/` | journaux d'entraînement et résultats bruts des tournois |
| `rapport/` | rapport LaTeX, figures et tableaux |
| `docs/` | le site ([détails](experiences/web/LISEZMOI.md)) |
| `experiences/jouer/` | même chose en local, en Python |
