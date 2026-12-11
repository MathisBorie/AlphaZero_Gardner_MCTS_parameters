# AlphaZero sur le minichess de Gardner : effet du nombre de simulations MCTS

Projet du cours INF8250AE (Reinforcement Learning, Polytechnique Montréal).
Étude empirique d'AlphaZero sur le minichess de Gardner 5×5, avec l'environnement [Pgx](https://github.com/sotetsuk/pgx) (JAX).

## ▶ Jouer contre nos IA dans le navigateur

[![Jouer contre nos IA](docs/capture.png)](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)

**[mathisborie.github.io/Gardner_Chess_RL_Population_Study](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)**
: joue contre nos agents PPO, avec ou sans réflexion (recherche Gumbel MuZero, n simulations / m coups candidats),
ou contre le modèle AlphaZero de Pgx. Rien à installer : règles, réseaux et recherche tournent en JavaScript dans le
navigateur, vérifiés coup par coup contre pgx, jax et mctx (voir [`experiences/web`](experiences/web/LISEZMOI.md)).

## Contenu

- `notebooks/jax_gardner_intro.ipynb` : bases de JAX (`jnp`, `jit`, `vmap`, clés aléatoires) et parties aléatoires de Gardner avec Pgx, une par une puis en parallèle avec `vmap`.

## Lancer sur Kaggle

1. Importer le notebook dans Kaggle.
2. *Settings → Accelerator → GPU T4*.
3. Exécuter toutes les cellules (la première installe `pgx`).
