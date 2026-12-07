# Jouer contre nos agents (Gardner 5×5)

Échiquier dans le navigateur, servi en local par `jouer.py`. Rien n'est envoyé sur internet
(sauf, si tu choisis l'adversaire « Pgx », le téléchargement unique de son modèle par pgx).

## Installation (une fois)

```bash
pip install "jax[cpu]" flax pgx==2.6.0
```

Facultatif, pour jouer aussi contre le modèle AlphaZero de Pgx :

```bash
pip install dm-haiku
```

## Lancer

```bash
cd experiences/jouer
python jouer.py
```

Le navigateur s'ouvre sur http://localhost:8000 (sinon, ouvre l'adresse à la main).

## Les agents

`agents/catalogue.json` : la meilleure graine à 8M de chaque version (Elo du tournoi), plus B s2 à 1M, 2M et 4M
pour avoir une échelle de difficulté. Poids en float16 (≈ 2 Mo par agent).

« Style de l'IA » : température du tirage. 0,5 = comme au tournoi ; 0 = toujours son coup préféré.
Le panneau de droite montre l'évaluation de la position par le réseau et ses 5 coups préférés.
