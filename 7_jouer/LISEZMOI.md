# Jouer contre nos agents (Gardner 5×5)

Échiquier dans le navigateur, servi en local par `jouer.py`. Rien n'est envoyé sur internet
(sauf, si tu choisis l'adversaire « Pgx », le téléchargement unique de son modèle par pgx).

## Installation (une fois)

Depuis la racine du dépôt :

```bash
pip install -e .          # paquet outils/ (réseau, recherche, agents) + jax, flax, pgx 2.6.0, mctx
```

Facultatif, pour jouer aussi contre le modèle AlphaZero de Pgx :

```bash
pip install dm-haiku
```

## Lancer

```bash
python 7_jouer/jouer.py
```

Le navigateur s'ouvre sur http://localhost:8000 (sinon, ouvre l'adresse à la main).

## Les agents

`agents/catalogue.json` : pour chaque version à 8M, les graines qui sont les meilleures pour au moins un réglage de réflexion (Elo du dernier tournoi), plus B s2 à 1M, 2M et 4M
pour avoir une échelle de difficulté. Poids en float16 (≈ 2 Mo par agent).

« Réflexion de l'IA » : recherche MCTS (Gumbel MuZero, `mctx`) avant chaque coup, comme dans le dernier tournoi.
n = simulations (positions regardées), m = coups candidats à la racine.

| Réflexion | A | B | C_STAB | PRINC_SP | Pgx |
|---|---|---|---|---|---|
| aucune (réseau seul) | 602 (s0) | 607 (s2) | 539 (s3) | 566 (s0) | 558 |
| n=8, m=8 | 665 (s0) | 651 (s1) | 633 (s2) | 669 (s0) | 751 |
| n=16, m=8 | 818 (s0) | 775 (s3) | 744 (s2) | 766 (s3) | — |
| n=32, m=16 | 853 (s0) | 831 (s1) | 770 (s2) | 820 (s0) | 840 |
| n=32, m=8 | **908** (s0) | 852 (s1) | 814 (s2) | 858 (s3) | — |

(Elo du tournoi, aléatoire = 0 ; Minimax 2 = 612.) Pour chaque réglage, le menu ne propose que les agents
dont l'Elo a été mesuré au tournoi, et pour chaque version sa meilleure graine avec ce réglage (entre parenthèses). Avec réflexion, l'IA joue
le coup choisi par la recherche (déterministe) ; la température ne sert plus. Sur CPU, 32 simulations prennent environ une seconde par coup
(le premier coup est plus long : compilation).

« Style de l'IA » (réseau seul uniquement) : température du tirage. 0,5 = comme au tournoi ; 0 = toujours son coup
préféré. Le panneau de droite montre l'évaluation de la position et les 5 coups préférés : intuition du réseau sans
réflexion, ou politique améliorée π′ et nombre de visites avec réflexion.
