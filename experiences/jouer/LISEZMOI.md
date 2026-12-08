# Jouer contre nos agents (Gardner 5×5)

Échiquier dans le navigateur, servi en local par `jouer.py`. Rien n'est envoyé sur internet
(sauf, si tu choisis l'adversaire « Pgx », le téléchargement unique de son modèle par pgx).

## Installation (une fois)

```bash
pip install "jax[cpu]" flax pgx==2.6.0 mctx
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

« Réflexion de l'IA » : recherche MCTS (Gumbel MuZero, `mctx`) avant chaque coup, comme dans le dernier tournoi.
n = simulations (positions regardées), m = coups candidats à la racine.

| Réflexion | A s0 | B s2 | C_STAB s3 | PRINC_SP s2 | Pgx |
|---|---|---|---|---|---|
| aucune (réseau seul) | 602 | 607 | 539 | 566 | 558 |
| n=8, m=8 | 665 | 649 | 585 | 607 | 751 |
| n=16, m=8 | 818 | 750 | 699 | 729 | — |
| n=32, m=16 | 853 | 799 | 756 | 755 | 840 |
| n=32, m=8 | **908** | 819 | 769 | 777 | — |

(Elo du tournoi, aléatoire = 0 ; Minimax 2 = 612. — : réglage non mesuré, mais jouable.) Avec réflexion, l'IA joue
le coup choisi par la recherche (déterministe) ; la température ne sert plus. Les autres agents du menu (PRINC, B à
1/2/4M…) acceptent aussi la réflexion, sans Elo mesuré. Sur CPU, 32 simulations prennent environ une seconde par coup
(le premier coup est plus long : compilation).

« Style de l'IA » (réseau seul uniquement) : température du tirage. 0,5 = comme au tournoi ; 0 = toujours son coup
préféré. Le panneau de droite montre l'évaluation de la position et les 5 coups préférés : intuition du réseau sans
réflexion, ou politique améliorée π′ et nombre de visites avec réflexion.
