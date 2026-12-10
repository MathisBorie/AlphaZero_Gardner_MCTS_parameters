# 8_a2c : un deuxième algorithme sans recherche, A2C

PPO (parties 3 à 5) et AlphaZero (partie 6) ne suffisent pas à dire si nos conclusions tiennent à PPO ou au problème.
On ajoute donc **A2C** (Advantage Actor-Critic synchrone, Mnih et al. 2016), un gradient de politique sans recherche,
entraîné avec **exactement le même protocole** que les versions PPO : même réseau (32 canaux × 2 blocs), même budget
(8 M demi-coups), mêmes appariements, mêmes points de contrôle (1/2/4/8 M), même exploiteur (2 M, PPO), mêmes ancres.

## Ce qui change par rapport à PPO (outils/ligue.py)

| | PPO (`perte_ppo`) | A2C (`perte_a2c`) |
|---|---|---|
| perte de politique | `−min(r·Â, clip(r, 1 ± 0,2)·Â)`, `r = π/π_ancien` | `−log π(a|s)·Â` |
| passes sur l'échantillon | `CFG["epoques"]` = 4 | `EPOQUES_A2C` = 1 |
| rollout, GAE par siège (γ = 1, λ = 0,95), normalisation des avantages, valeur (coef 0,5), entropie (0,01), Adam 3e-4, clip du gradient 0,5, mini-lots | identiques | identiques |

Chaque transition n'est vue qu'une fois ; les mini-lots d'une même itération sont pris sur le même échantillon, donc
légèrement hors politique après le premier, sans correction (c'est le prix de garder la même taille de mini-lot que PPO).
La KL journalisée (`kl`) mesure cet écart à la politique qui a joué ; elle n'entre pas dans la perte.

Variantes (mêmes appariements que la version PPO du même nom, comme `*_AZ`) :

| variante | appariements |
|---|---|
| `A_A2C` | self-play |
| `B_A2C` | self-play + 25 % contre 16 anciennes versions |
| `C_STAB_A2C` | population de 4 stabilisée (mini-lots 512, PBT, appariement adaptatif, moyenne douce) |
| `PRINC_SP_A2C` | 1 principal + 3 aides-exploiteurs, self-play |

```
python -m outils.ligue train --var A_A2C --budget 8e6 --graine 0 --out runs/A_A2C_b8M_s0_gpu --points 1e6 2e6 4e6 8e6
```

## Lancer la campagne sur Kaggle

`a2c_kaggle.ipynb` : 4 variantes × 5 graines, deux runs en parallèle sur GPU T4 x2, puis `resultats_a2c.zip`
(journaux, ancres, exploiteurs) et `poids_a2c.zip` (poids à 1/2/4/8 M). Le notebook récupère le code au commit
7899dad de `refacto/arborescence` et y applique le patch A2C qu'il contient, il marche donc même si cette branche
n'est pas encore poussée.

## Après la campagne

Décompresser les deux zips dans `8_a2c/resultats/` (dossiers `<VAR>_b8M_s<g>_gpu`, même format que
`3_versions_gpu/resultats/modal/`). `liste_reseaux` de `outils/tournoi_elo.py` prend tout dossier `*_b8M_s*_gpu` du
dossier qu'on lui donne (seuls les `_AZ_` sont exclus) : il suffira de lui passer aussi `8_a2c/resultats/` pour placer
les agents A2C sur la même échelle Elo que les agents PPO.
