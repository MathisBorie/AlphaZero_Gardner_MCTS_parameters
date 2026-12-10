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

## Résultats (11 runs sur 20, première campagne Kaggle)

Tableaux complets : `analyse_a2c.md` ; figures : `fig/a2c_elo_budget.png`, `fig/a2c_entropie_glouton.png` ;
classement : `resultats/elo_a2c.json` (`PYTHONPATH=. python3 8_a2c/analyse_a2c.py --runs <runs> --elo 8_a2c/resultats/elo_a2c.json --md 8_a2c/analyse_a2c.md --fig 8_a2c/fig`).

* **A2C plafonne sous le glouton.** À 8 M, les représentants A2C valent 129 à 234 Elo (moyenne par version 153 à 177),
  contre 519 à 583 pour PPO avec les mêmes appariements, et 232 pour le glouton. A2C ne progresse plus après 1 M :
  à 1 M il vaut déjà 111 à 174 Elo, au niveau de PPO à 1 M pour C_STAB seulement.
* **Cause : effondrement de la politique.** Avec le coefficient d'entropie de PPO (0,01), l'entropie A2C tombe à 0 avant
  0,5 M coups en self-play (A, B), avant 2 M en population (C_STAB, PRINC_SP retardent un peu l'effondrement). La politique
  devient déterministe : en self-play, les 512 parties en cours sont identiques (toutes décisives, ou toutes nulles),
  la GAE n'apporte plus de signal et l'apprentissage s'arrête. PPO garde une entropie de 0,3 à 0,5 jusqu'à 8 M :
  l'écrêtage du ratio borne chaque mise à jour (KL ≈ 0,02 par itération, contre 0,1 à 0,4 pour A2C juste avant l'effondrement).
* **Les appariements ne sauvent pas A2C.** Les variantes de ligue (anciennes versions, population, aides-exploiteurs),
  qui séparent les versions PPO, ne séparent plus rien avec A2C : toutes finissent entre 153 et 177 Elo en moyenne.
  La stabilité de l'algorithme d'apprentissage passe avant le choix des adversaires.
* Essais courts sur CPU (A_A2C, 0,65 M) : un seul pas de gradient par itération ou un lr de 3e-5 retardent l'effondrement
  sans l'empêcher ; un coefficient d'entropie de 0,05 l'empêchait sur ces 0,65 M.
* **Sur GPU, l'entropie 0,05 retarde l'effondrement sans l'empêcher** (`*_A2C_ENT`, 4 versions × 5 graines) :
  entropie encore ≈ 1 à 2 M, mais 0 à 8 M dans 19 runs sur 20 ; contre le glouton 13 à 29 % (PPO 82 à 87 %) ;
  l'exploiteur bat tous les agents A2C, réglés ou non, à 100 % (PPO : 80 à 92 %). Voir le tableau « Ancres » de `analyse_a2c.md`.

## Ce qui diffère de la comparaison PPO

* Entraînement et mesures contre les ancres : identiques (même commande `outils.ligue`, mêmes réglages).
* Tournoi : le tournoi principal (266 joueurs) n'est pas rejoué. Les A2C sont placés contre 18 références à Elo fixé
  (16 agents PPO publiés, en float16, + aléatoire + glouton), avec les mêmes règles de partie et le même modèle
  Bradley-Terry ; 21 376 parties. Les IC ignorent l'incertitude (≈ ±15) des Elo de référence.
  Version strictement identique : `complement_modal.sh` (tournoi_complement sur Modal, volume `gardner-runs`).
