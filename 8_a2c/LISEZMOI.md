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

## Résultats (40 runs : 4 versions × 5 graines, A2C et A2C entropie 0,05)

Classement de référence : **`resultats/elo_final.json`**, tournoi complet sur Modal (`tournoi_complement`, phase
« fini+complement », 634 joueurs) : les A2C y jouent contre tous les joueurs, PPO compris, avec le même moteur et les
mêmes règles que PPO. Tableaux : `analyse_a2c.md` ; figures : `fig/a2c_elo_budget.png`, `fig/a2c_entropie_glouton.png` ;
journaux et mesures des runs : `resultats/runs/`.
(`PYTHONPATH=. python3 8_a2c/analyse_a2c.py --runs <runs> --elo 8_a2c/resultats/elo_final.json --ppo 8_a2c/resultats/elo_final.json --md 8_a2c/analyse_a2c.md --fig 8_a2c/fig`)

Elo moyen à 8 M (5 graines), tournoi complet :

| Version | PPO | A2C | A2C entropie 0,05 |
|---|---|---|---|
| A | 482 ± 22 | 69 ± 23 | 84 ± 14 |
| B | 510 ± 19 | 55 ± 30 | 82 ± 20 |
| C_STAB | 456 ± 23 | 68 ± 46 | 90 ± 18 |
| PRINC_SP | 494 ± 6 | 67 ± 36 | 131 ± 37 |

Références (même tournoi) : aléatoire 0, glouton 247, Pgx seul 471, minimax2 577, Pgx + MCTS 8 674.

* **A2C reste à peine au-dessus de l'aléatoire.** Les 40 représentants A2C à 8 M sont tous sous le glouton
  (−2 à 141 Elo pour A2C, 60 à 200 avec l'entropie 0,05 ; meilleur point, tous budgets : 203). PPO avec les mêmes
  appariements : 456 à 510 en moyenne. A2C ne progresse plus après 1 M, PPO gagne 200 à 265 Elo entre 1 et 8 M.
* **Cause : effondrement de la politique** (démonstration détaillée : `effondrement.md`, `effondrement.py`). Avec le coefficient d'entropie de PPO (0,01), l'entropie A2C tombe à 0 avant
  0,5 M coups en self-play (A, B), avant 2 M en population (C_STAB, PRINC_SP). La politique devient déterministe :
  en self-play, les 512 parties en cours sont identiques (toutes décisives, ou toutes nulles), la GAE n'apporte plus
  de signal et l'apprentissage s'arrête. PPO garde une entropie de 0,3 à 0,5 jusqu'à 8 M : l'écrêtage du ratio borne
  chaque mise à jour (KL ≈ 0,02 par itération, contre 0,1 à 0,4 pour A2C juste avant l'effondrement).
* **Régler l'entropie ne suffit pas.** Avec un coefficient de 0,05, l'entropie reste ≈ 1 jusqu'à 2 M puis retombe à 0
  à 8 M dans 19 runs sur 20 ; gain de +15 à +64 Elo à 8 M, sans approcher le glouton. PRINC_SP (aides-exploiteurs)
  en profite le plus.
* **Exploitabilité.** L'exploiteur PPO de 2 M bat tous les agents A2C, réglés ou non, à 100 % ; contre PPO il fait 80 à 92 %.
* **Les appariements ne sauvent pas A2C** : les variantes de ligue qui séparent les versions PPO ne changent presque
  rien avec A2C. La stabilité de l'algorithme d'apprentissage passe avant le choix des adversaires.
* Essais courts sur CPU (A_A2C, 0,65 M) : un seul pas de gradient par itération ou un lr de 3e-5 retardent aussi
  l'effondrement sans l'empêcher.

## Placement à références fixées contre tournoi complet

Avant le tournoi complet, `tournoi_a2c.py` avait placé les A2C contre 18 références à Elo fixé (16 agents PPO publiés,
aléatoire, glouton ; `resultats/elo_a2c_placement.json`). Il les surestimait d'environ 76 Elo (écart moyen sur les
160 joueurs A2C, corrélation 0,68 seulement) : 160 contre 69 pour A_A2C à 8 M, par exemple. Raison : les parties ne
sont pas transitives. Contre les PPO, les A2C font beaucoup de nulles (29 %, score 0,16), ce qui les place vers
190 Elo ; contre l'aléatoire ils ne font que 0,65 (≈ 110 Elo). Le placement, dominé par les parties contre PPO
(41 384 sur 46 584), tirait donc les A2C vers le haut. Le tournoi complet, où les A2C rencontrent aussi beaucoup de
joueurs faibles, est cohérent avec leurs scores contre l'aléatoire ; c'est lui qu'il faut citer. La conclusion
(A2C sous le glouton, très loin de PPO) est la même dans les deux.

## Ce qui diffère de la comparaison PPO

* Entraînement et mesures contre les ancres : identiques (même commande `outils.ligue`, mêmes réglages).
* Tournoi : même moteur (`outils/tournoi_elo.py`, `tournoi_complement`). Les poids A2C envoyés au tournoi sont le
  représentant seul de chaque point, en float16 (`poids_a2c_tournoi.zip`), comme les agents PPO publiés.
* Attention : `elo_final.json` n'est pas sur la même échelle que `4_tournoi_elo/resultats/elo.json` utilisé par le
  rapport actuel (voir ci-dessous).

## Points à régler avant de citer ces chiffres dans le rapport

* **Deux échelles Elo différentes.** `elo_final.json` est `elo_az2.json` + complément (les 344 joueurs d'`elo_az2` y
  sont, écart moyen −2 Elo), et non `4_tournoi_elo/resultats/elo.json` + complément. 81 joueurs d'`elo.json` n'y sont
  plus (les réseaux + MCTS M8x8, M16x8, M32x16, M32x8 et `pgx_mcts32`), remplacés par des joueurs +MCTS8. Sur les 185
  joueurs communs, l'échelle a bougé : PPO à 8 M −50 Elo en moyenne (jusqu'à −91), Pgx 558 → 471, minimax2 612 → 577,
  Pgx + MCTS 8 751 → 674, glouton 232 → 247. Les tableaux du rapport (tirés d'`elo.json`) et ceux-ci ne doivent pas
  être mélangés : il faut choisir un classement et refaire tous les tableaux avec lui (`elo_final.json` contient tout).
* **`placement_caz.json` fait double emploi.** Il place C_AZ et C_MB_AZ contre 25 ancres fixées sur l'échelle
  d'`elo_az2.json` (≈ 199 parties par joueur), mais ces 50 joueurs sont aussi dans `elo_final.json` avec un tournoi
  complet. Les deux sont cohérents (écart moyen −7 Elo, écart-type 31) ; mieux vaut citer `elo_final.json`.
* **Familles non documentées ici** : `*_NC` (A, B, C_STAB, PRINC_SP), `A_AZ_MB`, `C_AZ`, `C_MB_AZ`, `C_STAB_SM_AZ`
  sont dans `elo_final.json` mais pas dans cette branche. Les `*_NC` finissent très bas (22 à 106 Elo à 8 M) ; si ce
  sont des PPO sans écrêtage, ils confirment le diagnostic ci-dessus.
