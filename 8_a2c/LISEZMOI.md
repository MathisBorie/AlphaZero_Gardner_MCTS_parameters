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

Tableaux complets : `analyse_a2c.md` ; figures : `fig/a2c_elo_budget.png`, `fig/a2c_entropie_glouton.png` ;
classement : `resultats/elo_a2c.json` ; journaux et mesures des runs : `resultats/runs/`.
(`PYTHONPATH=. python3 8_a2c/analyse_a2c.py --runs <runs> --elo 8_a2c/resultats/elo_a2c.json --md 8_a2c/analyse_a2c.md --fig 8_a2c/fig`)

Elo moyen à 8 M (5 graines) :

| Version | PPO | A2C | A2C entropie 0,05 |
|---|---|---|---|
| A | 551 ± 31 | 160 ± 32 | 170 ± 27 |
| B | 583 ± 21 | 136 ± 31 | 148 ± 37 |
| C_STAB | 519 ± 25 | 147 ± 51 | 164 ± 42 |
| PRINC_SP | 558 ± 9 | 136 ± 17 | 202 ± 17 |

Références : aléatoire 0, glouton 232, Pgx seul 558, minimax2 612.

* **A2C plafonne sous le glouton.** À 8 M, les 20 représentants A2C valent 71 à 231 Elo, contre 519 à 583 en moyenne
  pour PPO avec les mêmes appariements. A2C ne progresse plus après 1 M (149 à 157 Elo de moyenne à 1 M, 136 à 160 à 8 M),
  alors que PPO double son Elo entre 1 et 8 M.
* **Cause : effondrement de la politique.** Avec le coefficient d'entropie de PPO (0,01), l'entropie A2C tombe à 0 avant
  0,5 M coups en self-play (A, B), avant 2 M en population (C_STAB, PRINC_SP). La politique devient déterministe :
  en self-play, les 512 parties en cours sont identiques (toutes décisives, ou toutes nulles), la GAE n'apporte plus
  de signal et l'apprentissage s'arrête. PPO garde une entropie de 0,3 à 0,5 jusqu'à 8 M : l'écrêtage du ratio borne
  chaque mise à jour (KL ≈ 0,02 par itération, contre 0,1 à 0,4 pour A2C juste avant l'effondrement).
* **Régler l'entropie ne suffit pas.** Avec un coefficient de 0,05, l'entropie reste ≈ 1 jusqu'à 2 M puis retombe à 0
  à 8 M dans 19 runs sur 20 ; le gain est faible (+10 à +66 Elo à 8 M) et aucune version ne dépasse le glouton en
  moyenne (meilleur point isolé : 328 Elo, B_A2C_ENT s4 à 4 M, retombé à 8 M). PRINC_SP (aides-exploiteurs) est la
  version qui en profite le plus.
* **Exploitabilité.** L'exploiteur PPO de 2 M bat tous les agents A2C, réglés ou non, à 100 % ; contre PPO il fait 80 à 92 %.
* **Les appariements ne sauvent pas A2C.** Les variantes de ligue qui séparent les versions PPO ne changent presque rien
  avec A2C : la stabilité de l'algorithme d'apprentissage passe avant le choix des adversaires.
* Essais courts sur CPU (A_A2C, 0,65 M) : un seul pas de gradient par itération ou un lr de 3e-5 retardent aussi
  l'effondrement sans l'empêcher.

## Ce qui diffère de la comparaison PPO

* Entraînement et mesures contre les ancres : identiques (même commande `outils.ligue`, mêmes réglages).
* Tournoi : le tournoi principal (266 joueurs) n'est pas rejoué. Les A2C sont placés contre 18 références à Elo fixé
  (16 agents PPO publiés, en float16, + aléatoire + glouton), avec les mêmes règles de partie et le même modèle
  Bradley-Terry ; 56 536 parties (sans parties A2C contre A2C pour les 29 derniers runs : inutiles avec des références fixées). Les IC ignorent l'incertitude (≈ ±15) des Elo de référence.
  Version strictement identique : `complement_modal.sh` (tournoi_complement sur Modal, volume `gardner-runs`), avec les
  poids allégés des 40 runs (représentant seul, float16, comme les agents PPO publiés).
