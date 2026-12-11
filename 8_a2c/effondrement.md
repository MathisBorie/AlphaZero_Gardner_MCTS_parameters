# Pourquoi A2C échoue : la politique s'effondre

Figures : `fig/effondrement_dynamique.png` (journaux), `fig/effondrement_politique.png` (réseaux).

**Le mécanisme, en quatre temps** (chiffres dans les sections 1 à 4) :

1. **Des pas trop grands.** A2C et PPO utilisent les mêmes avantages GAE normalisés (variance 1 à chaque mini-lot) et le
   même Adam : la taille du gradient de politique ne dépend donc pas de la qualité du signal. PPO borne chaque mise à jour
   par l'écrêtage du ratio π/π_ancien dans [0,8 ; 1,2] : la KL entre la politique qui a joué et la politique mise à jour
   reste bornée pendant tout l'entraînement (médiane ≈ 0,02 par itération ; 0,01 à 0,1 selon la version). A2C n'a pas cette borne : juste avant l'effondrement, sa KL
   monte à 0,1–1,4 par itération (pic médian 0,63 avant 2 M, 20 fois PPO).
2. **Une boucle qui s'auto-renforce.** Chaque pas augmente la probabilité des coups joués qui ont eu un avantage positif.
   En self-play, les deux camps sont le même réseau : quand la politique se resserre, les parties se ressemblent, les
   mêmes coups reviennent avec le même signe d'avantage, et le pas suivant les renforce encore. L'entropie d'A2C passe de
   2,0 à 0,02 en 0,5 M demi-coups (≈ 30 itérations).
3. **Un état absorbant.** Pour une politique softmax, ∇ log π(a|s) = e_a − π(·|s) : quand le coup joué a π(a|s) ≈ 1
   (c'est toujours lui qui est tiré), ce gradient est nul. Le gradient du bonus d'entropie, −π (log π + H), s'annule lui
   aussi quand π devient un Dirac. Une fois déterministe, la politique ne reçoit donc plus aucune force qui la ramène :
   ni le terme de politique ni l'entropie ne peuvent la faire ressortir. Sur 13 runs sur 40, l'entropie et la KL sont
   exactement 0 sur les 50 dernières itérations.
4. **Plus d'exploration, plus de signal.** Une politique déterministe joue toujours la même partie : 1 partie distincte
   sur 256 en self-play à température 1 pour tous les A2C testés, contre 232 à 247 pour PPO. Le critique apprend cette
   partie par cœur, les avantages ne portent plus d'information, et l'agent ne voit jamais les positions où il est
   faible : l'exploiteur le bat à 100 %. Le niveau se fige là où l'effondrement l'a surpris (≈ 65 Elo, à peine plus que
   l'aléatoire).

**Pourquoi le bonus d'entropie 0,05 ne fait que retarder.** Le terme de politique garde une taille fixe (avantages
normalisés) alors que le gradient de l'entropie diminue à mesure que la politique se resserre (point 3). Un coefficient
plus grand tient plus longtemps (entropie ≈ 1,2 à 2 M), mais dès qu'une suite de grands pas fait passer la politique
sous un certain seuil, le terme d'entropie ne compense plus : effondrement médian vers 2,5 M, 19 runs sur 20.
**Pourquoi PPO n'a pas ce problème** : avec des pas bornés, la politique se resserre lentement (36 % des positions à
max π > 0,99 à 8 M, contre 99 % pour A2C), garde une entropie ≈ 0,4, continue d'explorer et continue de progresser.

## 1. Dynamique de l'entraînement (journaux)

Médiane sur les runs (5 graines × 4 versions par groupe ; PPO : runs Modal).

| Groupe | entropie 0,25 M | 0,5 M | 1 M | 2 M | 8 M | KL médiane 0–1 M | KL max 0–2 M | coups où l'entropie < 0,05 |
|---|---|---|---|---|---|---|---|---|
| PPO | 1.70 | 1.27 | 0.77 | 0.49 | 0.38 | 0.016 | 0.03 | 0/15 runs, médiane nan M |
| A2C | 0.96 | 0.02 | 0.00 | 0.00 | 0.00 | 0.007 | 0.63 | 20/20 runs, médiane 0.46 M |
| A2C entropie 0,05 | 1.92 | 1.72 | 1.48 | 1.23 | 0.00 | 0.005 | 0.30 | 19/20 runs, médiane 2.54 M |

Sur les 50 dernières itérations, l'entropie et la KL sont **exactement 0** pour 13 runs A2C sur 40 : plus aucune mise à jour ne change la politique.

## 2. La politique devient déterministe (mesure directe sur les réseaux)

2048 positions tirées de parties aléatoires ; politique à température 1 (celle de l'entraînement), réseau représentant de chaque run.

| Groupe | budget | n | max π moyen | positions où max π > 0,99 | entropie moyenne (nats) |
|---|---|---|---|---|---|
| PPO | 1M | 1 | 0.798 | 24% | 0.57 |
| PPO | 2M | 1 | 0.842 | 32% | 0.42 |
| PPO | 4M | 1 | 0.864 | 37% | 0.36 |
| PPO | 8M | 13 | 0.856 | 36% | 0.39 |
| A2C | 1M | 20 | 0.997 | 98% | 0.01 |
| A2C | 2M | 20 | 0.999 | 99% | 0.00 |
| A2C | 4M | 20 | 0.999 | 99% | 0.00 |
| A2C | 8M | 20 | 0.999 | 99% | 0.00 |
| A2C entropie 0,05 | 1M | 20 | 0.772 | 44% | 0.65 |
| A2C entropie 0,05 | 2M | 20 | 0.826 | 53% | 0.49 |
| A2C entropie 0,05 | 4M | 20 | 0.954 | 87% | 0.13 |
| A2C entropie 0,05 | 8M | 20 | 0.987 | 95% | 0.03 |

PPO : agents publiés (`7_jouer/agents/`), surtout à 8 M (B_s2 seul à 1, 2, 4 M).

## 3. Après l'effondrement : plus de diversité, plus d'apprentissage

| Run | ‖θ(8 M) − θ(4 M)‖ / ‖θ(4 M)‖ | parties distinctes sur 256 en self-play (T = 1) |
|---|---|---|
| A_A2C_ENT_s0 | 0.0000 | 1 |
| A_A2C_ENT_s1 | 0.1229 | 1 |
| A_A2C_s0 | 0.0000 | 1 |
| A_A2C_s1 | 0.0031 | 1 |
| B_A2C_ENT_s0 | 0.1452 | 1 |
| B_A2C_ENT_s1 | 0.2347 | 1 |
| B_A2C_s0 | 0.1518 | 1 |
| B_A2C_s1 | 0.0593 | 1 |
| PPO A_s0@8M | (poids intermédiaires non publiés) | 247 |
| PPO B_s2@8M | (poids intermédiaires non publiés) | 232 |

Poids en float16 pour les runs de la 3e campagne : un écart nul signifie moins de ~1e-3 en relatif.

## 4. Conséquence sur le classement (elo_final.json)

| Groupe | Elo moyen 1 M | 2 M | 4 M | 8 M |
|---|---|---|---|---|
| PPO (A, B, C_STAB, PRINC_SP) | 258 | 315 | 390 | 485 |
| A2C (A, B, C_STAB, PRINC_SP) | 75 | 74 | 64 | 65 |
| A2C entropie 0,05 (A, B, C_STAB, PRINC_SP) | 127 | 127 | 118 | 97 |

Références : aléatoire 0, glouton 247, Pgx seul 471.

