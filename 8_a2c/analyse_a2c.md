# A2C contre PPO (mêmes appariements, même budget, même réseau)

Elo sur l'échelle du tournoi principal (aléatoire = 0). PPO : tournoi principal. A2C : placement contre 16 agents PPO publiés + aléatoire + glouton, Elo de référence fixés (8_a2c/tournoi_a2c.py).

## Elo selon le budget (moyenne ± écart-type sur les graines)

| Version | méthode | graines | 1M | 2M | 4M | 8M |
|---|---|---|---|---|---|---|
| A | PPO | 5 | 264 ± 15 | 344 ± 24 | 459 ± 28 | 551 ± 31 |
| A | A2C | 3 | 167 ± 21 | 156 ± 9 | 175 ± 47 | 174 ± 37 |
| B | PPO | 5 | 271 ± 13 | 345 ± 8 | 444 ± 26 | 583 ± 21 |
| B | A2C | 3 | 167 ± 20 | 169 ± 3 | 161 ± 13 | 162 ± 18 |
| C_STAB | PPO | 5 | 147 ± 29 | 262 ± 8 | 373 ± 11 | 519 ± 25 |
| C_STAB | A2C | 3 | 174 ± 33 | 160 ± 24 | 177 ± 38 | 177 ± 41 |
| PRINC_SP | PPO | 5 | 254 ± 22 | 322 ± 18 | 401 ± 26 | 558 ± 9 |
| PRINC_SP | A2C | 2 | 111 ± 1 | 154 ± 8 | 165 ± 7 | 153 ± 8 |

Références : aléatoire 0, glouton 232, minimax2 612, Pgx seul 558.

## Chaque run A2C (Elo, IC 95 % du bootstrap, références fixées)

| Run | 1M | 2M | 4M | 8M |
|---|---|---|---|---|
| A_A2C s0 | 142 [129, 155] | 144 [128, 160] | 114 [103, 129] | 129 [117, 140] |
| A_A2C s1 | 167 [152, 182] | 165 [151, 180] | 182 [168, 196] | 174 [159, 188] |
| A_A2C s3 | 192 [182, 204] | 160 [149, 174] | 229 [215, 242] | 219 [207, 234] |
| B_A2C s0 | 141 [129, 154] | 171 [159, 184] | 150 [137, 161] | 170 [156, 183] |
| B_A2C s3 | 171 [159, 184] | 172 [161, 184] | 180 [169, 192] | 179 [169, 190] |
| B_A2C s4 | 188 [177, 200] | 165 [152, 178] | 154 [142, 165] | 138 [126, 148] |
| C_STAB_A2C s0 | 128 [115, 145] | 182 [167, 194] | 152 [137, 165] | 140 [125, 157] |
| C_STAB_A2C s1 | 203 [193, 216] | 172 [159, 184] | 147 [134, 158] | 157 [147, 169] |
| C_STAB_A2C s2 | 189 [175, 199] | 126 [112, 142] | 231 [218, 244] | 234 [222, 248] |
| PRINC_SP_A2C s1 | 110 [95, 124] | 146 [136, 159] | 158 [146, 169] | 145 [132, 156] |
| PRINC_SP_A2C s3 | 111 [97, 125] | 163 [150, 176] | 172 [160, 184] | 161 [148, 174] |

## Entropie de la politique (moyenne des apprenants) et parties décisives

| Run | entropie à 0,5 M | à 2 M | à 8 M | décisives / finies, dernière itération |
|---|---|---|---|---|
| A_A2C_s0 | 0.00 | 0.00 | 0.00 | 0 / 512 |
| A_A2C_s1 | 0.00 | 0.00 | 0.00 | 1206 / 1206 |
| A_A2C_s3 | 0.00 | 0.00 | 0.00 | 0 / 471 |
| B_A2C_s0 | 0.00 | 0.00 | 0.00 | 860 / 860 |
| B_A2C_s3 | 0.01 | 0.00 | 0.00 | 0 / 430 |
| B_A2C_s4 | 0.00 | 0.00 | 0.00 | 9 / 301 |
| C_STAB_A2C_s0 | 0.23 | 0.00 | 0.00 | 400 / 400 |
| C_STAB_A2C_s1 | 0.17 | 0.00 | 0.00 | 0 / 454 |
| C_STAB_A2C_s2 | 0.67 | 0.00 | 0.00 | 0 / 412 |
| PRINC_SP_A2C_s1 | 1.43 | 0.00 | 0.00 | 675 / 675 |
| PRINC_SP_A2C_s3 | 1.46 | 0.04 | 0.00 | 0 / 420 |
