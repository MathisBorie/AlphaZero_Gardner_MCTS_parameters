"""Place sur l'échelle commune (elo_fusion.json) les runs AlphaZero du croisement des mini-lots :
A_AZ_MB et C_STAB_SM_AZ (classés dans le tournoi elo_az2.json) et C_AZ, C_MB_AZ (placement rapide, placement_caz.json).

  - elo_az2 et elo_fusion ont 294 joueurs communs : on passe de l'un à l'autre par la droite ajustée sur ces joueurs ;
  - C_AZ et C_MB_AZ : chaque joueur a disputé des parties contre des adversaires déjà classés ; on fixe les notes des
    adversaires (échelle commune) et on cherche la note du joueur qui rend ses résultats les plus vraisemblables.

    python experiences/placer_az_mb.py      # écrit runs_kaggle/tournoi/elo_az_mb.json
"""
import json
import os

import numpy as np

T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_kaggle", "tournoi")
F = json.load(open(os.path.join(T, "elo_fusion.json")))
F = dict(zip(F["noms"], F["elo"]))
A2 = json.load(open(os.path.join(T, "elo_az2.json")))
A2 = dict(zip(A2["noms"], A2["elo"]))
com = [n for n in A2 if n in F]
pente, orig = np.polyfit([A2[n] for n in com], [F[n] for n in com], 1)
resid = np.array([F[n] - (pente * A2[n] + orig) for n in com])
out = {n: pente * A2[n] + orig for n in A2 if n not in F}
print(f"elo_az2 -> fusion : pente {pente:.3f}, écart résiduel {resid.std():.1f} Elo sur {len(com)} joueurs communs")

P = json.load(open(os.path.join(T, "placement_caz.json")))
note = {**F, **out}
par = {}
for j, adv, v, nu, d in P["resultats"]:
    par.setdefault(j, []).append((note[adv], v + nu / 2, v + nu + d))
for j, L in par.items():
    R = np.array([r for r, _, _ in L]); s = np.array([x for _, x, _ in L]); n = np.array([x for _, _, x in L])
    x = 500.0
    for _ in range(200):                               # Newton sur la log-vraisemblance (Bradley-Terry, nulle = ½)
        p = 1 / (1 + 10 ** (-(x - R) / 400))
        k = np.log(10) / 400
        g = k * (s - n * p).sum()
        h = -k * k * (n * p * (1 - p)).sum()
        x -= g / h
        if abs(g / h) < 1e-6:
            break
    out[j] = x
json.dump(out, open(os.path.join(T, "elo_az_mb.json"), "w"), indent=0)
print(len(out), "joueurs placés")
