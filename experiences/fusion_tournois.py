"""Une seule échelle Elo : fusion des deux tournois, sans rejouer de parties.

Le second tournoi (resultats_avec_az.json) contient déjà toutes les parties du premier entre les 185 joueurs communs.
On y ajoute les parties du premier qui impliquent ses 81 joueurs propres (réseaux PPO + recherche, Pgx + 32 simulations),
puis on ajuste un seul modèle de Bradley-Terry (aléatoire = 0) et on refait le bootstrap paramétrique.

    python experiences/fusion_tournois.py     # écrit runs_kaggle/tournoi/elo_fusion.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tournoi_elo import agreger, bradley_terry, bootstrap  # noqa: E402

T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_kaggle", "tournoi")
a = json.load(open(os.path.join(T, "resultats.json")))
b = json.load(open(os.path.join(T, "resultats_avec_az.json")))
noms = list(b["noms"]) + [n for n in a["noms"] if n not in b["noms"]]
ix = {n: k for k, n in enumerate(noms)}
com = set(a["noms"]) & set(b["noms"])
res = [(ix[b["noms"][i]], ix[b["noms"][j]], v, nu, d) for i, j, v, nu, d in b["resultats"]]
res += [(ix[a["noms"][i]], ix[a["noms"][j]], v, nu, d) for i, j, v, nu, d in a["resultats"]
        if not (a["noms"][i] in com and a["noms"][j] in com)]
M, ref = len(noms), ix["aleatoire"]
S, n = agreger(res, M)
R = bradley_terry(S, n, ref)
lo, hi = bootstrap(res, M, ref, B=200)
json.dump(dict(noms=noms, elo=R.tolist(), bas=lo.tolist(), haut=hi.tolist(), parties=n.sum(1).tolist(),
               phase="fusion des deux tournois"), open(os.path.join(T, "elo_fusion.json"), "w"))
print(f"{M} joueurs, {int(n.sum() // 2)} parties")
