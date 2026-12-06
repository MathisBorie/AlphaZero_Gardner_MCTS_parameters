"""Matrice « qui bat qui » du tournoi 6M/12M (noyau ligue-039)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

d = json.load(open("../runs_kaggle/ligue-039/TOURNOI_6_12/ancres.json"))
c = d["croise"]
noms = ["A_b6M_s0","A_b12M_s0","B_b6M_s0","B_b12M_s0","C_MB_b6M_s0","C_MB_b12M_s0","C_ADAPT_b6M_s0","C_ADAPT_b12M_s0"]
lab = [n.replace("_s0","").replace("_b"," ") for n in noms]
n = len(noms); V = np.full((n,n), np.nan); D = np.full((n,n), np.nan); N = np.full((n,n), np.nan)
for k, r in c.items():
    a, b = k.split("|"); i, j = noms.index(a), noms.index(b)
    V[i,j], D[i,j], N[i,j] = r["victoires"], r["defaites"], r["nulles"]
    V[j,i], D[j,i], N[j,i] = r["defaites"], r["victoires"], r["nulles"]
score = np.nanmean(V + N/2, axis=1)
ordre = np.argsort(-score)
V, D, N = V[ordre][:,ordre], D[ordre][:,ordre], N[ordre][:,ordre]
lab = [lab[i] for i in ordre]; score = score[ordre]
net = V - D
cmap = LinearSegmentedColormap.from_list("d", ["#f47230", "#ececec", "#257de0"])
fig, ax = plt.subplots(figsize=(9, 7.2), dpi=150)
im = ax.imshow(net*100, cmap=cmap, vmin=-80, vmax=80)
for i in range(n):
    for j in range(n):
        if i == j: ax.text(j, i, "—", ha="center", va="center", color="#888"); continue
        ax.text(j, i-0.12, f"{V[i,j]*100:.0f} %", ha="center", va="center", fontsize=10, weight="bold", color="#222")
        ax.text(j, i+0.22, f"nulles {N[i,j]*100:.0f}", ha="center", va="center", fontsize=7, color="#444")
ax.set_xticks(range(n), lab, rotation=35, ha="right"); ax.set_yticks(range(n), [f"{l}  ({s*100:.0f})" for l, s in zip(lab, score)])
ax.set_xlabel("adversaire"); ax.set_ylabel("agent  (score moyen %)")
ax.set_title("Qui bat qui : victoires de la ligne contre la colonne (256 parties)\ncouleur = victoires − défaites", fontsize=11)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.set_label("victoires − défaites (pts)"); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig("rapport/fig/tournoi_6_12.png")
print("classement (score = V + N/2, moyenne sur les 7 adversaires):")
for l, s in zip(lab, score): print(f"  {l:14s} {s*100:5.1f}")
print("\nmatrice victoires % (ligne bat colonne):")
print(" "*15 + "".join(f"{l[:10]:>11s}" for l in lab))
for i in range(n): print(f"{lab[i]:15s}" + "".join("          —" if i==j else f"{V[i,j]*100:11.0f}" for j in range(n)))
