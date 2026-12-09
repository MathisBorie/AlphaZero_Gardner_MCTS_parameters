"""Matrice « qui bat qui » : tournoi 6M/12M (ligue-039) complété par C_STAB, PRINC, PRINCN (ligue-049 à 052)."""
import glob, json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from outils.chemins import CAMPAGNE_CPU, tache

SOURCES = ["ligue-039/TOURNOI_6_12", "ligue-049/TOURNOI2_C_STAB", "ligue-051/TOURNOI2_PRINC",
           "ligue-052/TOURNOI2_PRINCN", "ligue-050/TOURNOI2_NOUVEAUX"]
c = {}
for s in SOURCES:
    f = os.path.join(tache(s), "ancres.json")
    if os.path.exists(f):
        for k, r in json.load(open(f))["croise"].items():
            a, b = k.split("|")
            if f"{b}|{a}" not in c:
                c.setdefault(k, r)
noms = sorted({x for k in c for x in k.split("|")})
lab = {n: n.replace("_s0", "").replace("_b", " ") for n in noms}
n = len(noms); V = np.full((n, n), np.nan); D = V.copy(); N = V.copy()
for k, r in c.items():
    a, b = k.split("|"); i, j = noms.index(a), noms.index(b)
    V[i, j], D[i, j], N[i, j] = r["victoires"], r["defaites"], r["nulles"]
    V[j, i], D[j, i], N[j, i] = r["defaites"], r["victoires"], r["nulles"]
score = np.nanmean(V + N / 2, axis=1)
o = np.argsort(-score)
V, D, N, score = V[o][:, o], D[o][:, o], N[o][:, o], score[o]
labs = [lab[noms[i]] for i in o]
cmap = LinearSegmentedColormap.from_list("d", ["#f47230", "#ececec", "#257de0"])
fig, ax = plt.subplots(figsize=(12, 10), dpi=150)
im = ax.imshow((V - D) * 100, cmap=cmap, vmin=-80, vmax=80)
for i in range(n):
    for j in range(n):
        if i == j:
            ax.text(j, i, "—", ha="center", va="center", color="#888"); continue
        if np.isnan(V[i, j]):
            continue
        ax.text(j, i - 0.14, f"{V[i, j] * 100:.0f}", ha="center", va="center", fontsize=9, weight="bold", color="#222")
        ax.text(j, i + 0.24, f"n {N[i, j] * 100:.0f}", ha="center", va="center", fontsize=6, color="#444")
ax.set_xticks(range(n), labs, rotation=40, ha="right")
ax.set_yticks(range(n), [f"{l}  ({s * 100:.0f})" for l, s in zip(labs, score)])
ax.set_xlabel("adversaire"); ax.set_ylabel("agent  (score moyen %)")
ax.set_title("Qui bat qui : % de victoires de la ligne contre la colonne (256 parties ; n = % de nulles)\n"
             "couleur = victoires − défaites", fontsize=11)
ax.tick_params(length=0); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label("victoires − défaites (pts)"); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(CAMPAGNE_CPU, "rapport_intermediaire", "fig", "tournoi_6_12.png"))
if __name__ == "__main__":
    print(f"{len(c)} paires, {n} agents")
    for l, s in zip(labs, score):
        print(f"  {l:14s} {s * 100:5.1f}")
    print(" " * 14 + "".join(f"{l[:9]:>10s}" for l in labs))
    for i in range(n):
        print(f"{labs[i]:14s}" + "".join("         —" if i == j else f"{V[i, j] * 100:10.0f}" for j in range(n)))
