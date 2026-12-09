"""Courbes de la mini-étude : python 1_mini_etude/courbes.py [eval.json] -> resultats/figures/*.png"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ICI, "resultats")
FIG = os.path.join(RUNS, "figures")
os.makedirs(FIG, exist_ok=True)

COULEURS = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c", "C24": "#9467bd"}
NOMS = {"A": "A self-play", "B": "B + snapshots", "C": "C population (6 M)", "C24": "C population (24 M)"}


def lire(run):
    chemin = os.path.join(RUNS, run, "journal.jsonl")
    if not os.path.exists(chemin):
        return None
    lignes = [json.loads(l) for l in open(chemin)]
    return [l for l in lignes if l["type"] == "eval"], [l for l in lignes if l["type"] == "iter"]


def lisser(y, k=15):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


runs = {r: lire(r) for r in COULEURS if os.path.exists(os.path.join(RUNS, r, "final.pkl"))}   # runs finis seulement

# 1. scores contre les ancres, en fonction des demi-coups vus PAR AGENT
for axe_x, suffixe in (("agent", "par_agent"), ("total", "total")):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, ancre in zip(axes, ("aleatoire", "glouton")):
        for r, (evals, iters) in runs.items():
            n = 1 if r in ("A", "B") else 4
            for a in sorted({e["agent"] for e in evals}):
                ev = [e for e in evals if e["agent"] == a]
                x = np.array([e["coups"] for e in ev]) / 1e6 / (n if axe_x == "agent" else 1)
                y = [e[ancre]["score"] for e in ev]
                ax.plot(x, y, "o-" if n == 1 else "-", ms=3, lw=2 if n == 1 else 1, alpha=1 if n == 1 else 0.6,
                        color=COULEURS[r], label=NOMS[r] if a == 0 else None)
        ax.axhline(0.5, color="grey", ls="--", lw=1)
        ax.set(title=f"Score contre {'l’aléatoire' if ancre == 'aleatoire' else 'le glouton'}",
               xlabel=f"millions de demi-coups {'joués par agent' if axe_x == 'agent' else 'simulés au total'}",
               ylim=(0, 1))
    axes[0].set_ylabel("score (nulle = ½)")
    axes[0].legend()
    fig.suptitle("Évaluation pendant l'entraînement (128 parties par point ; C : une ligne par membre)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"scores_{suffixe}.png"), dpi=130)
    plt.close(fig)

# 2. dynamique d'apprentissage : entropie, perte de valeur, KL, part de parties décisives
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for r, (evals, iters) in runs.items():
    x = np.array([i["coups"] for i in iters]) / 1e6
    nb = len(iters[0]["agents"])
    for a in range(nb):
        for ax, cle in zip((axes[0, 0], axes[0, 1], axes[1, 0]), ("entropie", "perte_val", "kl")):
            ax.plot(x, lisser([i["agents"][a][cle] for i in iters]), color=COULEURS[r], lw=1.5 if nb == 1 else 0.8,
                    alpha=1 if nb == 1 else 0.7, label=NOMS[r] if a == 0 else None)
    dec = [i["decisives"] / max(i["finies"], 1) for i in iters]
    axes[1, 1].plot(x, lisser(dec), color=COULEURS[r], label=NOMS[r])
axes[0, 0].set(title="Entropie de la politique", xlabel="M demi-coups simulés au total")
axes[0, 1].set(title="Perte de valeur", xlabel="M demi-coups simulés au total")
axes[1, 0].set(title="KL approchée par mise à jour", xlabel="M demi-coups simulés au total", yscale="log")
axes[1, 1].set(title="Part de parties décisives pendant l'entraînement", xlabel="M demi-coups simulés au total",
               ylim=(0, 1))
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "dynamique.png"), dpi=130)
plt.close(fig)

# 3. tournoi croisé + ancres (matrice des scores)
fichier = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "eval.json")
if os.path.exists(fichier):
    ev = json.load(open(fichier))
    agents = list(ev["ancres"])
    ancres = list(next(iter(ev["ancres"].values())))
    lignes = agents
    colonnes = agents + ancres
    M = np.full((len(lignes), len(colonnes)), np.nan)
    for i, a in enumerate(agents):
        for j, b in enumerate(agents):
            if f"{a}|{b}" in ev["croise"]:
                M[i, j] = ev["croise"][f"{a}|{b}"]["score"]
            elif f"{b}|{a}" in ev["croise"]:
                M[i, j] = 1 - ev["croise"][f"{b}|{a}"]["score"]
        for j, b in enumerate(ancres):
            M[i, len(agents) + j] = ev["ancres"][a][b]["score"]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(colonnes), 1.0 + 0.5 * len(lignes)))
    im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j] - 0.5) > 0.3 else "black")
    ax.axvline(len(agents) - 0.5, color="black", lw=2)
    ax.set_xticks(range(len(colonnes)), colonnes, rotation=45, ha="right")
    ax.set_yticks(range(len(lignes)), lignes)
    moy = np.nanmean(M[:, :len(agents)], axis=1)
    ax.set_title("Score de la ligne contre la colonne (nulle = ½)\nà droite du trait : ancres fixes", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "tournoi_" + os.path.basename(fichier).replace(".json", ".png")), dpi=130)
    plt.close(fig)
    print("score moyen dans le tournoi croisé :", {a: round(float(m), 2) for a, m in zip(agents, moy)})

print("figures dans", FIG, ":", sorted(os.listdir(FIG)))
