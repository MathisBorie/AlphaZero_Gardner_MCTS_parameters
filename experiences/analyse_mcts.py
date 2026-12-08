"""Effet de la recherche MCTS (Gumbel, mctx) au moment de jouer, pour nos réseaux PPO à 8 M.

    python3 analyse_mcts.py --fig kaggle/rapport/fig

Réglages : n simulations, m coups considérés à la racine (joueurs <réseau>+M<n>x<m>). Lit runs_kaggle/tournoi/elo.json.
"""
import argparse
import json
import pathlib
import re

import numpy as np

ICI = pathlib.Path(__file__).resolve().parent
TOURNOI = ICI / "runs_kaggle" / "tournoi"
VERSIONS = ["A", "B", "C_STAB", "PRINC_SP"]
REGLAGES = ["brut", "M8x8", "M16x8", "M32x16", "M32x8"]
ETIQ = {"brut": "réseau seul", "M8x8": "n=8, m=8", "M16x8": "n=16, m=8", "M32x16": "n=32, m=16", "M32x8": "n=32, m=8"}
# secondes par partie (T4, lot de 256 parties, contre un réseau seul), mesurées par tournoi_essai
COUT = {"brut": 0.002, "M8x8": 0.018, "M32x16": 0.27}
NOM_BASE = dict(aleatoire="Aléatoire", glouton="Glouton", minimax2="Minimax 2", pgx="Pgx seul",
                pgx_mcts8="Pgx + MCTS 8", pgx_mcts32="Pgx + MCTS 32")
COULEURS = {"A": "#2a62b8", "B": "#d9822b", "C_STAB": "#3a9a5b", "PRINC_SP": "#8e44ad"}
GRIS = "#8a8a8a"


def charger():
    e = json.loads((TOURNOI / "elo.json").read_text())
    J, B = {}, {}
    for k, nom in enumerate(e["noms"]):
        x = dict(elo=e["elo"][k], bas=e.get("bas", e["elo"])[k], haut=e.get("haut", e["elo"])[k], parties=e["parties"][k])
        m = re.fullmatch(r"(.+)_s(\d)@8M(?:\+(M\d+x\d+))?", nom)
        if m and m[1] in VERSIONS:
            J[(m[1], int(m[2]), m[3] or "brut")] = x
        elif nom in NOM_BASE:
            B[nom] = x
    return e, J, B


def moy(J, v, r):
    x = [J[(v, s, r)]["elo"] for s in range(5) if (v, s, r) in J]
    return (np.mean(x), np.std(x, ddof=1) if len(x) > 1 else 0.0, x)


def tableaux(J, B):
    print("## Elo à 8M selon la recherche au moment de jouer (moyenne ± écart-type, 5 graines)\n")
    print("| Version | " + " | ".join(ETIQ[r] for r in REGLAGES) + " |\n|---|" + "---|" * len(REGLAGES))
    for v in VERSIONS:
        print(f"| {v} | " + " | ".join(f"{moy(J, v, r)[0]:.0f} ± {moy(J, v, r)[1]:.0f}" for r in REGLAGES) + " |")
    print("| **gain moyen sur le réseau seul** | — | " + " | ".join(
        f"{np.mean([moy(J, v, r)[0] - moy(J, v, 'brut')[0] for v in VERSIONS]):+.0f}" for r in REGLAGES[1:]) + " |")
    print("\n## Baselines\n\n| Baseline | Elo | IC 95 % |\n|---|---|---|")
    for b, x in sorted(B.items(), key=lambda kv: -kv[1]["elo"]):
        print(f"| {NOM_BASE[b]} | {x['elo']:.0f} | [{x['bas']:.0f}, {x['haut']:.0f}] |")
    print("\n## Top 10 des joueurs\n\n| rang | joueur | Elo | IC 95 % |\n|---|---|---|---|")
    tous = sorted(J.items(), key=lambda kv: -kv[1]["elo"])
    for k, ((v, s, r), x) in enumerate(tous[:10], 1):
        print(f"| {k} | {v} s{s}, {ETIQ[r]} | {x['elo']:.0f} | [{x['bas']:.0f}, {x['haut']:.0f}] |")


def figure(J, B, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dossier = pathlib.Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    xs = np.arange(len(REGLAGES))
    dec = {v: (k - 1.5) * 0.12 for k, v in enumerate(VERSIONS)}
    for v in VERSIONS:
        m = [moy(J, v, r) for r in REGLAGES]
        for x, (_, _, pts) in zip(xs, m):
            ax.scatter(np.full(len(pts), x + dec[v]), pts, color=COULEURS[v], s=12, alpha=.35, lw=0)
        ax.errorbar(xs + dec[v], [a for a, _, _ in m], yerr=[b for _, b, _ in m], color=COULEURS[v], lw=2, marker="o",
                    ms=6, capsize=3, label=v)
    for b, x in B.items():
        if b in ("aleatoire",):
            continue
        ax.axhline(x["elo"], color=GRIS, lw=.8, ls="--")
        ax.text(len(REGLAGES) - 0.55, x["elo"] + 4, NOM_BASE[b], fontsize=8, color="#555", ha="right")
    ax.set_xticks(xs, [ETIQ[r] for r in REGLAGES])
    ax.set_xlabel("recherche au moment de jouer (n simulations, m coups considérés à la racine)")
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.set_title("Réseaux PPO à 8M : effet de la recherche MCTS (Gumbel) — points : graines, ligne : moyenne ± é.-t.")
    ax.grid(alpha=.2, axis="y")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(dossier / "mcts_reglages.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    e, J, B = charger()
    tableaux(J, B)
    if a.fig:
        figure(J, B, a.fig)
