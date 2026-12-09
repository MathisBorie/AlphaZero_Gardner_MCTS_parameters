"""PPO contre AlphaZero (Gumbel, 8 simulations) à appariements égaux : tableaux et figures à partir du tournoi Elo.

    python3 6_alphazero/analyse_az.py --fig 6_alphazero/fig

Lit 4_tournoi_elo/resultats/elo.json (+ resultats.json pour les scores directs) et les journaux des runs Modal
(6_alphazero/resultats pour AlphaZero, 3_versions_gpu/resultats pour PPO)
(temps moyen d'un demi-coup sur T4, apprentissage compris, évaluations exclues).
"""
import argparse
import glob
import json
import pathlib
import re

import numpy as np

from outils.chemins import ALPHAZERO, TOURNOI as DOSSIER_TOURNOI, VERSIONS_GPU
from outils.elo import lire_elo

TOURNOI = DOSSIER_TOURNOI / "resultats"
VERSIONS = ["A", "B", "C_STAB", "PRINC_SP"]
BUDGETS = ["1M", "2M", "4M", "8M"]
NOM_BASE = dict(aleatoire="Aléatoire", glouton="Glouton", minimax2="Minimax 2", pgx="Pgx seul", pgx_mcts8="Pgx + MCTS 8")
BLEU, ORANGE, GRIS = "#2a62b8", "#d9822b", "#8a8a8a"


def charger():
    e = json.loads((TOURNOI / "elo.json").read_text())
    A, M, B = {}, {}, {}                               # réseaux bruts, réseaux + MCTS 8, baselines
    for nom, x in lire_elo(e):
        m = re.fullmatch(r"(.+)_s(\d)@(\d+M)(\+MCTS8)?", nom)
        if not m:
            B[nom] = x
        elif m[4]:
            M[(m[1], int(m[2]))] = x
        else:
            A[(m[1], int(m[2]), m[3])] = x
    return e, A, M, B


def us_par_demi_coup(var):
    """Temps moyen d'un demi-coup (µs) sur T4 Modal : 1e6 / débit du resume.json (évaluations exclues)."""
    runs = (ALPHAZERO if var.endswith("_AZ") else VERSIONS_GPU) / "resultats" / "modal"      # runs Modal (T4)
    t = [1e6 / json.load(open(f))["debit"] for f in glob.glob(str(runs / f"{var}_b8M_s*_gpu" / "resume.json"))]
    return (np.mean(t), np.std(t), len(t)) if t else (np.nan, np.nan, 0)


def stats(A, v, b):
    r = [A[(v, s, b)]["elo"] for s in range(5) if (v, s, b) in A]
    return (np.mean(r), np.std(r, ddof=1) if len(r) > 1 else 0.0, len(r))


def scores_directs(e, paires):
    """Score (victoire 1, nulle ½) de a contre b sur toutes leurs parties du tournoi."""
    idx = {n: k for k, n in enumerate(e["noms"])}
    res = json.loads((TOURNOI / "resultats.json").read_text())["resultats"]
    out = {}
    for a, b in paires:
        ia, ib = idx[a], idx[b]
        v = nu = d = 0
        for i, j, x, y, z in res:
            if (i, j) == (ia, ib):
                v, nu, d = v + x, nu + y, d + z
            elif (i, j) == (ib, ia):
                v, nu, d = v + z, nu + y, d + x
        n = v + nu + d
        out[(a, b)] = ((v + nu / 2) / n if n else np.nan, n)
    return out


def tableaux(e, A, M, B):
    print("## Temps moyen d'un demi-coup (T4, apprentissage compris)\n")
    print("| Version | PPO (µs) | AlphaZero (µs) | rapport |\n|---|---|---|---|")
    for v in VERSIONS:
        p, a = us_par_demi_coup(v), us_par_demi_coup(v + "_AZ")
        print(f"| {v} | {p[0]:.0f} ± {p[1]:.0f} | {a[0]:.0f} ± {a[1]:.0f} | ×{a[0] / p[0]:.1f} |")
    print("\n## Elo selon le budget (moyenne ± écart-type, 5 graines)\n")
    print("| Version | méthode | " + " | ".join(BUDGETS) + " | 8M + MCTS 8 |\n|---|---|" + "---|" * (len(BUDGETS) + 1))
    for v in VERSIONS:
        for meth, vv in (("PPO", v), ("AlphaZero", v + "_AZ")):
            cel = [stats(A, vv, b) for b in BUDGETS]
            mc = [M[(vv, s)]["elo"] for s in range(5) if (vv, s) in M]
            mct = f"{np.mean(mc):.0f} ± {np.std(mc, ddof=1):.0f}" if len(mc) > 1 else (f"{mc[0]:.0f} (1 graine)" if mc else "—")
            print(f"| {v} | {meth} | " + " | ".join(f"{m:.0f} ± {s:.0f}" for m, s, _ in cel) + f" | {mct} |")
    print("\n## Baselines\n\n| Baseline | Elo | IC 95 % |\n|---|---|---|")
    for b, x in sorted(B.items(), key=lambda kv: -kv[1]["elo"]):
        print(f"| {NOM_BASE.get(b, b)} | {x['elo']:.0f} | [{x['bas']:.0f}, {x['haut']:.0f}] |")
    print("\n## Ce que rapporte MCTS 8 au moment de jouer (même réseau, 8M)\n")
    print("| Agent | réseau seul | + MCTS 8 | gain |\n|---|---|---|---|")
    for (v, s), x in sorted(M.items(), key=lambda kv: -kv[1]["elo"]):
        brut = A.get((v, s, "8M"), {}).get("elo", np.nan)
        print(f"| {v} s{s} | {brut:.0f} | {x['elo']:.0f} | {x['elo'] - brut:+.0f} |")
    paires = []
    for (v, s) in M:
        n = f"{v}_s{s}@8M+MCTS8"
        paires += [(n, "pgx_mcts8"), (n, "pgx"), (n, "minimax2"), (n, "glouton")]
    sc = scores_directs(e, paires)
    print("\n## Scores directs des joueurs + MCTS 8 contre les baselines (nulle = ½)\n")
    print("| Agent | Glouton | Minimax 2 | Pgx seul | Pgx + MCTS 8 |\n|---|---|---|---|---|")
    for (v, s) in sorted(M, key=lambda k: -M[k]["elo"]):
        n = f"{v}_s{s}@8M+MCTS8"
        print(f"| {v} s{s} | " + " | ".join(f"{sc[(n, b)][0]:.0%} ({sc[(n, b)][1]})"
                                            for b in ("glouton", "minimax2", "pgx", "pgx_mcts8")) + " |")


def figures(A, M, B, dossier):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dossier = pathlib.Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    xs = np.arange(len(BUDGETS))
    # 1) Elo selon le budget : PPO contre AlphaZero, réseau seul ; à 8M, + MCTS 8
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, v in zip(axs, VERSIONS):
        for vv, c, lab in ((v, BLEU, "PPO"), (v + "_AZ", ORANGE, "AlphaZero")):
            for s in range(5):
                ax.plot(xs, [A.get((vv, s, b), {}).get("elo", np.nan) for b in BUDGETS], color=c, lw=.8, alpha=.35)
            m = [stats(A, vv, b) for b in BUDGETS]
            ax.errorbar(xs, [x[0] for x in m], yerr=[x[1] for x in m], color=c, lw=2.4, marker="o", ms=5, capsize=3,
                        label=f"{lab}, réseau seul")
            mc = [M[(vv, s)]["elo"] for s in range(5) if (vv, s) in M]
            if mc:
                ax.errorbar([3.25], [np.mean(mc)], yerr=[np.std(mc, ddof=1) if len(mc) > 1 else 0], color=c, marker="*",
                            ms=14, mec="black", mew=.6, capsize=3, ls="none",
                            label=f"{lab} + MCTS 8" + (" (meilleure graine)" if len(mc) == 1 else ""))
        for b, x in B.items():
            ax.axhline(x["elo"], color=GRIS, lw=.8, ls="--")
            if v == "A":
                ax.text(-0.15, x["elo"] + 6, NOM_BASE.get(b, b), fontsize=7.5, color="#555")
        ax.set_title(v)
        ax.set_xticks(xs, BUDGETS)
        ax.set_xlim(-0.3, 3.5)
        ax.set_xlabel("demi-coups d'entraînement")
        ax.grid(alpha=.2)
    axs[0].set_ylabel("Elo (aléatoire = 0)")
    axs[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("PPO contre AlphaZero (8 simulations), mêmes appariements — fin : graines, épais : moyenne ± é.-t., "
                 "étoiles : 8M avec MCTS 8 au moment de jouer, tirets : baselines")
    fig.tight_layout()
    fig.savefig(dossier / "az_elo_budget.png", dpi=150)
    plt.close(fig)
    # 2) Elo selon le temps de calcul (minutes de T4 = budget × temps moyen d'un demi-coup)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, v in zip(axs, VERSIONS):
        for vv, c, lab in ((v, BLEU, "PPO"), (v + "_AZ", ORANGE, "AlphaZero")):
            us = us_par_demi_coup(vv)[0]
            t = [int(b[:-1]) * 1e6 * us * 1e-6 / 60 for b in BUDGETS]
            m = [stats(A, vv, b) for b in BUDGETS]
            ax.errorbar(t, [x[0] for x in m], yerr=[x[1] for x in m], color=c, lw=2.2, marker="o", ms=5, capsize=3, label=lab)
            for tt, b in zip(t, BUDGETS):
                ax.annotate(b, (tt, m[BUDGETS.index(b)][0]), textcoords="offset points", xytext=(4, -11), fontsize=7, color=c)
        for b, x in B.items():
            ax.axhline(x["elo"], color=GRIS, lw=.8, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(v)
        ax.set_xlabel("minutes de T4 (échelle log)")
        ax.grid(alpha=.2, which="both")
    axs[0].set_ylabel("Elo (aléatoire = 0), réseau seul")
    axs[0].legend(fontsize=8)
    fig.suptitle("À temps de calcul égal : Elo du réseau seul selon les minutes de GPU dépensées à l'entraînement")
    fig.tight_layout()
    fig.savefig(dossier / "az_elo_temps.png", dpi=150)
    plt.close(fig)
    # 3) Gain apporté par MCTS 8 au moment de jouer, par agent
    cles = sorted(M, key=lambda k: A.get((k[0], k[1], "8M"), {}).get("elo", 0))
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(cles) + 1.5))
    for y, k in enumerate(cles):
        brut = A[(k[0], k[1], "8M")]["elo"]
        c = ORANGE if k[0].endswith("_AZ") else BLEU
        ax.plot([brut, M[k]["elo"]], [y, y], color=c, lw=1.5)
        ax.plot(brut, y, "o", color=c, mfc="white", ms=6)
        ax.plot(M[k]["elo"], y, "o", color=c, ms=6)
    for b, x in B.items():
        ax.axvline(x["elo"], color=GRIS, lw=.8, ls="--")
        ax.text(x["elo"], len(cles) - 0.3, NOM_BASE.get(b, b), rotation=90, fontsize=7, color="#555", va="top", ha="right")
    ax.set_yticks(range(len(cles)), [f"{v} s{s}" for v, s in cles], fontsize=8)
    ax.set_xlabel("Elo (aléatoire = 0)")
    ax.set_title("Réseau seul (rond vide) → même réseau + MCTS 8 (rond plein) ; bleu PPO, orange AlphaZero")
    ax.grid(alpha=.2, axis="x")
    fig.tight_layout()
    fig.savefig(dossier / "az_gain_mcts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    e, A, M, B = charger()
    tableaux(e, A, M, B)
    if a.fig:
        figures(A, M, B, a.fig)
