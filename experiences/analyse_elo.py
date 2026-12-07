"""Tableaux et figures du tournoi Elo (elo.json rapatrié du volume Modal).

    python3 analyse_elo.py runs_kaggle/tournoi/elo.json --fig kaggle/rapport/fig
"""
import argparse
import json
import pathlib
import re

import numpy as np

VERSIONS = ["A", "B", "C", "C_STAB", "PRINC", "PRINCN", "PRINC2", "PRINC_SP", "PRINC_AIDES"]   # réduit aux présentes au chargement
BUDGETS = ["1M", "2M", "4M", "8M"]
NOM_BASE = dict(aleatoire="Aléatoire", glouton="Glouton 1", minimax2="Minimax 2", pgx="Pgx seul", pgx_mcts8="Pgx + MCTS 8")


def charger(f):
    e = json.loads(pathlib.Path(f).read_text())
    agents, bases = {}, {}
    for k, nom in enumerate(e["noms"]):
        x = dict(elo=e["elo"][k], parties=e["parties"][k],
                 bas=e.get("bas", e["elo"])[k], haut=e.get("haut", e["elo"])[k])
        m = re.fullmatch(r"(.+)_s(\d)@(\d+M)", nom)
        if m:
            agents[(m[1], int(m[2]), m[3])] = x
        else:
            bases[nom] = x
    return e, agents, bases


def tableaux(agents, bases):
    print("\n## Baselines\n\n| Baseline | Elo | IC 95 % | parties |\n|---|---|---|---|")
    for b, x in sorted(bases.items(), key=lambda kv: -kv[1]["elo"]):
        print(f"| {NOM_BASE.get(b, b)} | {x['elo']:.0f} | [{x['bas']:.0f}, {x['haut']:.0f}] | {x['parties']:.0f} |")
    print("\n## Versions (moyenne ± écart-type sur 5 graines)\n\n| Version | " + " | ".join(BUDGETS) + " | meilleure graine 8M |")
    print("|---" * (len(BUDGETS) + 2) + "|")
    lignes = []
    for v in VERSIONS:
        cel = []
        for b in BUDGETS:
            r = [agents[(v, s, b)]["elo"] for s in range(5) if (v, s, b) in agents]
            cel.append((np.mean(r), np.std(r, ddof=1) if len(r) > 1 else 0))
        best = max((agents[(v, s, "8M")]["elo"], s) for s in range(5) if (v, s, "8M") in agents)
        lignes.append((cel[-1][0], v, cel, best))
    for _, v, cel, best in sorted(lignes, reverse=True):
        print(f"| {v} | " + " | ".join(f"{m:.0f} ± {s:.0f}" for m, s in cel) + f" | {best[0]:.0f} (s{best[1]}) |")
    print("\n## Top 15 agents\n\n| rang | agent | Elo | IC 95 % |\n|---|---|---|---|")
    tous = sorted(agents.items(), key=lambda kv: -kv[1]["elo"])
    for k, ((v, s, b), x) in enumerate(tous[:15], 1):
        print(f"| {k} | {v} s{s} @ {b} | {x['elo']:.0f} | [{x['bas']:.0f}, {x['haut']:.0f}] |")


def figures(agents, bases, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dossier = pathlib.Path(dossier); dossier.mkdir(parents=True, exist_ok=True)
    gris = "#8a8a8a"
    # 1) Elo en fonction du budget, petits multiples par version, baselines en lignes horizontales
    nl = (len(VERSIONS) + 3) // 4
    fig, axs = plt.subplots(nl, 4, figsize=(15, 3.6 * nl), sharex=True, sharey=True)
    xs = np.arange(len(BUDGETS))
    for ax in axs.flat[len(VERSIONS):]:
        ax.set_visible(False)
    for ax, v in zip(axs.flat, VERSIONS):
        for s in range(5):
            y = [agents.get((v, s, b), {}).get("elo", np.nan) for b in BUDGETS]
            ax.plot(xs, y, color="#3b6fb6", lw=1, alpha=.45, marker="o", ms=3)
        m = [np.nanmean([agents.get((v, s, b), {}).get("elo", np.nan) for s in range(5)]) for b in BUDGETS]
        ax.plot(xs, m, color="#1d3f73", lw=2.5, marker="o", ms=6)
        for b, x in bases.items():
            ax.axhline(x["elo"], color=gris, lw=.8, ls="--")
            if v in ("A", "PRINC"):
                ax.text(-0.1, x["elo"], NOM_BASE.get(b, b), fontsize=7, color="#555", va="bottom")
        ax.set_title(v); ax.set_xticks(xs, BUDGETS); ax.grid(alpha=.2)
    for ax in axs[:, 0]:
        ax.set_ylabel("Elo (aléatoire = 0)")
    fig.suptitle("Elo selon le budget d'entraînement — fin : graines, épais : moyenne, tirets : baselines")
    fig.tight_layout(); fig.savefig(dossier / "elo_budget.png", dpi=150); plt.close(fig)
    # 2) Classement complet des agents à 8M avec IC, baselines intercalées
    pts = [(f"{v} s{s}", x) for (v, s, b), x in agents.items() if b == "8M"] + \
          [(NOM_BASE.get(b, b), x) for b, x in bases.items()]
    pts.sort(key=lambda t: t[1]["elo"])
    fig, ax = plt.subplots(figsize=(8, 11))
    for k, (n, x) in enumerate(pts):
        base = n in NOM_BASE.values()
        ax.errorbar(x["elo"], k, xerr=[[x["elo"] - x["bas"]], [x["haut"] - x["elo"]]], fmt="s" if base else "o",
                    color="#c0392b" if base else "#3b6fb6", ms=5, capsize=2, lw=1)
    ax.set_yticks(range(len(pts)), [n for n, _ in pts], fontsize=7)
    ax.set_xlabel("Elo (IC 95 % bootstrap)"); ax.grid(axis="x", alpha=.2)
    ax.set_title("Agents à 8 M (bleu) et baselines (rouge)")
    fig.tight_layout(); fig.savefig(dossier / "elo_classement_8M.png", dpi=150); plt.close(fig)
    echelle(agents, bases, dossier)
    echelle_moyenne(agents, bases, dossier)
    print("\nfigures :", dossier / "elo_budget.png", dossier / "elo_classement_8M.png", dossier / "elo_echelle.png")


def echelle(agents, bases, dossier):
    """Échelle d'Elo : une colonne par version, 4 sous-colonnes (budgets), chaque graine = un point numéroté."""
    import matplotlib.pyplot as plt
    teintes = {"1M": "#c6dbef", "2M": "#6baed6", "4M": "#2171b5", "8M": "#08306b"}   # séquentiel : budget croissant
    fig, ax = plt.subplots(figsize=(16, 11))
    for b, x in bases.items():
        ax.axhline(x["elo"], color="#c0392b", lw=1, ls="--", zorder=0)
        ax.text(len(VERSIONS) - .45, x["elo"], f"{NOM_BASE.get(b, b)}  {x['elo']:.0f}", color="#c0392b",
                va="center", fontsize=10, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1))
    for k, v in enumerate(VERSIONS):
        if k % 2:
            ax.axvspan(k - .5, k + .5, color="#f3f3f3", zorder=-1)
        for ib, b in enumerate(BUDGETS):
            xb = k - .33 + ib * .22
            ys = [agents[(v, s, b)]["elo"] for s in range(5) if (v, s, b) in agents]
            ax.plot([xb - .08, xb + .08], [np.mean(ys)] * 2, color=teintes[b], lw=3, zorder=2)
            for s in range(5):
                if (v, s, b) in agents:
                    y = agents[(v, s, b)]["elo"]
                    ax.scatter(xb, y, s=95, color=teintes[b], edgecolor="white", lw=1.2, zorder=3)
                    ax.text(xb, y, str(s), ha="center", va="center", fontsize=6.5, zorder=4,
                            color="white" if b in ("4M", "8M") else "#08306b")
    ax.set_xticks(range(len(VERSIONS)), VERSIONS, fontsize=12)
    ax.set_xlim(-.6, len(VERSIONS) + .9)
    ax.set_ylabel("Elo (aléatoire = 0)", fontsize=12); ax.grid(axis="y", alpha=.25)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", ms=10, color=teintes[b]) for b in BUDGETS], BUDGETS,
              title="budget (chiffre = graine, trait = moyenne)", loc="upper left", ncol=4, fontsize=10)
    ax.set_title(f"Échelle d'Elo — les {len(agents)} agents ({len(VERSIONS)} versions × 5 graines × 4 budgets) et les baselines", fontsize=14)
    fig.tight_layout(); fig.savefig(pathlib.Path(dossier) / "elo_echelle_graines.png", dpi=150); plt.close(fig)


def echelle_moyenne(agents, bases, dossier):
    """Échelle d'Elo : graines fusionnées, point = moyenne sur 5 graines, barre = ± 1 écart-type."""
    import matplotlib.pyplot as plt
    teintes = {"1M": "#c6dbef", "2M": "#6baed6", "4M": "#2171b5", "8M": "#08306b"}
    fig, ax = plt.subplots(figsize=(16, 10))
    for b, x in bases.items():
        ax.axhline(x["elo"], color="#c0392b", lw=1, ls="--", zorder=0)
        ax.text(len(VERSIONS) - .45, x["elo"], f"{NOM_BASE.get(b, b)}  {x['elo']:.0f}", color="#c0392b",
                va="center", fontsize=10, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1))
    for k, v in enumerate(VERSIONS):
        if k % 2:
            ax.axvspan(k - .5, k + .5, color="#f3f3f3", zorder=-1)
        xs, ms = [], []
        for ib, b in enumerate(BUDGETS):
            xb = k - .33 + ib * .22
            ys = np.array([agents[(v, s, b)]["elo"] for s in range(5) if (v, s, b) in agents])
            m, sd = ys.mean(), ys.std(ddof=1)
            ax.errorbar(xb, m, yerr=sd, fmt="o", ms=9, color=teintes[b], mec="white", mew=1.2,
                        ecolor=teintes[b], elinewidth=2.2, capsize=4, capthick=2, zorder=3)
            xs.append(xb); ms.append(m)
            if b == "8M":
                ax.text(xb + .07, m, f"{m:.0f} ± {sd:.0f}", fontsize=8.5, va="center", color="#08306b",
                        fontweight="bold", zorder=4, bbox=dict(fc="white", ec="none", pad=.5, alpha=.8))
        ax.plot(xs, ms, color="#9ab", lw=1, zorder=2)
    ax.set_xticks(range(len(VERSIONS)), VERSIONS, fontsize=12)
    ax.set_xlim(-.6, len(VERSIONS) + .9)
    ax.set_ylabel("Elo (aléatoire = 0)", fontsize=12); ax.grid(axis="y", alpha=.25)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", ls="", ms=10, color=teintes[b]) for b in BUDGETS], BUDGETS,
              title="budget (point = moyenne des 5 graines, barre = ± 1 écart-type)", loc="upper left", ncol=4, fontsize=10)
    ax.set_title(f"Échelle d'Elo — {len(VERSIONS)} versions × 4 budgets (5 graines fusionnées) et baselines", fontsize=14)
    fig.tight_layout(); fig.savefig(pathlib.Path(dossier) / "elo_echelle.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("elo"); ap.add_argument("--fig")
    a = ap.parse_args()
    e, agents, bases = charger(a.elo)
    VERSIONS[:] = [v for v in VERSIONS if any(k[0] == v for k in agents)]
    print("phase :", e.get("phase"), "| joueurs :", len(e["noms"]), "| parties :", int(sum(e["parties"]) / 2))
    tableaux(agents, bases)
    if a.fig:
        figures(agents, bases, a.fig)
