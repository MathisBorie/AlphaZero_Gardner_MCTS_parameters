"""Figure : Elo (échelle du tournoi final) en fonction du budget, A_AZ vs C_STAB_AZ, réseaux bruts et +MCTS8."""
import json, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = __import__("pathlib").Path(__file__).resolve().parent
fichiers = sys.argv[1:] or ["placement_az32.json"]
P = {}
for f in fichiers:
    P.update(json.load(open(ICI / "runs_kaggle/tournoi" / f))["joueurs"])
T = {}
for k, v in P.items():
    m = re.match(r"(.+)X(\d+)M_s(\d)@8M(\+MCTS8)?$", k)
    if m:
        T.setdefault((m[1], bool(m[4])), {}).setdefault(int(m[2]), []).append(v["elo"])
COUL = {"A_AZ": "#257de0", "C_STAB_AZ": "#f47230"}
NOM = {"A_AZ": "A_AZ (self-play)", "C_STAB_AZ": "C_STAB_AZ (population)"}
REF = {"Pgx": 471, "minimax2": 577, "pgx_mcts8": 674, "pgx_mcts32": round(P["pgx_mcts32"]["elo"])}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, mc in zip(axes, (False, True)):
    for r, (n, y) in enumerate(REF.items()):
        ax.axhline(y, color="#c8c8c8", lw=1, ls="--", zorder=0)
        ax.text(1.02, y, n, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="#707070")
    for v in ("A_AZ", "C_STAB_AZ"):
        d = T[(v, mc)]
        x = sorted(d)
        moy = [np.mean(d[p]) for p in x]
        for p in x:
            ax.scatter([p] * len(d[p]), d[p], s=22, color=COUL[v], alpha=0.35, edgecolor="white", lw=1, zorder=2)
        ax.plot(x, moy, color=COUL[v], lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3, label=NOM[v])
        ax.annotate(f"{moy[-1]:.0f}", (x[-1], moy[-1]), xytext=(-10, 9 if v == "C_STAB_AZ" else -14), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color="#333333")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64][:len(x) + 1 if x[-1] > 32 else 6])
    ax.set_xticklabels([f"{t}M" for t in ax.get_xticks()])
    ax.set_xlabel("coups joués à l'entraînement")
    ax.set_title("réseau seul" if not mc else "réseau + MCTS8 (8 simulations)", fontsize=11)
    ax.grid(axis="y", color="#eeeeee"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Elo (aléatoire = 0)")
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("AlphaZero (Gumbel, 8 sim.) : convergence, 3 graines par version (points clairs = graines)", fontsize=12)
fig.tight_layout()
out = ICI / "figures" / "convergence_az.png"
fig.savefig(out, dpi=160)
print(out)
