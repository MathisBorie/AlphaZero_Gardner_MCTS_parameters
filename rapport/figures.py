"""Figures et tableaux du rapport final (rapport/rapport.tex).

    python3 rapport/figures.py          # écrit rapport/fig/*.pdf et rapport/tableaux.tex

Données : experiences/runs_kaggle (journaux d'entraînement GPU, tournois Elo).
"""
import glob
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RACINE = pathlib.Path(__file__).resolve().parents[1]
RUNS = RACINE / "experiences" / "runs_kaggle"
FIG = RACINE / "rapport" / "fig"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": .02,
})
VERSIONS = ["A", "B", "C", "C_STAB", "PRINC", "PRINCN", "PRINC2", "PRINC_SP", "PRINC_AIDES"]
COUL = {"A": "#1f5aa6", "B": "#e07b00", "C": "#c0392b", "C_STAB": "#2e9a52", "PRINC": "#6c3fa0",
        "PRINCN": "#1a9e9e", "PRINC2": "#8c564b", "PRINC_SP": "#d64f9a", "PRINC_AIDES": "#7f7f7f"}
NOM = {"A": "SP", "B": "SP_SAUV", "C": "POP", "C_STAB": "POP_STAB", "PRINC": "AIDES", "PRINCN": "AIDES_NEUFS",
       "PRINC2": "AIDES_2", "PRINC_SP": "AIDES_SP", "PRINC_AIDES": "AIDES_SEULS",
       # essais préliminaires
       "B50": "SP_SAUV50", "BPFSP": "SP_SAUV_PFSP", "AZ": "SP_PGX", "BAZ": "SP_SAUV_PGX", "C_MB": "POP_MB",
       "C_PBT": "POP_PBT", "C_ADAPT": "POP_ADAPT", "C_MOY": "POP_MOY", "C_EMA": "POP_EMA", "C_STAB_SM": "POP_STAB_SM",
       "CENT": "POP_ENT", "PRINCMIX": "AIDES_MIX"}
N = lambda v: NOM.get(v, v)
TEX = {v: N(v).replace("_", r"\_") for v in VERSIONS}
GRAINES = range(5)
BUDGETS = [1, 2, 4, 8]


def tracer_base(ax, B, noms=("glouton", "pgx", "minimax2"), x=1.02):
    lib = {"glouton": "glouton", "pgx": "Pgx (réseau seul)", "minimax2": "minimax 2", "pgx_mcts8": "Pgx + MCTS 8",
           "pgx_mcts32": "Pgx + MCTS 32"}
    for b in noms:
        ax.axhline(B[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.text(x, B[b], lib[b], transform=ax.get_yaxis_transform(), fontsize=7, color="#666", va="center")


# ------------------------------------------------------------------ données
def elo(fichier):
    e = json.loads((RUNS / "tournoi" / fichier).read_text())
    return {n: dict(elo=e["elo"][k], bas=e["bas"][k], haut=e["haut"][k]) for k, n in enumerate(e["noms"])}, \
        int(sum(e["parties"]) // 2), len(e["noms"])


E, NB_PARTIES, NB_JOUEURS = elo("elo.json")
EAZ, NB_PARTIES_AZ, NB_JOUEURS_AZ = elo("elo_avec_az.json")
EF, NB_PARTIES_F, NB_JOUEURS_F = elo("elo_fusion.json")   # les deux tournois réunis
# + runs AlphaZero placés après coup sur la même échelle (experiences/placer_az_mb.py)
EF.update({n: dict(elo=x, bas=np.nan, haut=np.nan) for n, x in
           json.loads((RUNS / "tournoi" / "elo_az_mb.json").read_text()).items() if n not in EF})
BASES = {b: E[b]["elo"] for b in ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8", "pgx_mcts32"]}


def elos(v, point="8M", suf="", T=E):
    return np.array([T[f"{v}_s{s}@{point}{suf}"]["elo"] for s in GRAINES])


def dossier(v, s):
    return glob.glob(str(RUNS / "*" / f"{v}_b8M_s{s}_gpu"))[0]


def courbe_glouton(v, s, agent=None):
    d = dossier(v, s)
    r = json.load(open(d + "/resume.json"))
    agent = r["representant"] if agent is None else agent
    ev = [json.loads(l) for l in open(d + "/journal.jsonl") if l.startswith('{"type": "eval"')]
    ev = [e for e in ev if e["agent"] == agent]
    return np.array([e["coups"] for e in ev]) / 1e6, np.array([e["glouton"]["score"] for e in ev])


# ------------------------------------------------------------------ figure 1 : appariements
def fig_appariements():
    # composition des 16 blocs (moyenne sur les itérations) ; part des coups qui entraînent l'agent évalué
    T = {"sp": ("self-play", "#1f5aa6"), "mm": ("entre membres", "#c0392b"), "pool": ("contre un instantané", "#e9a23b"),
         "aide": ("principal contre un aide", "#8e44ad"), "spm": ("self-play (membres perdants)", "#7fb0e6")}
    comp = {"A": [("sp", 16)], "B": [("sp", 12), ("pool", 4)], "C": [("mm", 16)], "C_STAB": [("mm", 8), ("spm", 8)],
            "PRINC": [("sp", 8), ("pool", 2), ("aide", 6)], "PRINCN": [("sp", 8), ("pool", 2), ("aide", 6)],
            "PRINC2": [("sp", 10), ("pool", 2), ("aide", 4)], "PRINC_SP": [("sp", 10), ("aide", 6)],
            "PRINC_AIDES": [("aide", 16)]}
    part = {"A": 100, "B": 88, "C": 25, "C_STAB": 25, "PRINC": 75, "PRINCN": 75, "PRINC2": 81, "PRINC_SP": 81,
            "PRINC_AIDES": 50}
    nb = {"A": 1, "B": 1, "C": 4, "C_STAB": 4, "PRINC": 4, "PRINCN": 4, "PRINC2": 3, "PRINC_SP": 4, "PRINC_AIDES": 5}
    fig, ax = plt.subplots(figsize=(5.4, 2.55))
    for i, v in enumerate(VERSIONS):
        y = len(VERSIONS) - 1 - i
        x = 0
        for t, k in comp[v]:
            for _ in range(k):
                ax.add_patch(plt.Rectangle((x + .06, y + .12), .88, .76, color=T[t][1], lw=0))
                x += 1
        ax.text(-.3, y + .5, N(v), ha="right", va="center", fontsize=8)
        ax.text(16.4, y + .5, f"{nb[v]}", ha="center", va="center", fontsize=8)
        ax.text(18.3, y + .5, f"{part[v]} %", ha="center", va="center", fontsize=8)
    ax.text(16.4, len(VERSIONS) + .2, "réseaux\nentraînés", ha="center", fontsize=6.5, color="#444", linespacing=.9)
    ax.text(18.3, len(VERSIONS) + .2, "part des\ndonnées", ha="center", fontsize=6.5, color="#444", linespacing=.9)
    ax.text(8, len(VERSIONS) + .35, "les 16 blocs de 32 parties d'une itération", ha="center", fontsize=7, color="#444")
    ax.set_xlim(-3.2, 19.2)
    ax.set_ylim(-.1, len(VERSIONS) + 1.3)
    ax.axis("off")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in T.values()]
    ax.legend(h, [l for l, _ in T.values()], ncol=3, loc="upper center", bbox_to_anchor=(.45, .02), frameon=False,
              handlelength=1, columnspacing=1)
    fig.savefig(FIG / "appariements.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2 : courbes d'entraînement
def fig_courbes():
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
    # (a) A contre C : chaque membre de la population C
    ax = axs[0]
    for a in range(4):
        x, y = courbe_glouton("C", 0, a)
        ax.plot(x, y, color=COUL["C"], lw=.7, alpha=.45, ls=(0, (2, 1.5)), label="membres de POP (graine 0)" if a == 0 else None)
    for v in ["A", "C"]:
        Y = np.array([courbe_glouton(v, s)[1] for s in GRAINES])
        x = courbe_glouton(v, 0)[0]
        ax.plot(x, Y.mean(0), color=COUL[v], label=N(v))
        if v == "A": pass
    ax.set_title("(a) self-play contre population", loc="left")
    ax.set_ylabel("score contre le glouton")
    # (b) stabilisation
    for k, (ax, vs, titre) in enumerate([(axs[1], ["A", "C", "C_STAB"], "(b) stabiliser la population"),
                                         (axs[2], ["A", "B", "PRINC", "PRINC_SP", "PRINC_AIDES"], "(c) un agent principal")]):
        for v in vs:
            Y = np.array([courbe_glouton(v, s)[1] for s in GRAINES])
            x = courbe_glouton(v, 0)[0]
            ax.plot(x, Y.mean(0), color=COUL[v], label=N(v))
            ax.fill_between(x, Y.mean(0) - Y.std(0, ddof=1), Y.mean(0) + Y.std(0, ddof=1), color=COUL[v], alpha=.12, lw=0)
        ax.set_title(titre, loc="left")
    axs[1].set_xlabel("demi-coups d'entraînement (millions, tous joueurs confondus)")
    for ax in axs:
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2, lw=.5)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=.9, fontsize=6.8)
    fig.tight_layout(w_pad=.8)
    fig.savefig(FIG / "courbes.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3 : Elo selon le budget
def fig_elo_budget():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    groupes = [(["A", "C", "C_STAB"], "(a) populations"),
               (["A", "B", "PRINC", "PRINCN", "PRINC2", "PRINC_SP", "PRINC_AIDES"], "(b) un agent principal")]
    for ax, (vs, titre) in zip(axs, groupes):
        for k, v in enumerate(vs):
            M = np.array([elos(v, f"{b}M") for b in BUDGETS])
            dx = 1 + (k - (len(vs) - 1) / 2) * .025
            ax.errorbar(np.array(BUDGETS) * dx, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="o", ms=3,
                        capsize=2, lw=1.3, elinewidth=.8, label=N(v))
        tracer_base(ax, BASES) if ax is axs[1] else None
        for b in ("glouton", "pgx", "minimax2"):
            ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
        ax.minorticks_off()
        ax.set_xlabel("budget d'entraînement (demi-coups)")
        ax.set_title(titre, loc="left")
        ax.grid(alpha=.2, lw=.5)
        ax.legend(loc="upper left", frameon=False, ncol=1 if len(vs) < 4 else 2)
    axs[0].set_ylabel("Elo (aléatoire = 0)")
    fig.tight_layout(w_pad=.5)
    fig.savefig(FIG / "elo_budget.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4 : recherche au moment de jouer
def fig_mcts():
    R = ["", "+M8x8", "+M16x8", "+M32x16", "+M32x8"]
    etiq = ["(0, 0)\nsans\nrecherche", "(8, 8)", "(16, 8)", "(32, 16)", "(32, 8)"]
    vs = ["A", "B", "C_STAB", "PRINC_SP"]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for k, v in enumerate(vs):
        M = np.array([elos(v, "8M", r) for r in R])
        x = np.arange(len(R)) + (k - 1.5) * .1
        ax.errorbar(x, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="o", ms=3, capsize=2, lw=1.3,
                    elinewidth=.8, label=N(v))
    for b, lab in [("pgx", "Pgx"), ("pgx_mcts8", "Pgx\n$n{=}8$"), ("pgx_mcts32", "Pgx\n$n{=}32$"),
                   ("minimax2", "minimax 2")]:
        ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.text(4.35, BASES[b], lab, fontsize=6.5, color="#666", va="center", linespacing=.85)
    ax.set_xticks(range(len(R)), etiq)
    ax.set_xlim(-.3, 5.1)
    ax.set_ylabel("Elo à 8 M (aléatoire = 0)")
    ax.set_xlabel("recherche au moment de jouer $(n, m)$")
    ax.grid(alpha=.2, lw=.5, axis="y")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(FIG / "mcts.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 5 : PPO contre AlphaZero
US = {"A": (39, 173), "B": (43, 210), "C_STAB": (99, 264), "PRINC_SP": (50, 222)}   # µs par demi-coup (T4)


def fig_az():
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        for meth, suf, ls, us in [("PPO", "", "-", US[v][0]), ("AlphaZero", "_AZ", "--", US[v][1])]:
            M = np.array([[EAZ[f"{v}{suf}_s{s}@{b}M"]["elo"] for s in GRAINES] for b in BUDGETS])
            t = np.array(BUDGETS) * 1e6 * us * 1e-6 / 60
            ax.plot(t, M.mean(1), color=COUL[v], ls=ls, marker="o" if meth == "PPO" else "s", ms=3,
                    label=N(v) if meth == "PPO" else None)
    ax.plot([], [], color="#444", ls="-", label="PPO")
    ax.plot([], [], color="#444", ls="--", label=r"AlphaZero ($n{=}8$)")
    ax.set_xscale("log")
    ax.set_xlabel("temps d'entraînement sur un GPU T4 (minutes)")
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.grid(alpha=.2, lw=.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.2), frameon=False, ncol=3, fontsize=7, columnspacing=1)
    from matplotlib.ticker import NullFormatter, FixedLocator
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 35]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(FIG / "az.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ tableaux (LaTeX)
def ms(x):
    return f"{np.mean(x):.0f} \\textcolor{{gris}}{{$\\pm$ {np.std(x, ddof=1):.0f}}}"


def diff_bootstrap(x, y, B=20000, graine=0):
    """IC 95 % de moyenne(x) - moyenne(y) par bootstrap sur les graines."""
    rng = np.random.default_rng(graine)
    d = rng.choice(x, (B, len(x))).mean(1) - rng.choice(y, (B, len(y))).mean(1)
    return np.mean(x) - np.mean(y), np.percentile(d, 2.5), np.percentile(d, 97.5)


def tableaux():
    L = []
    part = {"A": 100, "B": 88, "C": 25, "C_STAB": 25, "PRINC": 75, "PRINCN": 75, "PRINC2": 81, "PRINC_SP": 81, "PRINC_AIDES": 50}
    a8 = elos("A")
    for v in VERSIONS:
        cells = [ms(elos(v, f"{b}M")) for b in BUDGETS]
        if v == "A":
            d = "---"
        else:
            m, lo, hi = diff_bootstrap(elos(v), a8)
            d = f"${m:+.0f}$ \\textcolor{{gris}}{{[{lo:+.0f}, {hi:+.0f}]}}"
            if lo > 0 or hi < 0:
                d = "\\textbf{" + d + "}"
        best = elos(v).max()
        L.append(f"{TEX[v]} & {part[v]}\\,\\% & " + " & ".join(cells) + f" & {d} \\\\")
    (RACINE / "rapport" / "tableau_elo.tex").write_text("\n".join(L) + "\n")
    # recherche au moment de jouer
    R = [("", "réseau seul"), ("+M8x8", "(8, 8)"), ("+M16x8", "(16, 8)"), ("+M32x16", "(32, 16)"), ("+M32x8", "(32, 8)")]
    L = []
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        L.append(f"{TEX[v]} & " + " & ".join(ms(elos(v, "8M", r)) for r, _ in R) + " \\\\")
    g = [np.mean([elos(v, "8M", r).mean() - elos(v, "8M").mean() for v in ["A", "B", "C_STAB", "PRINC_SP"]]) for r, _ in R[1:]]
    L.append("\\midrule\ngain moyen & --- & " + " & ".join(f"${x:+.0f}$" for x in g) + " \\\\")
    (RACINE / "rapport" / "tableau_mcts.tex").write_text("\n".join(L) + "\n")
    # chiffres cités dans le texte
    C = dict(nb_parties=NB_PARTIES, nb_joueurs=NB_JOUEURS, nb_parties_az=NB_PARTIES_AZ, nb_joueurs_az=NB_JOUEURS_AZ,
             **{f"base_{k}": round(v) for k, v in BASES.items()})
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        for suf, lab in [("", "ppo"), ("_AZ", "az")]:
            C[f"az_{v}_{lab}"] = round(np.mean([EAZ[f"{v}{suf}_s{s}@8M"]["elo"] for s in GRAINES]))
    (RACINE / "rapport" / "chiffres.json").write_text(json.dumps(C, indent=1))
    print(json.dumps(C, indent=1))


if __name__ == "__main__":
    fig_appariements()
    fig_courbes()
    fig_elo_budget()
    fig_mcts()
    fig_az()
    tableaux()
    print("figures ->", FIG)


# ------------------------------------------------------------------ taux de victoire bruts (parties du tournoi)
def taux_bruts():
    R = json.loads((RUNS / "tournoi" / "resultats.json").read_text())
    noms = R["noms"]
    idx = {n: k for k, n in enumerate(noms)}
    tot = {}
    for i, j, v, n, d in R["resultats"]:
        for a, b, w, l in ((i, j, v, d), (j, i, d, v)):
            t = tot.setdefault((noms[a], noms[b]), np.zeros(3))
            t += (w, n, l)

    def vnd(v, adv, point="8M", suf=""):
        t = sum(tot.get((f"{v}_s{s}@{point}{suf}", adv), np.zeros(3)) for s in GRAINES)
        return 100 * t / t.sum(), int(t.sum())

    L, C = [], {}
    for v in VERSIONS:
        cells = []
        for adv in ["glouton", "minimax2", "pgx"]:
            p, n = vnd(v, adv)
            cells.append(f"{p[0]:.0f} / {p[1]:.0f} / {p[2]:.0f}")
            C[f"{v}_{adv}"] = [round(x) for x in p] + [n]
        L.append(f"{TEX[v]} & " + " & ".join(cells) + " \\\\")
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        for adv in ["pgx", "pgx_mcts8", "pgx_mcts32"]:
            p, n = vnd(v, adv, suf="+M32x8")
            C[f"{v}+M32x8_{adv}"] = [round(x) for x in p] + [n]
    (RACINE / "rapport" / "tableau_vnd.tex").write_text("\n".join(L) + "\n")
    (RACINE / "rapport" / "taux.json").write_text(json.dumps(C, indent=0))
    for k, x in C.items():
        print(k, x)


if __name__ == "__main__":
    taux_bruts()


# ------------------------------------------------------------------ campagne CPU (annexe)
DESC_CPU = {
    "A": "self-play", "B": "self-play + 25\\,\\% contre 16 sauvegardes (uniforme)", "B50": "self-play + 50\\,\\% contre les sauvegardes",
    "BPFSP": "SP\\_SAUV, sauvegardes tirés en PFSP", "AZ": "SP + 2 blocs sur 16 contre le modèle de Pgx$^\\dagger$",
    "BAZ": "SP\\_SAUV + 2 blocs contre le modèle de Pgx$^\\dagger$", "PRINC": "principal + 3 aides copiés du principal, pool PFSP",
    "PRINCN": "principal + 3 aides neufs (réinit. tous les 1,5\\,M)", "PRINC2": "principal + 2 aides, plus de self-play",
    "PRINCMIX": "principal + 2 aides copiés + 1 aide neuf", "LIGUE": "2 principaux + 1 aide chacun, pool PFSP",
    "C": "population de 4 (dérangements)", "CENT": "POP, entropie 0,02", "C_MB": "POP, mini-lots de 512",
    "C_PBT": "POP + PBT (le dernier copie le premier)", "C_ADAPT": "POP, moitié self-play donnée aux perdants",
    "C_MOY": "POP + moyenne douce des poids (5\\,\\%)", "C_EMA": "POP + rappel vers sa propre moyenne glissante",
    "C_STAB": "POP + MB + PBT + ADAPT + MOY", "C_STAB_SM": "POP\\_STAB sans la moyenne douce",
    "HOF": "population de 4 + pool commun (hall of fame)", "HOF2": "HOF à 2 membres", "HOF_STAB": "HOF + mini-lots, PBT, moyenne",
    "PFSP": "population de 4, moitié contre le pool (PFSP)", "STYLES": "HOF, entropie différente par membre",
    "MIX": "4 membres : self-play, membres et pool", "MIX2": "MIX à 2 membres", "SCHED": "self-play de 75\\,\\% à 25\\,\\%, puis pool",
}


def tableau_cpu():
    b = json.loads((RACINE / "experiences" / "kaggle" / "bilan.json").read_text())
    g = {}
    for v in b.values():
        if v["budget"] == 6e6 and v["var"] in DESC_CPU:
            g.setdefault(v["var"], []).append(v)
    L = []
    for var, R in sorted(g.items(), key=lambda x: -np.mean([v["pgx"] for v in x[1]])):
        c = [100 * np.mean([v[k] for v in R]) for k in ["aleatoire", "glouton", "pgx", "vs_exploiteur"]]
        L.append(f"{N(var).replace('_', chr(92) + '_')} & {DESC_CPU[var]} & {len(R)} & " + " & ".join(f"{x:.0f}" for x in c) + " \\\\")
    (RACINE / "rapport" / "tableau_cpu.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    tableau_cpu()


# ================================================================== figures du récit (rapport final v2)
def fig_plateau():
    """Position initiale des échecs de Gardner (5x5)."""
    fig, ax = plt.subplots(figsize=(1.75, 1.75))
    rangee = ["♜", "♞", "♝", "♛", "♚"]
    for x in range(5):
        for y in range(5):
            ax.add_patch(plt.Rectangle((x, y), 1, 1, color="#d9c7a6" if (x + y) % 2 else "#a77d55", lw=0))
        for y, p in [(4, rangee[x]), (3, "♟"), (1, "♟"), (0, rangee[x])]:
            blanc = y < 2
            ax.text(x + .5, y + .47, p, ha="center", va="center", fontsize=15, family="DejaVu Sans",
                    color="white" if blanc else "black",
                    path_effects=[matplotlib.patheffects.withStroke(linewidth=1.1, foreground="black")] if blanc else None)
    for k in range(5):
        ax.text(k + .5, -.28, "abcde"[k], ha="center", va="center", fontsize=6.5, color="#555")
        ax.text(-.25, k + .5, str(k + 1), ha="center", va="center", fontsize=6.5, color="#555")
    ax.set_xlim(-.45, 5)
    ax.set_ylim(-.5, 5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(FIG / "plateau.pdf")
    plt.close(fig)


def cpu(var):
    b = json.loads((RACINE / "experiences" / "kaggle" / "bilan.json").read_text())
    R = [v for v in b.values() if v["budget"] == 6e6 and v["var"] == var]
    return {k: 100 * np.mean([v[k] for v in R]) for k in ["glouton", "pgx"]}, len(R)


def fig_etapes12():
    """(a) A contre C et ses membres ; (b) les correctifs de C testés sur CPU ; (c) C_STAB."""
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.35), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    ax = axs[0]
    for a in range(4):
        x, y = courbe_glouton("C", 0, a)
        ax.plot(x, y, color=COUL["C"], lw=.7, alpha=.5, ls=(0, (2, 1.5)), label="membres de POP (graine 0)" if a == 0 else None)
    for v, lab in [("A", "SP (self-play)"), ("C", "POP (population, moyenne)")]:
        Y = np.array([courbe_glouton(v, s)[1] for s in GRAINES])
        x = courbe_glouton(v, 0)[0]
        ax.plot(x, Y.mean(0), color=COUL[v], label=lab)
        ax.fill_between(x, Y.mean(0) - Y.std(0, ddof=1), Y.mean(0) + Y.std(0, ddof=1), color=COUL[v], alpha=.12, lw=0)
    ax.set_title("(a) SP et POP", loc="left")
    ax.set_ylabel("score contre le glouton")
    # (b) correctifs
    ax = axs[1]
    vs = ["C", "C_MB", "C_PBT", "C_ADAPT", "C_MOY", "C_STAB", "A"]
    lab = ["POP", "+MB", "+PBT", "+ADAPT", "+MOY", "STAB", "SP"]
    g = [cpu(v)[0] for v in vs]
    x = np.arange(len(vs))
    ax.bar(x - .2, [d["glouton"] for d in g], .38, color="#9db8d9", label="contre le glouton")
    ax.bar(x + .2, [d["pgx"] for d in g], .38, color="#1f5aa6", label="contre Pgx")
    for i in (5,):
        ax.axvspan(i - .5, i + .5, color=COUL["C_STAB"], alpha=.1, lw=0)
    ax.set_xticks(x, lab, fontsize=6.3, rotation=35)
    ax.set_ylabel("victoires (%)")
    ax.set_ylim(0, 85)
    ax.set_title("(b) correctifs (essais, 6 M)", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    # (c) Elo selon le budget
    ax = axs[2]
    for k, v in enumerate(["A", "C", "C_STAB"]):
        M = np.array([elos(v, f"{b}M") for b in BUDGETS])
        ax.errorbar(np.array(BUDGETS) * (1 + (k - 1) * .03), M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v],
                    marker="o", ms=3, capsize=2, lw=1.3, elinewidth=.8, label=N(v))
    ax.axhline(BASES["glouton"], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.text(8.6, BASES["glouton"], "glouton", fontsize=6, color="#666", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups)")
    ax.set_ylabel("Elo")
    ax.set_title("(c) Elo selon le budget", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    for ax in (axs[0],):
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_ylim(0, 1)
        ax.set_xlabel("demi-coups (millions)")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=.9, fontsize=6.5)
    for ax in axs:
        ax.grid(alpha=.2, lw=.5, axis="y")
    fig.tight_layout(w_pad=.6)
    fig.savefig(FIG / "etapes12.pdf")
    plt.close(fig)


PART = {"A": 100, "B": 88, "C": 25, "C_STAB": 25, "PRINC": 75, "PRINCN": 75, "PRINC2": 81, "PRINC_SP": 81,
        "PRINC_AIDES": 50}


def fig_etapes34():
    """(a) Elo selon le budget : A, C_STAB, B, PRINC_SP ; (b) Elo à 8 M selon la part des données rho."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axs[0]
    vs = ["A", "C_STAB", "B", "PRINC_SP", "C"]
    for k, v in enumerate(vs):
        M = np.array([elos(v, f"{b}M") for b in BUDGETS])
        dx = 1 + (k - 2) * .025
        ax.errorbar(np.array(BUDGETS) * dx, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="o", ms=3,
                    capsize=2, lw=1.3, elinewidth=.8, label=N(v))
    for b in ("glouton", "pgx"):
        ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.text(1.02, BASES["glouton"], "glouton", transform=ax.get_yaxis_transform(), fontsize=6.5, color="#666", va="center")
    ax.text(1.02, BASES["pgx"], "Pgx", transform=ax.get_yaxis_transform(), fontsize=6.5, color="#666", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups, tous joueurs)")
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.set_title("(a) Elo selon le budget", loc="left")
    ax.grid(alpha=.2, lw=.5)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    ax = axs[1]
    jit = {"PRINC": -1.2, "PRINCN": 1.2, "PRINC2": -1.2, "PRINC_SP": 1.2}
    pos = {"PRINC": (50, 500), "PRINCN": (95, 455), "PRINC2": (52, 548), "PRINC_SP": (60, 605), "B": (96, 628),
           "A": (103, 500), "C_STAB": (37, 465), "C": (34, 244), "PRINC_AIDES": (66, 375)}
    for v in VERSIONS:
        e = elos(v)
        x = PART[v] + jit.get(v, 0)
        ax.errorbar(x, e.mean(), yerr=e.std(ddof=1), color=COUL[v], marker="o", ms=4, capsize=2, elinewidth=.8)
        tx, ty = pos[v]
        ax.annotate(N(v), (x, e.mean()), (tx, ty), fontsize=6.5, color=COUL[v], ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=COUL[v], lw=.5, shrinkA=0, shrinkB=3)
                    if abs(tx - x) > 6 or abs(ty - e.mean()) > 30 else None)
    ax.set_ylim(180, 650)
    ax.axhline(BASES["pgx"], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(15, 112)
    ax.set_xlabel(r"part des données de l'agent évalué $\rho$ (%)")
    ax.set_title("(b) Elo à 8 M selon $\\rho$", loc="left")
    ax.grid(alpha=.2, lw=.5)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIG / "etapes34.pdf")
    plt.close(fig)


def fig_echelle():
    """Échelle Elo verticale : références à gauche, nos agents (moyenne sur 5 graines, 8 M) à droite."""
    refs = [("aléatoire", "aleatoire"), ("glouton", "glouton"), ("Pgx, réseau seul", "pgx"),
            ("minimax prof. 2", "minimax2"), ("Pgx + 8 simulations", "pgx_mcts8"), ("Pgx + 32 simulations", "pgx_mcts32")]
    G = [(n, BASES[k], "#777") for n, k in refs]
    D = [(N(v), elos(v).mean(), COUL[v]) for v in ["C", "C_STAB", "A", "B"]]
    D += [("SP + recherche (16, 8)", elos("A", "8M", "+M16x8").mean(), COUL["A"]),
          ("SP + recherche (32, 8)", elos("A", "8M", "+M32x8").mean(), COUL["A"])]

    def ecarter(L, gap=34):
        L = sorted(L, key=lambda p: p[1])
        y = [p[1] for p in L]
        for _ in range(200):
            for k in range(1, len(y)):
                if y[k] - y[k - 1] < gap:
                    m = (y[k] + y[k - 1]) / 2
                    y[k - 1], y[k] = m - gap / 2, m + gap / 2
        return [(n, e, c, yy) for (n, e, c), yy in zip(L, y)]
    fig, ax = plt.subplots(figsize=(3.2, 3.3))
    ax.plot([0, 0], [-30, 930], color="#444", lw=.8)
    for cote, L in ((-1, G), (1, D)):
        for n, e, c, yy in ecarter(L):
            ax.plot([0], [e], "o", color=c, ms=4, zorder=3)
            ax.plot([0, cote * .25, cote * .4], [e, yy, yy], color=c, lw=.5)
            ax.text(cote * .45, yy, f"{n}  {e:.0f}" if cote > 0 else f"{e:.0f}  {n}", ha="left" if cote > 0 else "right",
                    va="center", fontsize=6.8, color=c)
    ax.text(-.45, 960, "références", ha="right", fontsize=7, color="#444", style="italic")
    ax.text(.45, 960, "nos agents (8 M, 5 graines)", ha="left", fontsize=7, color="#444", style="italic")
    ax.set_xlim(-2.1, 2.3)
    ax.set_ylim(-60, 1000)
    ax.axis("off")
    fig.savefig(FIG / "echelle.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401
    fig_plateau()
    fig_etapes12()
    fig_etapes34()
    fig_echelle()


# ------------------------------------------------------------------ schémas d'appariement, section par section
TYPES = {"sp": ("self-play", "#1f5aa6"), "mm": ("entre deux membres", "#c0392b"),
         "pool": ("contre une sauvegarde", "#e9a23b"), "aide": ("principal contre un aide", "#8e44ad"),
         "spm": ("self-play (membres qui perdent)", "#7fb0e6")}
COMP = {"A": [("sp", 16)], "B": [("sp", 12), ("pool", 4)], "C": [("mm", 16)], "C_STAB": [("mm", 8), ("spm", 8)],
        "PRINC": [("sp", 8), ("pool", 2), ("aide", 6)], "PRINCN": [("sp", 8), ("pool", 2), ("aide", 6)],
        "PRINC2": [("sp", 10), ("pool", 2), ("aide", 4)], "PRINC_SP": [("sp", 10), ("aide", 6)],
        "PRINC_AIDES": [("aide", 16)]}
NB_RES = {"A": 1, "B": 1, "C": 4, "C_STAB": 4, "PRINC": 4, "PRINCN": 4, "PRINC2": 3, "PRINC_SP": 4, "PRINC_AIDES": 5}


def fig_blocs(nom, vs):
    """Composition des 16 blocs d'une itération pour les versions vs (une ligne par version)."""
    types = [t for t in TYPES if any(t == c for v in vs for c, _ in COMP[v])]
    h = .3 * len(vs) + .55
    fig, ax = plt.subplots(figsize=(5.0, h))
    for i, v in enumerate(vs):
        y = len(vs) - 1 - i
        x = 0
        for t, k in COMP[v]:
            for _ in range(k):
                ax.add_patch(plt.Rectangle((x + .06, y + .12), .88, .76, color=TYPES[t][1], lw=0))
                x += 1
        ax.text(-.3, y + .5, N(v), ha="right", va="center", fontsize=8)
        ax.text(17.2, y + .5, f"{NB_RES[v]}", ha="center", va="center", fontsize=8)
        ax.text(19.4, y + .5, f"{PART[v]} %", ha="center", va="center", fontsize=8)
    ax.text(17.2, len(vs) + .15, "réseaux", ha="center", fontsize=6.5, color="#444")
    ax.text(19.4, len(vs) + .15, r"$\rho$", ha="center", fontsize=8, color="#444")
    ax.set_xlim(-3.4, 20.4)
    ax.set_ylim(-.15, len(vs) + .7)
    ax.axis("off")
    hd = [plt.Rectangle((0, 0), 1, 1, color=TYPES[t][1]) for t in types]
    ax.legend(hd, [TYPES[t][0] for t in types], ncol=min(3, len(types)), loc="upper center",
              bbox_to_anchor=(.45, .02 if len(vs) > 1 else -.05), frameon=False, handlelength=1, columnspacing=1,
              fontsize=7)
    fig.savefig(FIG / f"blocs_{nom}.pdf")
    plt.close(fig)


def fig_iteration():
    """Une itération = 16 blocs de 32 parties qui avancent de 32 demi-coups, puis mise à jour ; ~490 fois."""
    fig, ax = plt.subplots(figsize=(5.6, 1.8))
    for r, (lab, y) in enumerate([("itération 1", 2), ("itération 2", 1), ("itération 490", -.9)]):
        for b in range(16):
            ax.add_patch(plt.Rectangle((b + .06, y + .12), .88, .76, color="#c9d3df", lw=0))
        ax.text(-.3, y + .5, lab, ha="right", va="center", fontsize=7.5)
        ax.text(16.3, y + .5, "→ mise à jour PPO", ha="left", va="center", fontsize=7, color="#444")
    for yy in (.15, .4, .65):
        ax.plot([8, -1.6], [yy, yy], ".", color="#666", ms=2)
    ax.annotate("", (0.06, 3.15), (.94, 3.15), arrowprops=dict(arrowstyle="<->", lw=.6, color="#444"))
    ax.text(.5, 3.3, "1 bloc = 32 parties", ha="left", va="bottom", fontsize=6.8, color="#444")
    ax.annotate("", (0.06, 3.15) , (15.94, 3.15), arrowprops=dict(arrowstyle="-", lw=0))
    ax.text(8, 3.3, "512 parties en parallèle, qui avancent chacune de 32 demi-coups", ha="left", va="bottom",
            fontsize=6.8, color="#444")
    ax.set_xlim(-3.6, 21.5)
    ax.set_ylim(-1, 3.8)
    ax.axis("off")
    fig.savefig(FIG / "iteration.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_iteration()
    fig_blocs("etape1", ["A", "C"])
    fig_blocs("etape2", ["C", "C_STAB"])
    fig_blocs("etape3", ["A", "B"])
    fig_blocs("etape4", ["PRINC_AIDES", "PRINC", "PRINCN", "PRINC2", "PRINC_SP"])


# ------------------------------------------------------------------ étape 1 et étape 2 séparées
def representant(v, s):
    return json.load(open(dossier(v, s) + "/resume.json"))["representant"]


def fig_membres_pop():
    """Étape 1 : les quatre membres de POP, graine par graine, contre la moyenne de SP."""
    fig, axs = plt.subplots(1, 5, figsize=(6.6, 1.75), sharey=True)
    Ysp = np.array([courbe_glouton("A", s)[1] for s in GRAINES])
    xsp = courbe_glouton("A", 0)[0]
    for s, ax in zip(GRAINES, axs):
        ax.plot(xsp, Ysp.mean(0), color=COUL["A"], lw=1.2, ls=(0, (3, 1.5)), label="SP (moyenne)")
        r = representant("C", s)
        for a in range(4):
            x, y = courbe_glouton("C", s, a)
            ax.plot(x, y, color=COUL["C"], lw=1.5 if a == r else .8, alpha=1 if a == r else .55,
                    label="membre évalué" if a == r else ("autres membres" if a == (1 if r == 0 else 0) else None))
        ax.set_title(f"graine {s}", fontsize=8)
        ax.set_xticks([0, 4, 8])
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2, lw=.5)
    axs[0].set_ylabel("score contre\nle glouton")
    axs[2].set_xlabel("demi-coups d'entraînement (millions, tous joueurs)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, 1.1), ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(w_pad=.4)
    fig.savefig(FIG / "etape1.pdf")
    plt.close(fig)


def fig_etape2():
    """Étape 2 : (a) correctifs seuls puis ensemble ; (b) membres de POP_STAB ; (c) Elo selon le budget."""
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axs[0]
    vs = ["C", "C_MB", "C_PBT", "C_ADAPT", "C_MOY", "C_STAB", "A"]
    lab = ["POP", "+MB", "+PBT", "+ADAPT", "+MOY", "STAB", "SP"]
    g = [cpu(v)[0] for v in vs]
    x = np.arange(len(vs))
    ax.bar(x - .2, [d["glouton"] for d in g], .38, color="#9db8d9", label="contre le glouton")
    ax.bar(x + .2, [d["pgx"] for d in g], .38, color="#1f5aa6", label="contre Pgx")
    ax.axvspan(4.5, 5.5, color=COUL["C_STAB"], alpha=.1, lw=0)
    ax.set_xticks(x, lab, fontsize=6.3, rotation=35)
    ax.set_ylabel("victoires (%)")
    ax.set_ylim(0, 85)
    ax.set_title("(a) correctifs (essais, 6 M)", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    ax = axs[1]
    r = representant("C_STAB", 0)
    for a in range(4):
        xx, y = courbe_glouton("C_STAB", 0, a)
        ax.plot(xx, y, color=COUL["C_STAB"], lw=1.5 if a == r else .8, alpha=1 if a == r else .55)
    for a in range(4):
        xx, y = courbe_glouton("C", 0, a)
        ax.plot(xx, y, color=COUL["C"], lw=.6, alpha=.35, ls=(0, (2, 1.5)))
    ax.plot([], [], color=COUL["C_STAB"], label="membres de POP_STAB")
    ax.plot([], [], color=COUL["C"], alpha=.5, ls=(0, (2, 1.5)), label="membres de POP")
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(0, 1)
    ax.set_xlabel("demi-coups (millions)")
    ax.set_ylabel("score contre le glouton")
    ax.set_title("(b) membres (graine 0)", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=.9, fontsize=6.3)
    ax = axs[2]
    for k, v in enumerate(["A", "C", "C_STAB"]):
        M = np.array([elos(v, f"{b}M") for b in BUDGETS])
        ax.errorbar(np.array(BUDGETS) * (1 + (k - 1) * .03), M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v],
                    marker="o", ms=3, capsize=2, lw=1.3, elinewidth=.8, label=N(v))
    ax.axhline(BASES["glouton"], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups)")
    ax.set_ylabel("Elo")
    ax.set_title("(c) Elo selon le budget", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    for ax in axs:
        ax.grid(alpha=.2, lw=.5, axis="y")
    fig.tight_layout(w_pad=.6)
    fig.savefig(FIG / "etape2.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_membres_pop()
    fig_etape2()


# ------------------------------------------------------------------ Elo selon le budget, par étape
def fig_elo_etape(nom, vs, taille=(3.3, 2.3)):
    fig, ax = plt.subplots(figsize=taille)
    for k, v in enumerate(vs):
        M = np.array([elos(v, f"{b}M") for b in BUDGETS])
        dx = 1 + (k - (len(vs) - 1) / 2) * .025
        ref = v == "A"
        ax.errorbar(np.array(BUDGETS) * dx, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="o", ms=3,
                    capsize=2, lw=1.1 if ref else 1.4, elinewidth=.8, ls=(0, (3, 1.5)) if ref else "-",
                    label=N(v) + (" (référence)" if ref else ""))
    for b, lab in (("glouton", "glouton"), ("pgx", "Pgx")):
        ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.text(1.02, BASES[b], lab, transform=ax.get_yaxis_transform(), fontsize=6.5, color="#666", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups, tous joueurs)")
    ax.set_ylabel("Elo")
    ax.grid(alpha=.2, lw=.5)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    fig.savefig(FIG / f"elo_{nom}.pdf")
    plt.close(fig)


def fig_rho():
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    jit = {"PRINC": -1.2, "PRINCN": 1.2, "PRINC2": -1.2, "PRINC_SP": 1.2}
    pos = {"PRINC": (50, 500), "PRINCN": (95, 455), "PRINC2": (52, 548), "PRINC_SP": (60, 605), "B": (96, 628),
           "A": (103, 500), "C_STAB": (37, 465), "C": (36, 244), "PRINC_AIDES": (68, 375)}
    for v in VERSIONS:
        e = elos(v)
        x = PART[v] + jit.get(v, 0)
        ax.errorbar(x, e.mean(), yerr=e.std(ddof=1), color=COUL[v], marker="o", ms=4, capsize=2, elinewidth=.8)
        tx, ty = pos[v]
        ax.annotate(N(v), (x, e.mean()), (tx, ty), fontsize=6.3, color=COUL[v], ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=COUL[v], lw=.5, shrinkA=0, shrinkB=3)
                    if abs(tx - x) > 6 or abs(ty - e.mean()) > 30 else None)
    ax.axhline(BASES["pgx"], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.set_ylim(180, 650)
    ax.set_xlim(15, 114)
    ax.set_xlabel(r"part des données de l'agent évalué $\rho$ (%)")
    ax.set_ylabel("Elo à 8 M")
    ax.grid(alpha=.2, lw=.5)
    fig.savefig(FIG / "rho.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_elo_etape("etape3", ["A", "B"], (3.3, 2.2))
    fig_elo_etape("etape4", ["A", "PRINC_AIDES", "PRINC", "PRINCN", "PRINC2", "PRINC_SP"], (3.6, 2.5))
    fig_rho()


# ------------------------------------------------------------------ AlphaZero seul
def fig_az_seul():
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for k, v in enumerate(["A", "B", "C", "C_STAB", "PRINC_SP"]):
        M = np.array([[EF[f"{v}_AZ_s{s}@{b}M"]["elo"] for s in GRAINES] for b in BUDGETS])
        dx = 1 + (k - 2) * .025
        ax.errorbar(np.array(BUDGETS) * dx, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="s", ms=3,
                    capsize=2, lw=1.4, elinewidth=.8, label=N(v) + " (AlphaZero)")
    ax.axhline(EF["glouton"]["elo"], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    ax.text(1.02, EF["glouton"]["elo"], "glouton", transform=ax.get_yaxis_transform(), fontsize=6.5, color="#666",
            va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups, tous joueurs)")
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.grid(alpha=.2, lw=.5)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    fig.savefig(FIG / "az_seul.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_az_seul()


# ------------------------------------------------------------------ échelle Elo : versions x budgets
def fig_echelle_versions():
    """Échelle commune aux deux tournois (PPO, AlphaZero et recherche) ; étoile : réseau à 8 M + recherche de 8 sim."""
    groupes = [("PPO", ["A", "B", "C", "C_STAB", "PRINC_SP"], ""), ("AlphaZero", ["A", "B", "C", "C_STAB", "PRINC_SP"], "_AZ")]
    bleus = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    B = {b: EF[b]["elo"] for b in ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8"]}
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    i, ticks, labs, bornes = 0, [], [], []
    for g, (algo, vs, suf) in enumerate(groupes):
        if g:
            i += .6
        debut = i
        for v in vs:
            if len(ticks) % 2:
                ax.axvspan(i - .5, i + .5, color="#f2f2f2", lw=0, zorder=0)
            M = np.array([elos(v + suf, f"{b}M", T=EF) for b in BUDGETS])
            x = i - .3 + np.arange(4) * .16
            ax.plot(x, M.mean(1), color="#9aa8b8", lw=.7, zorder=1)
            for k in range(4):
                ax.errorbar(x[k], M[k].mean(), yerr=M[k].std(ddof=1), color=bleus[k], marker="o", ms=3.6, capsize=1.8,
                            elinewidth=.9, mec="white", mew=.5, zorder=2,
                            label=f"{BUDGETS[k]} M" if not ticks else None)
            ax.text(x[3] - .07, M[3].mean() + 8, f"{M[3].mean():.0f}", fontsize=6.0, color=bleus[3], va="bottom",
                    ha="right", fontweight="bold")
            # PPO : 8 simulations sur 8 candidats (premier tournoi) ; AlphaZero : 8 sur 16 (défaut de mctx, second)
            fin = "@8M+MCTS8" if suf else "@8M+M8x8"
            r = [EF[n]["elo"] for n in EF if n.startswith(f"{v}{suf}_s") and n.endswith(fin)]
            xs = x[3] + .2
            if len(r) == 5:
                ax.errorbar(xs, np.mean(r), yerr=np.std(r, ddof=1), color="#d4a017", marker="*",
                            ms=7, capsize=1.8, elinewidth=.9, mec="#7a5c00", mew=.4, zorder=3,
                            label="8 M + recherche (8 sim.)" if not ticks else None)
            ticks.append(i); labs.append(N(v))
            i += 1
        bornes.append((debut, i - 1, algo))
    for b, lab in [("aleatoire", "aléatoire"), ("glouton", "glouton"), ("pgx", "Pgx"), ("minimax2", "minimax 2"),
                   ("pgx_mcts8", "Pgx + 8 sim.")]:
        ax.hlines(B[b], -.6, i - .5, color="#c0392b", lw=.6, ls=(0, (4, 3)), zorder=0, alpha=.7)
        ax.text(i - .42, B[b] + (9 if b == "minimax2" else (-9 if b == "pgx" else 0)),
                f"{lab}  {B[b]:.0f}", fontsize=6.3, color="#c0392b", va="center", ha="left")
    ax.set_xticks(ticks, labs, fontsize=6.6, rotation=20)
    for d, f, algo in bornes:
        ax.annotate("", xy=(d - .4, -.2), xytext=(f + .4, -.2), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color="#444", lw=.8), annotation_clip=False)
        ax.text((d + f) / 2, -.25, algo, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
                fontweight="bold", color="#444")
    ax.set_xlim(-.6, i + .9)
    ax.set_ylim(-30, 900)
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.grid(alpha=.2, lw=.5, axis="y")
    ax.legend(title="budget d'entraînement", title_fontsize=6.5, loc="upper left", ncol=5, frameon=True,
              facecolor="white", edgecolor="none", fontsize=6.3, handletextpad=.2, columnspacing=.8)
    fig.savefig(FIG / "echelle_versions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_echelle_versions()


# ------------------------------------------------------------------ AlphaZero : croisement des tailles de mini-lots
def fig_mb_az():
    """SP et POP avec AlphaZero, mini-lots de 2048 et de 512 ; POP_STAB (512). Échelle commune (elo_fusion + placement)."""
    E = {n: d["elo"] for n, d in EF.items()}
    series = [("A_AZ", "A", "--", "SP, mini-lots 2048"), ("A_AZ_MB", "A", "-", "SP, mini-lots 512"),
              ("C_AZ", "C", "--", "POP, mini-lots 2048"), ("C_MB_AZ", "C", "-", "POP, mini-lots 512"),
              ("C_STAB_AZ", "C_STAB", "-", "POP_STAB (mini-lots 512)")]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k, (v, c, ls, lab) in enumerate(series):
        M = np.array([[E[f"{v}_s{s}@{b}M"] for s in GRAINES] for b in BUDGETS])
        dx = 1 + (k - 2) * .02
        ax.errorbar(np.array(BUDGETS) * dx, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[c], ls=ls, marker="o",
                    mfc=COUL[c] if ls == "-" else "white", ms=3.2, capsize=2, lw=1.3, elinewidth=.8, label=lab)
    for b, lab in (("glouton", "glouton"), ("pgx", "Pgx")):
        ax.axhline(E[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.text(1.02, E[b], lab, transform=ax.get_yaxis_transform(), fontsize=6.5, color="#666", va="center")
    ax.grid(alpha=.2, lw=.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{b} M" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("budget (demi-coups, tous joueurs)")
    ax.set_ylabel("Elo (AlphaZero, réseau seul)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.2)
    fig.savefig(FIG / "mb_az.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_mb_az()
