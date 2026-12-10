"""Figures et tableaux du rapport final (rapport/rapport.tex).

    python3 rapport/figures.py          # écrit rapport/fig/*.pdf et rapport/tableaux.tex

Données : 3_versions_gpu/resultats et 6_alphazero/resultats (journaux d'entraînement GPU), 4_tournoi_elo/resultats
(tournois Elo), 2_campagne_cpu/resultats/bilan.json (campagne CPU).
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from outils.chemins import CAMPAGNE_CPU, RACINE, TOURNOI, taches

RESULTATS_TOURNOI = TOURNOI / "resultats"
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
        "PRINCN": "#a77bd6", "PRINC2": "#8e44ad", "PRINC_SP": "#d64f9a", "PRINC_AIDES": "#7f7f7f"}
TEX = {v: v.replace("_", r"\_") for v in VERSIONS}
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
    e = json.loads((RESULTATS_TOURNOI / fichier).read_text())
    return {n: dict(elo=e["elo"][k], bas=e["bas"][k], haut=e["haut"][k]) for k, n in enumerate(e["noms"])}, \
        int(sum(e["parties"]) // 2), len(e["noms"])


# Deux modes. Par défaut (rapport.tex actuel) : rien ne change, deux tournois, fichiers d'origine.
# ECHELLE=fusion (rapport_propose.tex, revue) : une seule échelle. Les deux tournois partagent leurs 266 584 premières
# parties ; 4_tournoi_elo/fusion_tournois.py les réunit. Les sorties portent alors le suffixe « _fusion » et
# n'écrasent aucun fichier existant.
import os
FUSION = os.environ.get("ECHELLE") == "fusion"
SUF = "_fusion" if FUSION else ""
if FUSION:
    E, NB_PARTIES, NB_JOUEURS = elo("elo_fusion.json")
    EAZ, NB_PARTIES_AZ, NB_JOUEURS_AZ = E, NB_PARTIES, NB_JOUEURS
else:
    E, NB_PARTIES, NB_JOUEURS = elo("elo.json")
    EAZ, NB_PARTIES_AZ, NB_JOUEURS_AZ = elo("elo_avec_az.json")
BASES = {b: E[b]["elo"] for b in ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8", "pgx_mcts32"]}


def elos(v, point="8M", suf="", T=E):
    return np.array([T[f"{v}_s{s}@{point}{suf}"]["elo"] for s in GRAINES])


def dossier(v, s):
    return taches(f"{v}_b8M_s{s}_gpu")[0]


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
        ax.text(-.3, y + .5, v, ha="right", va="center", fontsize=8)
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
    fig.savefig(FIG / f"appariements{SUF}.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2 : courbes d'entraînement
def fig_courbes():
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
    # (a) A contre C : chaque membre de la population C
    ax = axs[0]
    for a in range(4):
        x, y = courbe_glouton("C", 0, a)
        ax.plot(x, y, color=COUL["C"], lw=.7, alpha=.45, ls=(0, (2, 1.5)), label="membres de C (graine 0)" if a == 0 else None)
    for v in ["A", "C"]:
        Y = np.array([courbe_glouton(v, s)[1] for s in GRAINES])
        x = courbe_glouton(v, 0)[0]
        ax.plot(x, Y.mean(0), color=COUL[v], label=v + (" (représentant)" if v == "C" else ""))
        if v == "A": pass
    ax.set_title("(a) self-play contre population", loc="left")
    ax.set_ylabel("score contre le glouton")
    # (b) stabilisation
    for k, (ax, vs, titre) in enumerate([(axs[1], ["A", "C", "C_STAB"], "(b) stabiliser la population"),
                                         (axs[2], ["A", "B", "PRINC", "PRINC_SP", "PRINC_AIDES"], "(c) un agent principal")]):
        for v in vs:
            Y = np.array([courbe_glouton(v, s)[1] for s in GRAINES])
            x = courbe_glouton(v, 0)[0]
            ax.plot(x, Y.mean(0), color=COUL[v], label=v)
            ax.fill_between(x, Y.mean(0) - Y.std(0, ddof=1), Y.mean(0) + Y.std(0, ddof=1), color=COUL[v], alpha=.12, lw=0)
        ax.set_title(titre, loc="left")
    axs[1].set_xlabel("demi-coups d'entraînement (millions, tous joueurs confondus)")
    for ax in axs:
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2, lw=.5)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=.9, fontsize=6.8)
    fig.tight_layout(w_pad=.8)
    fig.savefig(FIG / f"courbes{SUF}.pdf")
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
                        capsize=2, lw=1.3, elinewidth=.8, label=v)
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
    fig.savefig(FIG / f"elo_budget{SUF}.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4 : recherche au moment de jouer
def fig_mcts():
    R = ["", "+M8x8", "+M16x8", "+M32x16", "+M32x8"]
    etiq = ["réseau\nseul", "(8, 8)", "(16, 8)", "(32, 16)", "(32, 8)"]
    vs = ["A", "B", "C_STAB", "PRINC_SP"]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for k, v in enumerate(vs):
        M = np.array([elos(v, "8M", r) for r in R])
        x = np.arange(len(R)) + (k - 1.5) * .1
        ax.errorbar(x, M.mean(1), yerr=M.std(1, ddof=1), color=COUL[v], marker="o", ms=3, capsize=2, lw=1.3,
                    elinewidth=.8, label=v)
    for b, lab in [("pgx", "Pgx"), ("pgx_mcts8", "Pgx\n$n{=}8$"), ("pgx_mcts32", "Pgx\n$n{=}32$"),
                   ("minimax2", "minimax 2")]:
        ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
        ax.text(4.35, BASES[b], lab, fontsize=6.5, color="#666", va="center", linespacing=.85)
    ax.set_xticks(range(len(R)), etiq)
    ax.set_xlim(-.3, 4.3)
    ax.set_ylabel("Elo à 8 M (aléatoire = 0)")
    ax.set_xlabel("recherche au moment de jouer $(n, m)$")
    ax.grid(alpha=.2, lw=.5, axis="y")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(FIG / f"mcts{SUF}.pdf")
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
                    label=v if meth == "PPO" else None)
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
    fig.savefig(FIG / f"az{SUF}.pdf")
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
            from scipy import stats
            pw = stats.ttest_ind(elos(v), a8, equal_var=False).pvalue   # Welch : le bootstrap à 5 graines est trop étroit
            d = f"${m:+.0f}$ \\textcolor{{gris}}{{[{lo:+.0f}, {hi:+.0f}]}}"
            if (pw < 0.05) if FUSION else (lo > 0 or hi < 0):    # fusion : gras selon Welch
                d = "\\textbf{" + d + "}"
        best = elos(v).max()
        L.append(f"{TEX[v]} & {part[v]}\\,\\% & " + " & ".join(cells) + f" & {d} \\\\")
    (RACINE / "rapport" / f"tableau_elo{SUF}.tex").write_text("\n".join(L) + "\n")
    # recherche au moment de jouer
    R = [("", "réseau seul"), ("+M8x8", "(8, 8)"), ("+M16x8", "(16, 8)"), ("+M32x16", "(32, 16)"), ("+M32x8", "(32, 8)")]
    L = []
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        L.append(f"{TEX[v]} & " + " & ".join(ms(elos(v, "8M", r)) for r, _ in R) + " \\\\")
    g = [np.mean([elos(v, "8M", r).mean() - elos(v, "8M").mean() for v in ["A", "B", "C_STAB", "PRINC_SP"]]) for r, _ in R[1:]]
    L.append("\\midrule\ngain moyen & --- & " + " & ".join(f"${x:+.0f}$" for x in g) + " \\\\")
    (RACINE / "rapport" / f"tableau_mcts{SUF}.tex").write_text("\n".join(L) + "\n")
    # chiffres cités dans le texte
    C = dict(nb_parties=NB_PARTIES, nb_joueurs=NB_JOUEURS, nb_parties_az=NB_PARTIES_AZ, nb_joueurs_az=NB_JOUEURS_AZ,
             **{f"base_{k}": round(v) for k, v in BASES.items()})
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        for suf, lab in [("", "ppo"), ("_AZ", "az")]:
            C[f"az_{v}_{lab}"] = round(np.mean([EAZ[f"{v}{suf}_s{s}@8M"]["elo"] for s in GRAINES]))
    (RACINE / "rapport" / f"chiffres{SUF}.json").write_text(json.dumps(C, indent=1))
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
    R = json.loads((RESULTATS_TOURNOI / "resultats.json").read_text())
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
    "A": "self-play", "B": "self-play + 25\\,\\% contre 16 instantanés (uniforme)", "B50": "self-play + 50\\,\\% contre les instantanés",
    "BPFSP": "B, instantanés tirés en PFSP", "AZ": "A + 2 blocs sur 16 contre le modèle de Pgx$^\\dagger$",
    "BAZ": "B + 2 blocs contre le modèle de Pgx$^\\dagger$", "PRINC": "principal + 3 aides copiés du principal, pool PFSP",
    "PRINCN": "principal + 3 aides neufs (réinit. tous les 1,5\\,M)", "PRINC2": "principal + 2 aides, plus de self-play",
    "PRINCMIX": "principal + 2 aides copiés + 1 aide neuf", "LIGUE": "2 principaux + 1 aide chacun, pool PFSP",
    "C": "population de 4 (dérangements)", "CENT": "C, entropie 0,02", "C_MB": "C, mini-lots de 512",
    "C_PBT": "C + PBT (le dernier copie le premier)", "C_ADAPT": "C, moitié self-play donnée aux perdants",
    "C_MOY": "C + moyenne douce des poids (5\\,\\%)", "C_EMA": "C + rappel vers sa propre moyenne glissante",
    "C_STAB": "C\\_MB + C\\_PBT + C\\_ADAPT + C\\_MOY", "C_STAB_SM": "C\\_STAB sans la moyenne douce",
    "HOF": "population de 4 + pool commun (hall of fame)", "HOF2": "HOF à 2 membres", "HOF_STAB": "HOF + mini-lots, PBT, moyenne",
    "PFSP": "population de 4, moitié contre le pool (PFSP)", "STYLES": "HOF, entropie différente par membre",
    "MIX": "4 membres : self-play, membres et pool", "MIX2": "MIX à 2 membres", "SCHED": "self-play de 75\\,\\% à 25\\,\\%, puis pool",
}


def tableau_cpu():
    b = json.loads((CAMPAGNE_CPU / "resultats" / "bilan.json").read_text())
    g = {}
    for v in b.values():
        if v["budget"] == 6e6 and v["var"] in DESC_CPU:
            g.setdefault(v["var"], []).append(v)
    L = []
    for var, R in sorted(g.items(), key=lambda x: -np.mean([v["pgx"] for v in x[1]])):
        c = [100 * np.mean([v[k] for v in R]) for k in ["aleatoire", "glouton", "pgx", "vs_exploiteur"]]
        L.append(f"{var.replace('_', chr(92) + '_')} & {DESC_CPU[var]} & {len(R)} & " + " & ".join(f"{x:.0f}" for x in c) + " \\\\")
    (RACINE / "rapport" / "tableau_cpu.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    tableau_cpu()


# ------------------------------------------------------------------ figure 6 : Elo selon les données propres à l'agent (T4)
def rho_mesure(v):
    """Part moyenne des transitions qui entraînent l'agent évalué (représentant final), mesurée dans les journaux,
    moyenne sur les graines (16 384 transitions par itération)."""
    r = []
    for s in GRAINES:
        d = dossier(v, s)
        rep = json.load(open(d + "/resume.json")).get("representant", 0)
        it = [json.loads(l) for l in open(d + "/journal.jsonl") if l.startswith('{"type": "iter"')]
        r.append(np.mean([x["agents"][rep]["nb_trans"] for x in it]) / 16384)
    return float(np.mean(r))


def biais_selection(v):
    """Écart d'Elo entre le représentant et la moyenne des 4 membres, estimé par Bradley-Terry sur le round-robin
    interne de fin de run (128 parties par paire). Mesuré sur les parties mêmes qui ont servi à choisir : il
    surestime l'avantage réel (malédiction du vainqueur) et sert de borne haute du biais de sélection."""
    from outils.elo import bradley_terry
    ecarts = []
    for s in GRAINES:
        r = json.load(open(dossier(v, s) + "/resume.json"))
        S, n = np.zeros((4, 4)), np.zeros((4, 4))
        for k, x in r["round_robin"].items():
            a, b = map(int, k.split("|"))
            S[a, b] += 128 * x["score"]; S[b, a] += 128 * (1 - x["score"]); n[a, b] = n[b, a] = 128
        R = bradley_terry(S, n, 0)
        ecarts.append(R[r["representant"]] - R.mean())
    return float(np.mean(ecarts)), float(np.std(ecarts, ddof=1))


def donnees_propres():
    """Elo à chaque sauvegarde en fonction de rho * budget ; écart à la courbe de A interpolée (en log2 des données)
    là où rho * budget est dans [1 M, 8 M] (pas d'extrapolation)."""
    xa = np.log2(BUDGETS)
    ya = np.array([elos("A", f"{b}M").mean() for b in BUDGETS])
    res = {}
    for v in VERSIONS:
        rho = rho_mesure(v)
        pts = []
        for b in BUDGETS:
            e = elos(v, f"{b}M")
            x = rho * b
            ref = float(np.interp(np.log2(x), xa, ya)) if 1 - 1e-9 <= x <= 8 + 1e-9 else None
            pts.append(dict(budget=b, donnees=x, elo=float(e.mean()), et=float(e.std(ddof=1)),
                            ecart_A=None if ref is None else float(e.mean() - ref)))
        res[v] = dict(rho=rho, points=pts)
    return res


def fig_rho():
    D = donnees_propres()
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for v in VERSIONS:
        x = np.array([p["donnees"] for p in D[v]["points"]])
        y = np.array([p["elo"] for p in D[v]["points"]])
        s = np.array([p["et"] for p in D[v]["points"]])
        sel = v in ("C", "C_STAB")
        ax.errorbar(x, y, yerr=s, color=COUL[v], marker="s" if sel else "o", ms=3, capsize=1.5,
                    lw=2.2 if v == "A" else 1.1, elinewidth=.6, ls="--" if sel else "-", zorder=3 if v == "A" else 2,
                    label=f"{v} ($\\rho$={100 * D[v]['rho']:.0f} %)")
    for b in ("glouton", "pgx", "minimax2"):
        ax.axhline(BASES[b], color="#999", lw=.7, ls=(0, (4, 3)), zorder=0)
    tracer_base(ax, BASES)
    ax.set_xscale("log", base=2)
    tk = [.25, .5, 1, 2, 4, 8]
    ax.set_xticks(tk, [f"{t:g} M" for t in tk])
    ax.minorticks_off()
    ax.set_xlabel(r"demi-coups qui entraînent l'agent évalué ($\rho \times$ budget)")
    ax.set_ylabel("Elo (aléatoire = 0)")
    ax.grid(alpha=.2, lw=.5)
    ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=6.3, columnspacing=.8, handlelength=1.6)
    fig.savefig(FIG / "elo_rho.pdf")
    plt.close(fig)
    return D


def chiffres_revue():
    """Chiffres ajoutés par la revue (T2 à T5), fusionnés dans chiffres.json."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("bca", TOURNOI / "b_contre_a.py")
    bca = importlib.util.module_from_spec(spec); spec.loader.exec_module(bca)
    C = json.loads((RACINE / "rapport" / f"chiffres{SUF}.json").read_text())
    D = donnees_propres()
    C["rho"] = {v: round(100 * D[v]["rho"], 1) for v in VERSIONS}
    C["ecart_A_donnees_egales"] = {v: [[p["donnees"], None if p["ecart_A"] is None else round(p["ecart_A"])]
                                       for p in D[v]["points"]] for v in VERSIONS}
    C["biais_selection"] = {v: [round(x) for x in biais_selection(v)] for v in ("C", "C_STAB")}
    ft5 = TOURNOI / "resultats" / "elo_fusion_t5.json"          # graines 5 à 14 (T5) si disponibles
    if ft5.exists():
        e5 = json.loads(ft5.read_text())
        flat = dict(zip(e5["noms"], e5["elo"]))
        C["decalage_t5"] = round(float(np.max(np.abs([flat[n] - x["elo"] for n, x in E.items() if n in flat]))))
    else:
        flat = {n: x["elo"] for n, x in E.items()}
    toutes = sorted({int(re.search(r"_s(\d+)@", n)[1]) for n in flat if re.match(r"[AB]_s\d+@8M$", n)})
    C["b_contre_a"] = {k: {kk: (np.round(vv, 3).tolist() if isinstance(vv, (list, float)) else vv) for kk, vv in r.items()}
                       for k, r in bca.analyse(flat, toutes).items()}
    C["b_contre_a"]["graines"] = toutes
    # PPO + MCTS 8 sur 5 graines (réglage (8, 8)) et AlphaZero + MCTS 8 (8 simulations, 16 candidats), même échelle
    for v in ["A", "B", "C_STAB", "PRINC_SP"]:
        C[f"az_{v}_ppo_m8"] = round(elos(v, "8M", "+M8x8").mean())
        C[f"az_{v}_az_m8"] = round(np.mean([E[f"{v}_AZ_s{s}@8M+MCTS8"]["elo"] for s in GRAINES]))
        C[f"az_{v}_az_m8_et"] = round(np.std([E[f"{v}_AZ_s{s}@8M+MCTS8"]["elo"] for s in GRAINES], ddof=1))
    (RACINE / "rapport" / f"chiffres{SUF}.json").write_text(json.dumps(C, indent=1, ensure_ascii=False))
    return C


if __name__ == "__main__" and FUSION:                         # figure et chiffres de la revue : mode fusion seulement
    fig_rho()
    print(json.dumps(chiffres_revue(), indent=1, ensure_ascii=False))
