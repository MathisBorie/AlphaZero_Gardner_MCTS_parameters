"""Rapport PDF de la campagne Kaggle « variantes de tournoi » (Gardner, PPO).

    python rapport_pdf.py                 # écrit rapport/rapport_variantes.pdf (+ les figures PNG dans rapport/fig/)

Lit les sorties rapatriées (experiences/runs_kaggle/) via bilan.py et courbes_dash.py.
"""
import collections
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import bilan                                   # noqa: E402
from courbes_dash import GROUPE, journal       # noqa: E402

from reportlab.lib import colors                                                  # noqa: E402
from reportlab.lib.enums import TA_JUSTIFY                                        # noqa: E402
from reportlab.lib.pagesizes import A4                                            # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet              # noqa: E402
from reportlab.lib.units import cm                                                # noqa: E402
from reportlab.pdfbase import pdfmetrics                                          # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont                                      # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,         # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

DEST = os.path.join(ICI, "rapport")
FIG = os.path.join(DEST, "fig")
SORTIES = os.path.join(ICI, "..", "runs_kaggle")

# palette catégorielle (ordre fixe) : un apprenant / principal + aides / population
BLEU, ORANGE, AQUA, JAUNE, MAGENTA, VERT, VIOLET, ROUGE = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRIS, GRIS_CLAIR, TEXTE, TEXTE2 = "#9c9c9c", "#d9d9d9", "#191919", "#666666"
COUL_GROUPE = {"un apprenant": BLEU, "principal + aides": ORANGE, "population": AQUA}
ORDRE_GROUPE = ["un apprenant", "principal + aides", "population"]
STAB = ["C", "C_MB", "C_ADAPT", "C_PBT", "C_EMA", "C_MOY", "C_STAB", "C_STAB_SM", "HOF_STAB"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRIS, "axes.labelcolor": TEXTE2,
    "xtick.color": TEXTE2, "ytick.color": TEXTE2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "axes.titlesize": 9, "figure.dpi": 100,
})


def groupe(v):
    return GROUPE.get(v, "population")


def desc_variantes():
    txt = open(os.path.join(ICI, "..", "ligue.py")).read()
    return dict(re.findall(r'^ *"([A-Z_0-9]+)": dict\(desc="([^"]*)"', txt, re.M))


# ----------------------------------------------------------------------------- données
def finaux():
    """Une ligne par run (CPU), avec casse_M (robustesse) ; les runs GPU à part."""
    rows, gpu = [], []
    for tid, l in bilan.taches().items():
        cx = os.path.join(l["dossier"], "X", "courbe.jsonl")
        if os.path.exists(cx):
            pts = [json.loads(x) for x in open(cx)]
            l["casse_M"] = next((p["coups"] / 1e6 for p in pts if p["score"] >= 0.5), None)
        (gpu if l["var"].endswith("_gpu") else rows).append(l)
    return rows, gpu


def agreger(rows, budget):
    par = collections.defaultdict(list)
    for r in rows:
        if abs(r["budget"] - budget) < 1:
            par[r["var"]].append(r)
    res = {}
    for v, rs in par.items():
        d = dict(var=v, n=len(rs), groupe=groupe(v), runs=rs)
        for k in ("aleatoire", "glouton", "pgx", "vs_exploiteur", "casse_M", "minutes"):
            xs = [r[k] for r in rs if r.get(k) is not None]
            d[k] = float(np.mean(xs)) if xs else None
            d[k + "_sd"] = float(np.std(xs)) if len(xs) > 1 else None
            d[k + "_pts"] = xs
        res[v] = d
    return res


def courbes():
    c = json.load(open(os.path.join(ICI, "dash", "courbes.json")))["rows"]
    m = json.load(open(os.path.join(ICI, "dash", "membres.json")))["rows"]
    return c, m


def experience_egale():
    """Victoires contre le glouton des membres en fin de run, comparées à A au même nombre de transitions jouées."""
    def lire(d):
        cum = collections.defaultdict(float)
        pts = []
        for e in journal(d):
            if e["type"] == "iter":
                for i, a in enumerate(e["agents"]):
                    cum[i] += a.get("nb_trans", 0)
            elif e["type"] == "eval":
                pts.append((e["agent"], e["coups"], cum[e["agent"]], e["glouton"]["victoires"]))
        return pts
    A = []
    for d in glob.glob(os.path.join(SORTIES, "*", "A_b6M_s[0-9]")) + glob.glob(os.path.join(SORTIES, "*", "A_b12M_s0")):
        p = lire(d)
        A.append((np.array([x[2] for x in p]), np.array([x[3] for x in p])))

    def a_meme(x):
        return float(np.mean([np.interp(x, xs, g) for xs, g in A if xs.max() >= x - 1e5]))
    out = collections.defaultdict(list)
    vus = set()
    for f in sorted(glob.glob(os.path.join(SORTIES, "*", "*", "resume.json"))):
        d = os.path.dirname(f)
        r = json.load(open(f))
        cle = os.path.basename(d)
        if r.get("budget", 0) < 6e6 or len(r.get("roles", [])) < 2 or cle.endswith("_gpu") or cle in vus:
            continue
        vus.add(cle)
        p = lire(d)
        fin = max(x[1] for x in p)
        for ag, c, ex, g in p:
            if c >= fin - 5e4:
                out[(r["variante"], r["budget"] / 1e6)].append((ex, g, a_meme(ex), ag == r["representant"]))
    res = []
    for (v, b), xs in out.items():
        res.append(dict(var=v, budget=b, exp=np.mean([x[0] for x in xs]) / 1e6, membres=np.mean([x[1] for x in xs]),
                        a=np.mean([x[2] for x in xs]), rep=np.mean([x[1] for x in xs if x[3]]),
                        rep_exp=np.mean([x[0] for x in xs if x[3]]) / 1e6, rep_a=np.mean([x[2] for x in xs if x[3]])))
    return sorted(res, key=lambda d: (d["budget"], -(d["membres"] - d["a"])))


# ----------------------------------------------------------------------------- figures
def sauver(fig, nom):
    os.makedirs(FIG, exist_ok=True)
    f = os.path.join(FIG, nom + ".png")
    fig.savefig(f, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f


def ordre_vars(ag, cle):
    return sorted(ag, key=lambda v: (ORDRE_GROUPE.index(ag[v]["groupe"]), -(ag[v][cle] or 0)))


def fig_barres(ag, cle, titre, nom, fmt=lambda x: f"{x * 100:.0f} %", xmax=None, echelle=100, etiquette="%"):
    vs = [v for v in ordre_vars(ag, cle) if ag[v][cle] is not None]
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(vs) + 0.9))
    y = np.arange(len(vs))[::-1]
    for yi, v in zip(y, vs):
        d = ag[v]
        ax.barh(yi, d[cle] * echelle, height=0.62, color=COUL_GROUPE[d["groupe"]], alpha=0.9)
        for p in d[cle + "_pts"]:
            ax.plot(p * echelle, yi, "o", ms=3.2, mfc="white", mec=TEXTE, mew=0.7)
        ax.text(max(d[cle + "_pts"]) * echelle + (xmax or 100) * 0.012, yi, fmt(d[cle]) + f"  (n={d['n']})",
                va="center", fontsize=7.5, color=TEXTE)
    ax.set_yticks(y, [v + (" *" if v in ("AZ", "BAZ") else "") for v in vs])
    ax.set_xlim(0, xmax or max(max(ag[v][cle + "_pts"]) for v in vs) * echelle * 1.25)
    ax.set_xlabel(etiquette)
    ax.grid(axis="y", visible=False)
    ax.set_title(titre, loc="left")
    h = [plt.Rectangle((0, 0), 1, 1, color=COUL_GROUPE[g]) for g in ORDRE_GROUPE]
    h.append(plt.Line2D([], [], ls="", marker="o", mfc="white", mec=TEXTE, ms=4))
    ax.legend(h, ORDRE_GROUPE + ["une graine"], loc="lower right", fontsize=7.5)
    return sauver(fig, nom)


def fig_force_robustesse(ag):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for v, d in ag.items():
        if d["pgx"] is None or d["casse_M"] is None or v in ("AZ", "BAZ"):
            continue
        ax.plot(d["casse_M"], d["pgx"] * 100, "o", ms=7, color=COUL_GROUPE[d["groupe"]], mec="white", mew=1.2)
        ax.annotate(v, (d["casse_M"], d["pgx"] * 100), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=TEXTE)
    ax.set_xlabel("robustesse : coups (M) qu'il faut à l'exploiteur pour atteindre 50 %  →  plus robuste")
    ax.set_ylabel("victoires contre Pgx (%)")
    ax.set_title("Force contre robustesse, à 6 M coups (moyenne des graines)", loc="left")
    h = [plt.Line2D([], [], ls="", marker="o", color=COUL_GROUPE[g], ms=6) for g in ORDRE_GROUPE]
    ax.legend(h, ORDRE_GROUPE, loc="upper left", fontsize=7.5)
    return sauver(fig, "force_robustesse")


def fig_courbes_variantes(c, ag6):
    rows = [r for r in c if r["budget_M"] == 6 and r["mesure"] == "glouton"]
    par = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        par[r["variante"]][round(r["coups_M"])].append(r["valeur"])
    ref = sorted((k, np.mean(x)) for k, x in par["A"].items())
    vs = ordre_vars(ag6, "glouton")
    vs = [v for v in vs if v in par]
    nc = 5
    nl = int(np.ceil(len(vs) / nc))
    fig, axs = plt.subplots(nl, nc, figsize=(7.4, 1.45 * nl + 0.3), sharex=True, sharey=True)
    for ax, v in zip(axs.flat, vs):
        pts = sorted((k, np.mean(x)) for k, x in par[v].items())
        ax.plot([k for k, _ in ref], [y * 100 for _, y in ref], ls="--", lw=1, color=GRIS)
        ax.plot([k for k, _ in pts], [y * 100 for _, y in pts], lw=1.8, color=COUL_GROUPE[groupe(v)])
        ax.set_title(v, fontsize=8, loc="left", pad=2)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 2, 4, 6])
        ax.set_yticks([0, 50, 100])
    for ax in list(axs.flat)[len(vs):]:
        ax.axis("off")
    fig.suptitle("Victoires contre le glouton pendant l'entraînement (agent représentant, moyenne des graines, %) ;"
                 " pointillés : A", x=0.01, ha="left", fontsize=8.5, color=TEXTE)
    fig.supxlabel("M coups", fontsize=8, color=TEXTE2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return sauver(fig, "courbes_variantes")


def fig_entropie(c):
    choix = [("A", BLEU), ("B", VIOLET), ("C", ROUGE), ("C_MB", JAUNE), ("C_STAB", AQUA)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for v, col in choix:
        par = collections.defaultdict(list)
        for r in c:
            if r["variante"] == v and r["budget_M"] == 6 and r["mesure"] == "entropie":
                par[r["coups_M"]].append(r["valeur"])
        pts = sorted((k, np.mean(x)) for k, x in par.items())
        ax.plot([k for k, _ in pts], [y for _, y in pts], lw=1.8, color=col, label=v)
        ax.annotate(v, (pts[-1][0], pts[-1][1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, va="center", color=TEXTE)
    ax.set_xlabel("M coups")
    ax.set_ylabel("entropie de la politique (nats)")
    ax.set_title("Entropie de la politique pendant l'entraînement (moyenne des graines)", loc="left")
    ax.legend(ncol=5, fontsize=7.5, loc="upper right")
    ax.set_xlim(0, 6.6)
    return sauver(fig, "entropie")


def fig_membres(m, budget, nom, titre, vars_=None):
    rows = [r for r in m if r["budget_M"] == budget]
    vs = vars_ or [v for v in STAB if any(r["variante"] == v for r in rows)]
    vs = [v for v in vs if any(r["variante"] == v for r in rows)]
    nc = 3 if len(vs) > 2 else len(vs)
    nl = int(np.ceil(len(vs) / nc))
    fig, axs = plt.subplots(nl, nc, figsize=(7.4, 1.9 * nl + 0.3), sharey=True, squeeze=False)
    for ax, v in zip(axs.flat, vs):
        rv = [r for r in rows if r["variante"] == v]
        g0 = min(r["graine"] for r in rv)
        rv = [r for r in rv if r["graine"] == g0]
        for a in sorted({r["agent"] for r in rv}):
            ra = sorted([r for r in rv if r["agent"] == a], key=lambda r: r["coups_M"])
            rep = ra[0]["representant"]
            ax.plot([r["coups_M"] for r in ra], [r["valeur"] * 100 for r in ra], color=AQUA if rep else "#7fd6c4",
                    lw=2.2 if rep else 1.0, alpha=1 if rep else 0.85)
        if budget > 6:
            ax.axvline(6, ls=":", color=GRIS, lw=1)
        ax.set_title(f"{v} (graine {g0})", fontsize=8, loc="left", pad=2)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, int(budget) + 1, 3 if budget > 6 else 2))
    for ax in list(axs.flat)[len(vs):]:
        ax.axis("off")
    fig.suptitle(titre, x=0.01, ha="left", fontsize=8.5, color=TEXTE)
    fig.supxlabel("M coups (total)", fontsize=8, color=TEXTE2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return sauver(fig, nom)


def fig_halteres(ag6, ag12, rows):
    paires = []
    for v, d12 in ag12.items():
        for r12 in d12["runs"]:
            r6 = next((r for r in rows if r["var"] == v and r["graine"] == r12["graine"] and abs(r["budget"] - 6e6) < 1), None)
            if r6:
                paires.append((f"{v} · g{r12['graine']}", groupe(v), r6, r12))
    paires.sort(key=lambda p: -(p[3].get("pgx") or 0))
    mes = [("pgx", "contre Pgx"), ("glouton", "contre le glouton"), ("vs_exploiteur", "contre son exploiteur")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 0.42 * len(paires) + 1.1), sharey=True)
    y = np.arange(len(paires))[::-1]
    for ax, (k, t) in zip(axs, mes):
        for yi, (nom, g, a, b) in zip(y, paires):
            if a.get(k) is None or b.get(k) is None:
                continue
            ax.plot([a[k] * 100, b[k] * 100], [yi, yi], color=GRIS_CLAIR, lw=2.2, zorder=1)
            ax.plot(a[k] * 100, yi, "o", color=GRIS, ms=6, mec="white", zorder=2)
            ax.plot(b[k] * 100, yi, "o", color=COUL_GROUPE[g], ms=6.5, mec="white", zorder=3)
            ax.text(max(a[k], b[k]) * 100 + 3, yi, f"{a[k] * 100:.0f}→{b[k] * 100:.0f}", va="center", fontsize=7, color=TEXTE)
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 105 if k != "vs_exploiteur" else 40)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, [p[0] for p in paires])
    h = [plt.Line2D([], [], ls="", marker="o", color=GRIS, ms=6), plt.Line2D([], [], ls="", marker="o", color=BLEU, ms=6),
         plt.Line2D([], [], ls="", marker="o", color=AQUA, ms=6)]
    fig.legend(h, ["à 6 M", "à 12 M (un apprenant)", "à 12 M (population)"], loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Prolongation de 6 M à 12 M coups, à graine égale (victoires, %)", x=0.01, ha="left", fontsize=8.5, color=TEXTE)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    return sauver(fig, "prolongation_halteres")


def fig_courbes_12(c, ag12):
    rows = [r for r in c if r["budget_M"] == 12 and r["mesure"] == "glouton"]
    par = collections.defaultdict(list)
    for r in rows:
        par[r["variante"]].append((r["coups_M"], r["valeur"]))
    ref = sorted(par.get("A", []))
    vs = [v for v in ordre_vars(ag12, "pgx") if v in par]
    nc = 4
    nl = int(np.ceil(len(vs) / nc))
    fig, axs = plt.subplots(nl, nc, figsize=(7.4, 1.6 * nl + 0.4), sharex=True, sharey=True, squeeze=False)
    for ax, v in zip(axs.flat, vs):
        pts = sorted(par[v])
        if v != "A":
            ax.plot([k for k, _ in ref], [y * 100 for _, y in ref], ls="--", lw=1, color=GRIS)
        ax.plot([k for k, _ in pts], [y * 100 for _, y in pts], lw=1.8, color=COUL_GROUPE[groupe(v)])
        ax.axvline(6, ls=":", color=GRIS, lw=0.8)
        ax.set_title(v, fontsize=8, loc="left", pad=2)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 6, 12])
        ax.set_yticks([0, 50, 100])
    for ax in list(axs.flat)[len(vs):]:
        ax.axis("off")
    fig.suptitle("Runs prolongés à 12 M (graine 0) : victoires contre le glouton (%) ; pointillés : A ; trait vertical : 6 M",
                 x=0.01, ha="left", fontsize=8.5, color=TEXTE)
    fig.supxlabel("M coups", fontsize=8, color=TEXTE2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return sauver(fig, "courbes_12M")


def fig_experience(eq):
    eq = [d for d in eq if d["var"] not in ("PRINC", "PRINCN", "LIGUE")]
    eq.sort(key=lambda d: d["membres"] - d["a"])
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(eq) + 1.0))
    y = np.arange(len(eq))
    for yi, d in zip(y, eq):
        e = (d["membres"] - d["a"]) * 100
        ax.barh(yi, e, height=0.6, color=AQUA if e > 0 else ROUGE, alpha=0.9)
        ax.text(e + (1 if e >= 0 else -1), yi, f"{e:+.0f}", va="center", ha="left" if e >= 0 else "right", fontsize=7.5)
    ax.axvline(0, color=TEXTE2, lw=0.8)
    ax.set_yticks(y, [f"{d['var']} ({d['budget']:.0f} M ; {d['exp']:.2f} M/membre)" for d in eq])
    ax.set_xlabel("écart de victoires contre le glouton (points) : membres − A au même nombre de coups joués")
    ax.set_title("À expérience égale par agent : les membres font-ils mieux que A ?", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-50, 25)
    return sauver(fig, "experience_egale")


def fig_gpu(rows, gpu):
    cpu = sorted([r for r in rows if r["var"] == "A" and abs(r["budget"] - 6e6) < 1], key=lambda r: r["graine"])
    gp = sorted(gpu, key=lambda r: r["graine"])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.6))
    x = np.arange(3)
    axs[0].bar(x - 0.2, [r["minutes"] for r in cpu], 0.38, color=GRIS, label="CPU Kaggle (4 cœurs)")
    axs[0].bar(x + 0.2, [r["minutes"] for r in gp], 0.38, color=BLEU, label="GPU T4")
    for xi, r in zip(x, gp):
        axs[0].text(xi + 0.2, r["minutes"] + 3, f"{r['minutes']:.1f}", ha="center", fontsize=7)
    for xi, r in zip(x, cpu):
        axs[0].text(xi - 0.2, r["minutes"] + 3, f"{r['minutes']:.0f}", ha="center", fontsize=7)
    axs[0].set_xticks(x, [f"graine {i}" for i in range(3)])
    axs[0].set_ylabel("minutes d'entraînement (A, 6 M)")
    axs[0].set_title("Temps d'entraînement : ≈ 21× plus rapide sur GPU", loc="left")
    axs[0].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 0.88))
    axs[0].set_ylim(0, 175)
    axs[1].bar(x - 0.2, [r["pgx"] * 100 for r in cpu], 0.38, color=GRIS, label="entraîné sur CPU")
    axs[1].bar(x + 0.2, [r["pgx"] * 100 for r in gp], 0.38, color=BLEU, label="entraîné sur GPU")
    for xi, a, b in zip(x, cpu, gp):
        axs[1].text(xi - 0.2, a["pgx"] * 100 + 1, f"{a['pgx'] * 100:.0f}", ha="center", fontsize=7)
        axs[1].text(xi + 0.2, b["pgx"] * 100 + 1, f"{b['pgx'] * 100:.0f}", ha="center", fontsize=7)
    axs[1].set_xticks(x, [f"graine {i}" for i in range(3)])
    axs[1].set_ylabel("victoires contre Pgx (%)")
    axs[1].set_title("Résultat : même fourchette, ±10 pts entre graines", loc="left")
    axs[1].legend(fontsize=7.5)
    fig.tight_layout()
    return sauver(fig, "gpu")


# ----------------------------------------------------------------------------- document
def styles():
    pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
    s = getSampleStyleSheet()
    base = ParagraphStyle("b", parent=s["Normal"], fontName="DV", fontSize=9, leading=12.5, alignment=TA_JUSTIFY,
                          textColor=colors.HexColor(TEXTE), spaceAfter=5)
    return dict(
        titre=ParagraphStyle("t", parent=base, fontName="DVB", fontSize=18, leading=22, alignment=0, spaceAfter=4),
        sous=ParagraphStyle("st", parent=base, fontSize=10, textColor=colors.HexColor(TEXTE2), alignment=0, spaceAfter=10),
        h1=ParagraphStyle("h1", parent=base, fontName="DVB", fontSize=13, leading=16, spaceBefore=10, spaceAfter=6, alignment=0),
        h2=ParagraphStyle("h2", parent=base, fontName="DVB", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=4, alignment=0),
        p=base,
        note=ParagraphStyle("n", parent=base, fontSize=7.5, leading=9.5, textColor=colors.HexColor(TEXTE2)),
        cell=ParagraphStyle("c", parent=base, fontSize=7.5, leading=9.2, alignment=0, spaceAfter=0),
        cellb=ParagraphStyle("cb", parent=base, fontName="DVB", fontSize=7.5, leading=9.2, alignment=0, spaceAfter=0),
    )


def tableau(entetes, lignes, S, largeurs, num_cols=()):
    data = [[Paragraph(h, S["cellb"]) for h in entetes]]
    for l in lignes:
        data.append([Paragraph(str(x), S["cell"]) for x in l])
    t = Table(data, colWidths=largeurs, repeatRows=1)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(TEXTE2)),
          ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#e2e2e2")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for c in num_cols:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def pc(x, sd=None):
    if x is None:
        return "—"
    return f"{x * 100:.0f}" + (f" ± {sd * 100:.0f}" if sd is not None else "")


def figure(f, largeur=17.2):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(f).getSize()
    return Image(f, width=largeur * cm, height=largeur * cm * h / w)


EXPLIC = {
    "A": "Référence. Un seul réseau qui joue toutes ses parties contre lui-même (self-play).",
    "B": "Comme A, mais 4 blocs sur 16 (25 % des parties) se jouent contre un instantané tiré au hasard dans le pool. "
         "Un instantané est pris tous les 250 000 coups ; on garde les 16 derniers. But : ne pas oublier comment battre "
         "ses anciennes façons de jouer.",
    "B50": "Comme B, mais la moitié des parties (8 blocs sur 16) contre les instantanés.",
    "BPFSP": "Comme B, mais l'instantané est tiré en PFSP : plus souvent ceux contre qui on gagne mal.",
    "AZ": "Comme A, mais 2 blocs sur 16 contre le modèle AlphaZero de Pgx. Attention : c'est aussi un adversaire "
          "d'évaluation, donc le score contre Pgx est flatté.",
    "BAZ": "B, plus 2 blocs sur 16 contre le modèle AlphaZero de Pgx (même remarque que AZ).",
    "PRINC": "Un principal (l'agent qu'on garde) et 3 aides. Les aides ne jouent que contre le principal, pour trouver "
             "ses failles ; tous les 1 M coups elles repartent d'une copie du principal. Le principal joue contre ses "
             "aides (6 blocs), contre ses instantanés tirés en PFSP (2 blocs) et en self-play (8 blocs).",
    "PRINCN": "Comme PRINC, mais les aides repartent d'un réseau neuf (poids au hasard) tous les 1,5 M coups : elles "
              "cherchent les failles du principal avec un style à chaque fois différent.",
    "LIGUE": "Deux principaux qui jouent entre eux, en self-play et contre leurs instantanés (PFSP). Chacun a une aide "
             "qui cherche ses failles.",
    "C": "Population naïve : 4 apprenants qui ne jouent qu'entre eux, jamais contre eux-mêmes. À chaque itération les "
         "adversaires sont redistribués au hasard.",
    "CENT": "Comme C, avec un bonus d'entropie doublé (0,02 au lieu de 0,01) : les membres sont poussés à varier leurs coups.",
    "HOF": "Population de 4 avec un pool commun d'instantanés de tous les membres (« hall of fame », un instantané par "
           "membre tous les 1 M coups). 3 parties sur 4 entre membres, 1 sur 4 contre le pool.",
    "HOF2": "Comme HOF, avec 2 apprenants au lieu de 4.",
    "PFSP": "Population de 4 : la moitié des parties entre membres, l'autre moitié contre le pool d'instantanés, tirés en PFSP.",
    "STYLES": "Comme HOF, mais chaque membre a son propre bonus d'entropie (0,005, 0,01, 0,02, 0,04), pour obtenir des "
              "styles de jeu différents.",
    "MIX": "Population de 4 ; pour chaque membre : moitié self-play, un quart contre les autres membres, un quart contre "
           "le pool (PFSP).",
    "MIX2": "Comme MIX, avec 2 apprenants.",
    "SCHED": "Population de 4 dont la part de self-play baisse au fil de l'entraînement (de 75 % à 25 %) ; le reste se joue "
             "entre membres et contre le pool.",
    "C_MB": "C avec des mini-lots 4 fois plus petits (512 au lieu de 2048) : chaque membre a 4 fois moins de parties "
            "que A, mais fait autant de mises à jour de ses poids.",
    "C_PBT": "C + PBT : tous les 1 M coups, si le dernier du tournoi interne est nettement derrière le premier "
             "(10 points de score), il est remplacé par une copie du premier.",
    "C_ADAPT": "C, mais seulement la moitié des parties entre membres. L'autre moitié est du self-play, donné en priorité "
               "aux membres qui perdent le plus contre les autres.",
    "C_MOY": "C + moyenne douce des poids : à chaque itération, chaque membre se rapproche de 5 % de la moyenne des poids "
             "des 4 membres.",
    "C_EMA": "C, avec chaque membre rappelé de 5 % à chaque itération vers sa propre moyenne glissante (une version "
             "lissée de ses poids passés), pour amortir les à-coups.",
    "C_STAB": "Tout combiné : mini-lots de 512 (C_MB), PBT (C_PBT), self-play pour les perdants (C_ADAPT) et moyenne "
              "douce des poids (C_MOY).",
    "C_STAB_SM": "C_STAB sans la moyenne douce des poids.",
    "HOF_STAB": "Même idée appliquée à HOF : mini-lots de 512, PBT et moyenne douce des poids.",
}


LEXIQUE = [
    ("Coup (demi-coup)", "Un coup joué par un joueur. Le budget d'une version (6 M ou 12 M) compte les coups joués par "
     "tous ses apprenants réunis."),
    ("PPO", "L'algorithme d'apprentissage. Le réseau joue des parties, puis augmente la probabilité des coups qui ont "
     "mené à la victoire et baisse celle des coups qui ont mené à la défaite."),
    ("Apprenant", "Un réseau qui s'entraîne : ses poids changent au fil des parties. Une version peut en avoir 1, 2 ou 4."),
    ("Self-play", "L'apprenant joue contre lui-même : les deux camps sont joués par le même réseau."),
    ("Itération, bloc", "À chaque itération on joue 512 parties, réparties en 16 blocs de 32. Chaque bloc oppose deux "
     "joueurs. Une version se définit surtout par « qui joue contre qui » dans ces 16 blocs."),
    ("Instantané", "Une copie figée d'un apprenant (elle n'apprend plus), prise à intervalles réguliers. Elle sert "
     "d'adversaire « du passé », pour que l'apprenant n'oublie pas comment battre ses anciennes stratégies."),
    ("Pool, hall of fame", "La réserve des 16 derniers instantanés. « Hall of fame » : un pool commun à tous les membres "
     "d'une population."),
    ("PFSP", "Façon de choisir l'adversaire dans le pool : on tire plus souvent ceux contre qui on a un mauvais score "
     "(poids (1 − score)²), pour travailler ses points faibles."),
    ("Population", "Plusieurs apprenants (2 ou 4) qui jouent entre eux. Ils se partagent le budget : avec 4 membres, "
     "chacun ne joue qu'environ un quart des coups."),
    ("Principal, aide", "Le principal est l'agent qu'on veut rendre fort. Les aides sont des apprenants dont le seul rôle "
     "est de chercher ses failles : ils ne jouent que contre lui, et le principal apprend à les corriger."),
    ("Représentant", "L'agent qu'on évalue pour une version : le principal s'il y en a un, sinon le gagnant d'un tournoi "
     "entre les membres."),
    ("Entropie", "Mesure de la variété des coups joués : haute, l'agent hésite entre plusieurs coups ; basse, il joue "
     "presque toujours le même. Un bonus d'entropie récompense l'agent pour rester varié."),
    ("Mini-lot", "PPO corrige les poids par petits paquets d'exemples. Des paquets plus petits donnent plus de "
     "corrections à partir des mêmes parties."),
    ("PBT", "Population-based training : le membre le plus faible est remplacé par une copie du meilleur."),
    ("Moyenne glissante", "Une version lissée des poids d'un réseau au cours du temps, qui évolue lentement."),
    ("Aléatoire, glouton", "Deux adversaires fixes très simples. L'aléatoire joue n'importe quel coup légal ; le glouton "
     "joue le coup qui lui fait gagner le plus de matériel (ou qui mate), sans voir plus loin."),
    ("Pgx (AlphaZero)", "Un réseau AlphaZero déjà entraîné, fourni avec la bibliothèque Pgx. C'est l'adversaire fixe le "
     "plus fort, donc la mesure principale."),
    ("Exploiteur", "Un PPO neuf qu'on entraîne 2 M coups uniquement contre l'agent figé, pour trouver ses failles. "
     "« Contre son exploiteur » : % de victoires de l'agent contre lui à la fin. « Tient » : coups dont l'exploiteur a "
     "besoin pour atteindre 50 % de score. Plus c'est haut, plus l'agent est robuste."),
    ("Graine", "Le point de départ du hasard (poids initiaux, tirages). Relancer une version avec une autre graine montre "
     "si un résultat est solide ou dû à la chance ; « ± » donne l'écart entre graines."),
]

def main():
    os.makedirs(DEST, exist_ok=True)
    rows, gpu = finaux()
    ag6, ag12 = agreger(rows, 6e6), agreger(rows, 12e6)
    c, m = courbes()
    S = styles()
    F = dict(
        pgx=fig_barres(ag6, "pgx", "Victoires contre le modèle AlphaZero de Pgx à 6 M coups (barre : moyenne ; points : graines)", "pgx_6M"),
        glouton=fig_barres(ag6, "glouton", "Victoires contre le glouton à 6 M coups", "glouton_6M"),
        casse=fig_barres(ag6, "casse_M", "Robustesse : coups (M) qu'il faut à un exploiteur neuf pour atteindre 50 % contre l'agent",
                         "robustesse_6M", fmt=lambda x: f"{x:.2f} M", echelle=1, xmax=2.3, etiquette="M coups (plus long = plus robuste)"),
        courbes=fig_courbes_variantes(c, ag6),
        entropie=fig_entropie(c),
        membres=fig_membres(m, 6, "membres_6M", "Victoires contre le glouton de chaque membre (%), trait épais : représentant"),
        courbes12=fig_courbes_12(c, ag12),
        membres12=fig_membres(m, 12, "membres_12M", "Populations à 12 M : chaque membre de 0 à 12 M (%)"),
    )
    import runpy
    ici = os.getcwd(); os.chdir(ICI)
    try:
        runpy.run_path(os.path.join(ICI, "tournoi_fig.py"), run_name="tournoi")
    finally:
        os.chdir(ici)
    F["tournoi"] = os.path.join(FIG, "tournoi_6_12.png")
    for f in glob.glob(os.path.join(FIG, "*.png")):                     # figures retirées du rapport
        if f not in F.values():
            os.remove(f)

    st = []
    st.append(Paragraph("Gardner : variantes de tournoi pour l'entraînement PPO", S["titre"]))
    st.append(Paragraph("Les versions testées, leurs scores et leurs courbes. Tous les chiffres sont des <b>taux de "
                        "victoire</b> (plus haut = mieux).", S["sous"]))

    st.append(Paragraph("1. Le cadre", S["h1"]))
    st.append(Paragraph(
        "On cherche la meilleure façon d'organiser l'entraînement d'une IA aux échecs de Gardner (échiquier 5×5, "
        "bibliothèque Pgx) : contre qui doit-elle jouer pendant qu'elle apprend ? Elle-même, ses anciennes versions, "
        "d'autres IA qui apprennent en même temps, des adversaires chargés de trouver ses failles ? Chaque « version » "
        "ci-dessous est une réponse différente à cette question.", S["p"]))
    st.append(Paragraph(
        "Le réseau est toujours le même (acteur-critique, convolutions 32 canaux, 2 blocs résiduels), entraîné au PPO. "
        "Toutes les versions ont le même budget : 6 M coups, comptés pour tous les apprenants réunis ; certaines sont "
        "prolongées jusqu'à 12 M. La plupart ont été lancées avec 3 graines.", S["p"]))
    st.append(Paragraph(
        "<b>Mesures.</b> On fait jouer le représentant de chaque version contre trois adversaires fixes (aléatoire, "
        "glouton, Pgx ; 256 parties chacun) et on note son taux de victoire. Pendant l'entraînement, on le mesure aussi "
        "contre le glouton et l'aléatoire tous les 1 M coups (128 parties). Enfin on teste sa robustesse avec un "
        "exploiteur (voir le lexique).", S["p"]))
    st.append(Paragraph("Lexique", S["h2"]))
    st.append(tableau(["Terme", "Sens"], [[t, d] for t, d in LEXIQUE], S, [3.4 * cm, 13.8 * cm]))
    st.append(PageBreak())

    st.append(Paragraph("2. Les versions testées", S["h1"]))
    familles = [("Un apprenant", ["A", "B", "B50", "BPFSP", "AZ", "BAZ"]),
                ("Un principal et des aides", ["PRINC", "PRINCN", "LIGUE"]),
                ("Populations de plusieurs apprenants", ["C", "CENT", "HOF", "HOF2", "PFSP", "STYLES", "MIX", "MIX2", "SCHED"]),
                ("Essais de stabilisation d'une population", ["C_MB", "C_PBT", "C_ADAPT", "C_MOY", "C_EMA", "C_STAB",
                                                            "C_STAB_SM", "HOF_STAB"])]
    for titre, vs in familles:
        st.append(Paragraph(titre, S["h2"]))
        if titre.startswith("Essais"):
            st.append(Paragraph("La population naïve C s'effondre : ses membres apprennent surtout à battre les manies des "
                                "autres membres au lieu de progresser en général, et leur niveau contre les adversaires "
                                "fixes baisse. Chaque version ci-dessous est un essai pour la stabiliser.", S["p"]))
        st.append(tableau(["Version", "Principe"], [[v, EXPLIC[v]] for v in vs], S, [2.4 * cm, 14.8 * cm]))

    st.append(Paragraph("3. Scores à 6 M coups", S["h1"]))
    st.append(figure(F["pgx"]))
    st.append(Paragraph("* AZ et BAZ jouent une partie de leur entraînement contre le modèle Pgx lui-même.", S["note"]))
    st.append(figure(F["glouton"]))
    st.append(PageBreak())
    st.append(figure(F["casse"]))
    lignes = []
    for v in ordre_vars(ag6, "pgx"):
        d = ag6[v]
        lignes.append([v + (" *" if v in ("AZ", "BAZ") else ""), d["groupe"], d["n"], pc(d["aleatoire"], d["aleatoire_sd"]),
                       pc(d["glouton"], d["glouton_sd"]), pc(d["pgx"], d["pgx_sd"]), pc(d["vs_exploiteur"], d["vs_exploiteur_sd"]),
                       "—" if d["casse_M"] is None else f"{d['casse_M']:.2f}"])
    st.append(Paragraph("Tableau des scores à 6 M (moyenne ± écart-type sur les graines, %)", S["h2"]))
    st.append(tableau(["Version", "Famille", "graines", "aléatoire", "glouton", "Pgx", "contre son exploiteur", "tient (M coups)"],
                      lignes, S, [2.3 * cm, 2.8 * cm, 1.4 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.5 * cm, 2.2 * cm],
                      num_cols=range(2, 8)))

    if ag12:
        st.append(Paragraph("Scores à 12 M (versions prolongées, graine 0, %)", S["h2"]))
        lignes = [[v, d["groupe"], pc(d["aleatoire"]), pc(d["glouton"]), pc(d["pgx"]), pc(d["vs_exploiteur"]),
                   "—" if d["casse_M"] is None else f"{d['casse_M']:.2f}"]
                  for v, d in sorted(ag12.items(), key=lambda kv: -(kv[1]["pgx"] or 0))]
        st.append(tableau(["Version", "Famille", "aléatoire", "glouton", "Pgx", "contre son exploiteur", "tient (M coups)"],
                          lignes, S, [2.3 * cm, 2.8 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 3.0 * cm, 2.5 * cm], num_cols=range(2, 7)))
    st.append(Paragraph("« Contre son exploiteur » : victoires de l'agent contre un PPO neuf entraîné 2 M coups pour le "
                        "battre. « Tient » : coups dont l'exploiteur a besoin pour atteindre 50 %.", S["note"]))

    st.append(PageBreak())
    st.append(Paragraph("Tournoi entre versions à 6 M et 12 M", S["h2"]))
    st.append(Paragraph("A, B, C_MB, C_ADAPT, C_STAB, PRINC et PRINCN (graine 0), chacun à 6 M et à 12 M, jouent tous "
                        "contre tous (256 parties par paire). Case : % de victoires de la ligne contre la colonne, et "
                        "« n » le % de nulles ; entre parenthèses, le score moyen (victoires + nulles/2) contre les 13 "
                        "autres.", S["p"]))
    st.append(figure(F["tournoi"]))

    st.append(PageBreak())
    st.append(Paragraph("4. Courbes", S["h1"]))
    st.append(figure(F["courbes"]))
    st.append(figure(F["entropie"]))
    st.append(PageBreak())
    st.append(figure(F["membres"]))
    if ag12:
        st.append(PageBreak())
        st.append(figure(F["courbes12"]))
        if any(r["budget_M"] == 12 for r in m):
            st.append(figure(F["membres12"], 13))

    def pied(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7)
        canvas.setFillColor(colors.HexColor(TEXTE2))
        canvas.drawString(1.8 * cm, 1.1 * cm, "Gardner — variantes de tournoi (PPO, Kaggle)")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, str(doc.page))
        canvas.restoreState()

    out = os.path.join(DEST, "rapport_variantes.pdf")
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title="Gardner : variantes de tournoi", author="Campagne Kaggle")
    doc.build(st, onFirstPage=pied, onLaterPages=pied)
    print(out)


if __name__ == "__main__":
    main()
