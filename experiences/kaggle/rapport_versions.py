"""PDF explicatif : les 9 versions de la campagne GPU (5 graines, 8 M) et, à la fin, leur Elo au tournoi.

    python rapport_versions.py            # écrit rapport/rapport_versions.pdf (+ rapport/fig/schema_*.png)

Lit experiences/runs_kaggle/tournoi/elo.json (tournoi Elo) ; la figure rapport/fig/elo_echelle.png vient
de analyse_elo.py.
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from rapport_pdf import (BLEU, ORANGE, AQUA, VIOLET, GRIS, TEXTE2, figure, styles, tableau)   # noqa: E402
from reportlab.lib import colors                                                               # noqa: E402
from reportlab.lib.pagesizes import A4                                                         # noqa: E402
from reportlab.lib.units import cm                                                             # noqa: E402
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer   # noqa: E402

DEST = os.path.join(ICI, "rapport")
FIG = os.path.join(DEST, "fig")
ELO = os.path.join(ICI, "..", "runs_kaggle", "tournoi", "elo.json")

# ----------------------------------------------------------------------------- schémas des 16 blocs
# Chaque bloc = 32 parties, dessiné comme un carré coupé en deux : moitié haute = un camp, moitié basse = l'autre.
# La couleur dit qui joue ce camp. Seuls les camps « qui apprennent » produisent des données d'entraînement.
ROLES = {
    "agent": ("#1d3f73", "l'agent évalué (apprend)"),
    "aide": (ORANGE, "un aide (apprend, pour exploiter l'agent)"),
    "pool": (VIOLET, "un instantané figé du pool (n'apprend pas)"),
    "membre": (AQUA, "un autre membre de la population (apprend)"),
}


def schema(nom, blocs, etiquettes, note=""):
    """blocs : 16 paires (rôle haut, rôle bas) ; etiquettes : liste de (premier bloc, dernier bloc, texte)."""
    fig, ax = plt.subplots(figsize=(8.6, 1.9))
    for k, (h, b) in enumerate(blocs):
        for y, r in ((0.5, h), (0, b)):
            ax.add_patch(Rectangle((k + .06, y + .03), .88, .47, color=ROLES[r][0], lw=0))
    for a, z, t in etiquettes:
        ax.annotate("", xy=(a + .05, -.18), xytext=(z + .95, -.18),
                    arrowprops=dict(arrowstyle="-", color=GRIS, lw=1))
        ax.text((a + z + 1) / 2, -.42, t, ha="center", va="top", fontsize=8, color="#333")
    ax.text(-.25, .75, "camp 1", ha="right", va="center", fontsize=7, color=TEXTE2)
    ax.text(-.25, .25, "camp 2", ha="right", va="center", fontsize=7, color=TEXTE2)
    ax.set_xlim(-1.4, 16.1); ax.set_ylim(-.95, 1.12); ax.axis("off")
    utilises = [r for r in ROLES if any(r in p for p in blocs)]
    ax.legend(handles=[Patch(color=ROLES[r][0], label=ROLES[r][1]) for r in utilises], loc="upper center",
              bbox_to_anchor=(.5, 1.32), ncol=len(utilises), fontsize=7.5, frameon=False, handlelength=1.2)
    if note:
        ax.text(16.05, -.75, note, ha="right", fontsize=7, color=TEXTE2, style="italic")
    f = os.path.join(FIG, f"schema_{nom}.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    return f


def part_agent(blocs):
    """Part des données d'un rollout qui entraîne l'agent évalué (en demi-blocs)."""
    return sum((h == "agent") + (b == "agent") for h, b in blocs) / 32


SP, AI, PO, ME = ("agent", "agent"), ("agent", "aide"), ("agent", "pool"), ("agent", "membre")
MM = ("membre", "membre")
VERSIONS = {}


def version(nom, famille, blocs, etiquettes, idee, comment, pourquoi, note=""):
    VERSIONS[nom] = dict(famille=famille, blocs=blocs, etiquettes=etiquettes, idee=idee, comment=comment,
                         pourquoi=pourquoi, note=note)


version("A", "un apprenant", [SP] * 16, [(0, 15, "16 blocs de self-play")],
        "La référence : un seul réseau qui joue toutes ses parties contre lui-même.",
        ["1 apprenant. Les deux camps de chaque partie sont joués par le même réseau, donc il apprend de tous les coups.",
         "C'est le self-play « pur » d'AlphaZero, sans aucun adversaire extérieur."],
        "Point de comparaison. Défaut connu : l'agent peut tourner en rond (il apprend à battre sa version du moment, "
        "oublie comment battre ses anciennes stratégies, puis y revient).")

version("B", "un apprenant", [SP] * 12 + [PO] * 4, [(0, 11, "12 blocs de self-play"), (12, 15, "4 blocs contre le pool")],
        "Comme A, mais un quart des parties contre d'anciennes versions de lui-même.",
        ["1 apprenant. Tous les 250 000 coups, on prend un <b>instantané</b> (une copie figée) de l'agent ; on garde "
         "les 16 derniers dans le <b>pool</b>.",
         "À chaque itération, 4 blocs sur 16 opposent l'agent à un instantané tiré au hasard (uniformément) dans le pool.",
         "Les instantanés n'apprennent pas : dans ces 4 blocs, seul le camp de l'agent produit des données."],
        "Empêcher l'oubli : l'agent doit continuer à battre ses anciennes façons de jouer, ce qui casse les cycles du "
        "self-play pur.")

C_BLOCS = [ME, ("membre", "agent"), MM, MM] * 2 + [MM, MM, ME, ("membre", "agent")] * 2
version("C", "population", C_BLOCS, [(0, 15, "4 tirages au hasard de « qui joue qui » entre les 4 membres (4 blocs chacun)")],
        "Population naïve : 4 réseaux qui apprennent en ne jouant qu'entre eux, jamais contre eux-mêmes.",
        ["4 apprenants, qui se partagent le budget : chacun ne joue qu'environ un quart des coups.",
         "À chaque itération, on tire 4 fois une permutation sans point fixe (« dérangement ») : chaque membre affronte "
         "un autre membre, jamais lui-même.",
         "L'agent évalué (le <b>représentant</b>) est le gagnant d'un tournoi entre les 4 membres à la fin."],
        "Idée des « ligues » : face à plusieurs adversaires qui évoluent, l'agent devrait devenir plus général. En "
        "pratique, chaque membre a 4 fois moins de données que A, et la population peut s'enfermer dans un jeu "
        "qui ne marche qu'entre ses membres.",
        note="exemple de tirage ; il change à chaque itération")

CS_BLOCS = [ME, ("membre", "agent"), MM, MM] * 2 + [SP] * 2 + [MM] * 6
version("C_STAB", "population", CS_BLOCS,
        [(0, 7, "2 tirages « qui joue qui » (8 blocs)"), (8, 15, "8 blocs de self-play, donnés aux membres qui perdent")],
        "C, plus quatre mécanismes pour stabiliser la population.",
        ["4 apprenants. Seulement 8 blocs entre membres ; les 8 autres sont du <b>self-play</b>, attribués en priorité "
         "aux membres qui perdent le plus contre les autres (poids $(1 - \\text{score})^2$, au plus 4 blocs chacun).",
         "<b>Mini-lots de 512</b> au lieu de 2048 : à partir des mêmes parties, chaque membre fait 4 fois plus de "
         "corrections de ses poids (il compense en partie ses 4 fois moins de données).",
         "<b>PBT</b> : tous les 1 M coups, si le dernier du tournoi interne est à plus de 10 points du premier, il est "
         "remplacé par une copie du premier.",
         "<b>Moyenne douce des poids</b> : à chaque itération, chaque membre se rapproche de 5 % de la moyenne des 4 membres."],
        "Corriger les défauts de C (membres à la traîne, données trop rares, membres qui divergent) tout en gardant "
        "plusieurs adversaires différents.",
        note="exemple : la part de self-play de chaque membre change à chaque itération")

version("PRINC", "principal + aides", [AI] * 6 + [PO] * 2 + [SP] * 8,
        [(0, 5, "6 blocs contre les 3 aides"), (6, 7, "2 contre\nle pool"), (8, 15, "8 blocs de self-play")],
        "Un <b>principal</b> (l'agent qu'on garde) et 3 <b>aides</b> chargés de trouver ses failles.",
        ["4 apprenants, mais un seul compte : le principal. Les aides ne jouent que contre lui (2 blocs chacun) et "
         "n'apprennent qu'à le battre.",
         "Tous les 1 M coups, chaque aide repart d'une copie du principal (les remises à zéro sont décalées entre aides).",
         "Le principal joue aussi 2 blocs contre ses instantanés (pris tous les 500 000 coups), tirés en <b>PFSP</b> : "
         "plus souvent ceux contre qui il gagne mal.",
         "Le reste (8 blocs) est du self-play."],
        "Inspiré d'AlphaStar : des « exploiteurs » qui cherchent sans arrêt les points faibles du principal, pour "
        "l'obliger à les corriger, et le pool pour qu'il n'oublie pas.")

version("PRINCN", "principal + aides", [AI] * 6 + [PO] * 2 + [SP] * 8,
        [(0, 5, "6 blocs contre les 3 aides"), (6, 7, "2 contre\nle pool"), (8, 15, "8 blocs de self-play")],
        "Comme PRINC, mais les aides repartent de zéro au lieu de partir d'une copie du principal.",
        ["Même répartition des blocs que PRINC.",
         "Tous les 1,5 M coups, chaque aide est remplacé par un <b>réseau neuf</b> (poids au hasard), au lieu d'une "
         "copie du principal."],
        "Une aide copiée du principal cherche ses failles « de l'intérieur », avec le même style. Une aide neuve "
        "développe un style à chaque fois différent, et peut trouver d'autres failles.")

version("PRINC2", "principal + aides", [AI] * 4 + [PO] * 2 + [SP] * 10,
        [(0, 3, "4 blocs contre les 2 aides"), (4, 5, "2 contre\nle pool"), (6, 15, "10 blocs de self-play")],
        "Comme PRINC, avec 2 aides au lieu de 3.",
        ["3 apprenants : le principal et 2 aides (copiés du principal tous les 1 M coups).",
         "Le principal joue 4 blocs contre ses aides, 2 contre le pool (PFSP) et 10 en self-play."],
        "Moins de pression des exploiteurs, plus de self-play : est-ce que PRINC avait trop d'aides ?")

version("PRINC_SP", "principal + aides", [AI] * 6 + [SP] * 10,
        [(0, 5, "6 blocs contre les 3 aides"), (6, 15, "10 blocs de self-play")],
        "PRINC sans le pool : les 2 blocs contre les anciennes versions passent en self-play.",
        ["Même principal et mêmes 3 aides que PRINC.",
         "Plus aucun bloc contre le pool : 6 blocs contre les aides et 10 en self-play."],
        "Expérience d'ablation : le pool sert-il encore à quelque chose quand on a déjà des exploiteurs ?")

version("PRINC_AIDES", "principal + aides", [AI] * 16,
        [(0, 15, "16 blocs contre les 4 aides (4 chacun) — ni self-play, ni pool")],
        "Le principal ne joue <i>que</i> contre ses aides.",
        ["5 apprenants : le principal et 4 aides, copiés du principal tous les 1 M coups (remises à zéro décalées).",
         "Juste après une copie, un aide est identique au principal ; il s'en écarte ensuite pour l'exploiter.",
         "Le principal n'apprend que de son camp : il reçoit 2 fois moins de données que A au même budget."],
        "Cas extrême de PRINC_SP : un adversaire qui cherche toujours vos failles suffit-il, sans self-play ?")

ORDRE = ["A", "B", "C", "C_STAB", "PRINC", "PRINCN", "PRINC2", "PRINC_SP", "PRINC_AIDES"]

LEXIQUE = [
    ("Coup", "Un demi-coup, joué par un joueur. Le <b>budget</b> d'une version (8 M) compte les coups joués dans toutes "
     "ses parties d'entraînement, quel que soit le joueur."),
    ("PPO", "L'algorithme d'apprentissage. Le réseau joue des parties, puis augmente la probabilité des coups qui ont "
     "mené à la victoire et baisse celle des coups qui ont mené à la défaite."),
    ("Apprenant", "Un réseau qui s'entraîne : ses poids changent au fil des parties. Une version en a de 1 à 5. "
     "<b>Chaque apprenant n'apprend que des coups qu'il a joués lui-même.</b>"),
    ("Self-play", "L'apprenant joue contre lui-même : il tient les deux camps, donc il apprend de tous les coups de la partie."),
    ("Itération, bloc", "512 parties tournent en parallèle, réparties en 16 blocs de 32. Une itération = chaque partie "
     "avance de 32 coups (512 × 32 = 16 384 coups), puis PPO met à jour les poids. On recommence <b>489 fois</b> pour "
     "atteindre 8 M coups. À chaque itération, on retire « qui joue contre qui » dans les 16 blocs."),
    ("Instantané, pool", "Un instantané est une copie figée d'un apprenant (il n'apprend plus), prise à intervalles "
     "réguliers. Le pool garde les 16 derniers : ce sont des adversaires « du passé »."),
    ("PFSP", "Façon de tirer un adversaire dans le pool : plus souvent ceux contre qui on a un mauvais score "
     "(poids $(1 - \\text{score})^2$), pour travailler ses points faibles."),
    ("Population", "Plusieurs apprenants qui jouent entre eux et se partagent le budget."),
    ("Principal, aide", "Le principal est l'agent qu'on veut rendre fort. Les aides (exploiteurs) ne jouent que contre "
     "lui, avec pour seul but de le battre : ils lui montrent ses failles."),
    ("Représentant", "L'agent qu'on évalue pour une version : le principal s'il y en a un, sinon le gagnant d'un "
     "tournoi entre les membres."),
    ("Graine", "Le point de départ du hasard (poids initiaux, tirages). Chaque version a été lancée avec 5 graines ; "
     "« ± » donne l'écart-type entre graines."),
    ("Elo", "Une note de niveau : 400 points d'écart veulent dire que le meilleur marque environ 91 % des points "
     "(victoire = 1, nulle = ½) ; 100 points, environ 64 %. Ici l'aléatoire vaut 0."),
]


def latex(txt):
    """Petites formules pour reportlab (pas de LaTeX dans les paragraphes) : $(1 - \\text{score})^2$ -> (1 − score)²."""
    return txt.replace("$(1 - \\text{score})^2$", "(1 − score)²")


def main():
    os.makedirs(FIG, exist_ok=True)
    S = styles()
    e = json.load(open(ELO))
    R = dict(zip(e["noms"], e["elo"]))
    st = []
    st.append(Paragraph("Gardner : les 9 versions d'entraînement et leur Elo", S["titre"]))
    st.append(Paragraph("Ce que fait chaque version, schémas à l'appui ; les Elo du tournoi sont à la fin.", S["sous"]))

    st.append(Paragraph("1. Le cadre", S["h1"]))
    st.append(Paragraph(
        "On cherche la meilleure façon d'entraîner une IA aux échecs de Gardner (échiquier 5×5, bibliothèque Pgx) : "
        "<b>contre qui doit-elle jouer pendant qu'elle apprend ?</b> Elle-même, ses anciennes versions, d'autres IA qui "
        "apprennent en même temps, des adversaires chargés de trouver ses failles ? Chaque version ci-dessous est une "
        "réponse à cette question.", S["p"]))
    st.append(Paragraph(
        "Tout le reste est identique d'une version à l'autre : même réseau (acteur-critique, convolutions à 32 canaux, "
        "2 blocs résiduels), même algorithme (PPO), même budget de <b>8 M coups</b>, mêmes réglages. Chaque version a été "
        "entraînée avec <b>5 graines</b> sur GPU, avec des sauvegardes à 1, 2, 4 et 8 M coups.", S["p"]))
    st.append(Paragraph("Lexique", S["h2"]))
    st.append(tableau(["Terme", "Sens"], [[t, latex(d)] for t, d in LEXIQUE], S, [3.2 * cm, 14.2 * cm]))

    st.append(PageBreak())
    st.append(Paragraph("2. Comment lire les schémas", S["h1"]))
    st.append(Paragraph(
        "Chaque schéma montre une itération : les <b>16 blocs</b> de 32 parties, de gauche à droite. Un bloc est dessiné "
        "comme un carré coupé en deux : la moitié haute est un camp, la moitié basse l'autre camp. La couleur dit "
        "<b>qui joue ce camp</b>. Le bleu foncé est l'agent qu'on évalue à la fin.", S["p"]))
    st.append(Paragraph(
        "Comme chaque apprenant n'apprend que de ses propres coups, <b>la surface bleu foncé est la part des parties "
        "qui entraîne réellement l'agent évalué</b>. En self-play (carré tout bleu), il apprend des deux camps ; contre "
        "un aide ou un instantané, d'un seul. Cette part est donnée sous chaque schéma.", S["p"]))
    st.append(Paragraph("Combien de fois ce schéma est-il répété ?", S["h2"]))
    st.append(tableau(["", "Valeur"], [
        ["Parties en parallèle", "512 (16 blocs × 32)"],
        ["Une itération", "chaque partie avance de 32 coups : 512 × 32 = 16 384 coups, puis mise à jour des poids"],
        ["Nombre d'itérations", "<b>489</b> (8 M ÷ 16 384), identique pour toutes les versions"],
        ["Tirage de « qui joue contre qui »", "refait à chaque itération : les pourcentages des schémas sont des moyennes "
         "sur les 489 itérations (aides, instantanés et membres changent d'une fois à l'autre)"],
        ["Longueur d'une partie", "environ 70 coups au début de l'entraînement, 45 à 55 à la fin : une partie dure donc "
         "2 à 3 itérations"],
        ["Parties jouées par run", "environ 180 000 (de 163 000 à 216 000 selon la version et la graine)"],
    ], S, [4.6 * cm, 12.8 * cm]))
    st.append(Paragraph(
        "Détail d'implémentation : une partie n'est pas arrêtée à la fin d'une itération, elle continue à la suivante. "
        "Comme l'appariement est retiré entre-temps, une partie commencée par exemple contre un aide peut se terminer "
        "contre un instantané. Cela ne change rien pour A (toujours du self-play) et touche toutes les autres versions de "
        "la même façon ; les proportions des schémas restent exactes en nombre de coups.", S["note"]))

    for k, v in enumerate(ORDRE):
        d = VERSIONS[v]
        f = schema(v, d["blocs"], d["etiquettes"], d["note"])
        bloc = [Paragraph(f"{v} <font color='{TEXTE2}' size='9'>— {d['famille']}</font>", S["h1"] if k == 0 else S["h1"]),
                Paragraph(d["idee"], S["p"]),
                figure(f, 16.5),
                Paragraph(f"<font color='{TEXTE2}'>Part des données qui entraîne l'agent évalué : "
                          f"<b>{100 * part_agent(d['blocs']):.0f} %</b>"
                          + (" (en moyenne : le self-play va aux membres qui perdent)" if v == "C_STAB" else "")
                          + "</font>", S["note"]),
                Spacer(1, 4),
                Paragraph("<b>Comment ça marche</b>", S["p"])]
        bloc += [Paragraph("• " + latex(x), S["p"]) for x in d["comment"]]
        bloc += [Paragraph("<b>Pourquoi l'essayer</b> — " + d["pourquoi"], S["p"]), Spacer(1, 8)]
        st.append(KeepTogether(bloc))

    st.append(Paragraph("3. Récapitulatif", S["h1"]))
    # apprenants, blocs self-play, pool, aides, entre membres (pour toute la version)
    REC = {"A": (1, 16, 0, 0, 0), "B": (1, 12, 4, 0, 0), "C": (4, 0, 0, 0, 16), "C_STAB": (4, 8, 0, 0, 8),
           "PRINC": (4, 8, 2, 6, 0), "PRINCN": (4, 8, 2, 6, 0), "PRINC2": (3, 10, 2, 4, 0), "PRINC_SP": (4, 10, 0, 6, 0),
           "PRINC_AIDES": (5, 0, 0, 16, 0)}
    rec = [[f"<b>{v}</b>", VERSIONS[v]["famille"], *REC[v], f"{100 * part_agent(VERSIONS[v]['blocs']):.0f} %"]
           for v in ORDRE]
    st.append(tableau(["Version", "Famille", "Réseaux", "Blocs self-play", "Blocs pool", "Blocs aides",
                       "Blocs entre membres", "Données pour l'agent"], rec, S,
                      [2.6 * cm, 3 * cm, 1.6 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm, 2.2 * cm, 2.4 * cm],
                      num_cols=(2, 3, 4, 5, 6, 7)))
    st.append(Paragraph("Pour C_STAB, les 8 blocs de self-play sont partagés entre les 4 membres selon leurs résultats ; "
                        "le tableau compte les blocs de toute la population (8 entre membres, 8 en self-play).", S["note"]))

    # ------------------------------------------------------------------ Elo
    st.append(PageBreak())
    st.append(Paragraph("4. Les Elo", S["h1"]))
    st.append(Paragraph(
        f"Tournoi entre les {sum(1 for n in R if '@' in n)} agents (9 versions × 5 graines × 4 budgets) et 5 baselines, "
        f"{int(sum(e['parties']) / 2):,} parties".replace(",", " ") +
        " ; Elo par Bradley-Terry (aléatoire = 0), réseaux joués à température 0,5. Moyenne ± écart-type sur les 5 graines.",
        S["p"]))
    lignes = []
    for v in ORDRE:
        cel = []
        for b in ["1M", "2M", "4M", "8M"]:
            x = np.array([R[f"{v}_s{g}@{b}"] for g in range(5) if f"{v}_s{g}@{b}" in R])
            cel.append((x.mean(), x.std(ddof=1)))
        best = max((R[f"{v}_s{g}@8M"], g) for g in range(5))
        lignes.append((cel[-1][0], v, cel, best))
    lignes.sort(reverse=True)
    st.append(tableau(["Version", "1 M", "2 M", "4 M", "8 M", "meilleure graine à 8 M"],
                      [[f"<b>{v}</b>"] + [f"{m:.0f} ± {s:.0f}" for m, s in cel[:3]] + [f"<b>{cel[3][0]:.0f} ± {cel[3][1]:.0f}</b>"]
                       + [f"{best[0]:.0f} (graine {best[1]})"] for _, v, cel, best in lignes], S,
                      [3 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.8 * cm, 3.6 * cm], num_cols=(1, 2, 3, 4, 5)))
    st.append(Spacer(1, 6))
    nb = dict(aleatoire="Aléatoire", glouton="Glouton (1 coup)", minimax2="Minimax profondeur 2 (matériel)",
              pgx="Pgx seul (AlphaZero de référence)", pgx_mcts8="Pgx + MCTS 8 simulations")
    st.append(tableau(["Baseline", "Elo"], [[nb[b], f"{R[b]:.0f}"] for b in sorted(nb, key=lambda b: -R[b])], S,
                      [8 * cm, 2.4 * cm], num_cols=(1,)))
    st.append(Spacer(1, 6))
    st.append(figure(os.path.join(FIG, "elo_echelle.png"), 17.2))

    def pied(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7)
        canvas.setFillColor(colors.HexColor(TEXTE2))
        canvas.drawString(1.8 * cm, 1.1 * cm, "Gardner — les versions d'entraînement")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, str(doc.page))
        canvas.restoreState()

    out = os.path.join(DEST, "rapport_versions.pdf")
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title="Gardner : les versions d'entraînement et leur Elo")
    doc.build(st, onFirstPage=pied, onLaterPages=pied)
    print(out)


if __name__ == "__main__":
    main()
