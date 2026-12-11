"""A2C contre PPO à appariements égaux : tableaux (Markdown) et figures.

    PYTHONPATH=. python3 8_a2c/analyse_a2c.py --runs <dossier des runs A2C> --elo 8_a2c/resultats/elo_a2c.json \
        --md 8_a2c/analyse_a2c.md --fig 8_a2c/fig

Elo PPO : 4_tournoi_elo/resultats/elo.json (tournoi principal). Elo A2C : placement de 8_a2c/tournoi_a2c.py (mêmes
Elo de référence). Journaux : runs A2C (Kaggle) et 3_versions_gpu/resultats/modal (PPO).
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from outils.chemins import ELO, VERSIONS_GPU

VERSIONS = ["A", "B", "C_STAB", "PRINC_SP"]
BUDGETS = ["1M", "2M", "4M", "8M"]
BLEU, ROUGE = "#2a62b8", "#c0392b"


def elo_par_run(e, suffixe):
    """{(version, graine, budget): elo} pour les noms <version><suffixe>_s<g>@<budget>."""
    res = {}
    for nom, r in zip(e["noms"], e["elo"]):
        m = re.fullmatch(r"(.+)_s(\d)@(\d+M)", nom)
        if m and m[1].endswith(suffixe) and m[1][:len(m[1]) - len(suffixe)] in VERSIONS:
            v = m[1][:len(m[1]) - len(suffixe)] if suffixe else m[1]
            res[(v, int(m[2]), m[3])] = r
    return res


def journal(d):
    it, ev = [], []
    for l in open(os.path.join(d, "journal.jsonl")):
        x = json.loads(l)
        if x["type"] == "iter":
            it.append((x["coups"], np.mean([a["entropie"] for a in x["agents"]]), x["decisives"], x["finies"]))
        elif x["type"] == "eval" and x["agent"] == 0:
            ev.append((x["coups"], x["glouton"]["score"]))
    return np.array(it), np.array(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--elo", required=True, help="classement contenant les A2C")
    ap.add_argument("--ppo", default=str(ELO), help="classement d'où lire PPO et les bases (par défaut le tournoi principal)")
    ap.add_argument("--md", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    E_ppo = json.load(open(a.ppo))
    ppo = elo_par_run(E_ppo, "")
    e_a2c = json.load(open(a.elo))
    a2c = elo_par_run(e_a2c, "_A2C")
    ent = elo_par_run(e_a2c, "_A2C_ENT")
    bas = {n: (b, h) for n, b, h in zip(e_a2c["noms"], e_a2c["bas"], e_a2c["haut"])}
    ref = dict(zip(E_ppo["noms"], E_ppo["elo"]))

    L = ["# A2C contre PPO (mêmes appariements, même budget, même réseau)", ""]
    L += [f"Elo (aléatoire = 0). A2C : {os.path.basename(a.elo)} ; PPO et bases : {os.path.basename(a.ppo)}.", ""]
    L += ["## Elo selon le budget (moyenne ± écart-type sur les graines)", "",
          "| Version | méthode | graines | 1M | 2M | 4M | 8M |", "|---|---|---|---|---|---|---|"]
    for v in VERSIONS:
        for nom, D in (("PPO", ppo), ("A2C", a2c), ("A2C entropie 0,05", ent)):
            gr = sorted({g for (vv, g, b) in D if vv == v})
            cel = []
            for b in BUDGETS:
                xs = [D[(v, g, b)] for g in gr if (v, g, b) in D]
                cel.append(f"{np.mean(xs):.0f} ± {np.std(xs):.0f}" if len(xs) > 1 else (f"{xs[0]:.0f}" if xs else "-"))
            L.append(f"| {v} | {nom} | {len(gr)} | " + " | ".join(cel) + " |")
    L += ["", f"Références : aléatoire 0, glouton {ref['glouton']:.0f}, minimax2 {ref['minimax2']:.0f}, "
          f"Pgx seul {ref['pgx']:.0f}, Pgx + MCTS 8 {ref['pgx_mcts8']:.0f}.", ""]
    L += ["## Chaque run A2C (Elo, IC 95 % du bootstrap)", "",
          "| Run | 1M | 2M | 4M | 8M |", "|---|---|---|---|---|"]
    for suf, D in (("_A2C", a2c), ("_A2C_ENT", ent)):
        for v in VERSIONS:
            for g in sorted({g for (vv, g, b) in D if vv == v}):
                cel = []
                for b in BUDGETS:
                    n = f"{v}{suf}_s{g}@{b}"
                    cel.append(f"{D[(v, g, b)]:.0f} [{bas[n][0]:.0f}, {bas[n][1]:.0f}]" if (v, g, b) in D else "-")
                L.append(f"| {v}{suf} s{g} | " + " | ".join(cel) + " |")

    # mesures contre les ancres (256 parties, T = 0,5) et exploiteur (PPO, 2 M), représentant à 8 M
    L += ["", "## Ancres et exploitabilité (représentant à 8 M ; moyenne ± écart-type, n = runs mesurés)", "",
          "| Version | méthode | n | aléatoire | glouton | Pgx seul | exploiteur (score contre l'agent) |", "|---|---|---|---|---|---|---|"]
    def ancres(d):
        r, n = {}, os.path.basename(d)
        f = os.path.join(d, "ancres.json")
        if os.path.exists(f):
            r.update({k: x["score"] for k, x in json.load(open(f))["ancres"].get(n, {}).items()})
        f = os.path.join(d, "X", "resultat.json")
        if os.path.exists(f):
            r["X"] = json.load(open(f))["score"]
        return r
    for v in VERSIONS:
        for meth, motif in (("PPO", str(VERSIONS_GPU / "resultats/modal" / f"{v}_b8M_s*_gpu")),
                            ("A2C", os.path.join(a.runs, f"{v}_A2C_b8M_s*_gpu")),
                            ("A2C entropie 0,05", os.path.join(a.runs, f"{v}_A2C_ENT_b8M_s*_gpu"))):
            rs = [ancres(d) for d in sorted(glob.glob(motif))]
            rs = [r for r in rs if r]
            cel = []
            for k in ("aleatoire", "glouton", "pgx", "X"):
                xs = [r[k] for r in rs if k in r]
                cel.append(f"{np.mean(xs):.0%} ± {np.std(xs):.0%}" if xs else "-")
            L.append(f"| {v} | {meth} | {len(rs)} | " + " | ".join(cel) + " |")

    # entropie et parties décisives : effondrement de la politique
    L += ["", "## Entropie de la politique (moyenne des apprenants) et parties décisives", "",
          "| Run | entropie à 0,5 M | à 2 M | à 8 M | décisives / finies, dernière itération |", "|---|---|---|---|---|"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for d, coul, lab in [(x, ROUGE, "A2C") for x in sorted(glob.glob(os.path.join(a.runs, "*_A2C_b8M_s*_gpu")))] + \
                        [(x, "#e08e0b", "A2C entropie 0,05") for x in sorted(glob.glob(os.path.join(a.runs, "*_A2C_ENT_b8M_s*_gpu")))] + \
                        [(x, BLEU, "PPO") for v in VERSIONS for x in sorted(glob.glob(str(VERSIONS_GPU / "resultats/modal" / f"{v}_b8M_s*_gpu")))]:
        if not os.path.exists(os.path.join(d, "journal.jsonl")):
            continue
        it, ev = journal(d)
        if len(it) < 400:                           # run incomplet ou planté
            continue
        ax[0].plot(it[:, 0] / 1e6, it[:, 1], color=coul, alpha=0.35, lw=1, label=lab)
        if len(ev):
            ax[1].plot(ev[:, 0] / 1e6, ev[:, 1], color=coul, alpha=0.35, lw=1, label=lab)
        if lab.startswith("A2C"):
            e_at = lambda c: it[np.argmin(np.abs(it[:, 0] - c)), 1]
            L.append(f"| {os.path.basename(d).replace('_b8M', '').replace('_gpu', '')} | {e_at(5e5):.2f} | {e_at(2e6):.2f} | "
                     f"{e_at(8e6):.2f} | {int(it[-1, 2])} / {int(it[-1, 3])} |")
    for k, t in enumerate(("Entropie de la politique", "Score contre glouton (128 parties, T = 0,5)")):
        ax[k].set_xlabel("demi-coups simulés (M)"); ax[k].set_title(t, fontsize=10)
        h, l = ax[k].get_legend_handles_labels(); u = dict(zip(l, h)); ax[k].legend(u.values(), u.keys(), fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "a2c_entropie_glouton.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.3))
    x = np.arange(len(BUDGETS))
    for k, v in enumerate(VERSIONS):
        for D, coul, ls, meth in ((ppo, BLEU, "-", "PPO"), (a2c, ROUGE, "--", "A2C"), (ent, "#e08e0b", ":", "A2C ent. 0,05")):
            m = [np.mean([D[(v, g, b)] for (vv, g, bb) in D if vv == v and bb == b]) if any(vv == v and bb == b for (vv, g, bb) in D) else np.nan for b in BUDGETS]
            ax.plot(x, m, ls, color=coul, marker="o", ms=3, alpha=0.4 + 0.15 * k, label=f"{v} {meth}")
    ax.axhline(ref["glouton"], color="gray", lw=0.8, ls=":"); ax.text(3.05, ref["glouton"], "glouton", fontsize=8, va="center")
    ax.set_xticks(x, BUDGETS); ax.set_ylabel("Elo (aléatoire = 0)"); ax.set_xlabel("budget")
    ax.legend(fontsize=6.5, ncol=3); fig.tight_layout(); fig.savefig(os.path.join(a.fig, "a2c_elo_budget.png"), dpi=130)
    open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
