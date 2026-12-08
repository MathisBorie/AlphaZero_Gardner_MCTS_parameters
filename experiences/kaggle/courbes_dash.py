"""Données de la page « courbes de convergence » à partir des sorties rapatriées (experiences/runs_kaggle/).

    python courbes_dash.py        # écrit dash/courbes.json et dash/finaux.json

courbes.json : une ligne par (run, mesure, point) pour l'agent représentant du run :
  - glouton, aleatoire : taux de victoire en évaluation (128 parties, température 0,5), tous les 1 M coups ;
  - entropie : entropie moyenne de la politique pendant l'entraînement, moyennée par tranche de 0,25 M coups.
finaux.json : taux de victoire final (256 parties) contre aléatoire, glouton, Pgx, et contre l'exploiteur 2 M ;
  casse_M : coups (en M) qu'il faut à l'exploiteur pour que son score lissé atteigne 50 % contre l'agent.
membres.json : victoires contre le glouton de chaque membre (pas seulement le représentant), tous les 1 M coups.
Une prolongation (run repris à 6 M jusqu'à 12 M) reçoit d'abord les points de son run source : courbes de 0 à 12 M.
"""
import glob
import json
import os

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIES = os.path.join(ICI, "..", "runs_kaggle")
DEST = os.path.join(ICI, "dash")
TRANCHE = 2.5e5

GROUPE = {v: "un apprenant" for v in ("A", "B", "B50", "BPFSP", "AZ", "BAZ")}
GROUPE.update({v: "principal + aides" for v in ("PRINC", "PRINCN", "LIGUE")})


def journal(d):
    """Lignes du journal d'un run ; pour une reprise (prolongation), d'abord celles du run source jusqu'au départ."""
    lignes = [json.loads(l) for l in open(os.path.join(d, "journal.jsonl"))]
    cfg = next((e for e in lignes if e["type"] == "config"), {})
    rep = cfg.get("reprise")
    if rep:
        src = os.path.basename(os.path.dirname(rep["source"]))
        js = sorted(glob.glob(os.path.join(SORTIES, "*", src, "journal.jsonl")))
        if js:
            avant = [json.loads(l) for l in open(js[0])]
            return [e for e in avant if e["type"] != "config" and e.get("coups", 0) < rep["depart"]] + lignes
    return lignes


def main():
    os.makedirs(DEST, exist_ok=True)
    courbes, finaux, membres = [], [], []
    for f in sorted(glob.glob(os.path.join(SORTIES, "*", "*", "resume.json"))):
        d = os.path.dirname(f)
        r = json.load(open(f))
        if r["budget"] < 1e6 or not os.path.exists(os.path.join(d, "journal.jsonl")) or d.endswith("_gpu"):   # tests GPU à part
            continue
        var, g, rep = r["variante"], r["graine"], r["representant"]
        run = f"{var} · {r['budget'] / 1e6:g} M · graine {g}"
        base = dict(run=run, variante=var, graine=g, budget_M=r["budget"] / 1e6,
                    groupe=GROUPE.get(var, "population"))
        tranches, evals, mem = {}, {}, {}
        for e in journal(d):
            if e["type"] == "eval":
                mem.setdefault((e["agent"], round(e["coups"] / 1e6, 3)), []).append(e["glouton"]["victoires"])
            if e["type"] == "eval" and e["agent"] == rep:              # deux évaluations au même point : moyenne
                for m in ("glouton", "aleatoire"):
                    evals.setdefault((m, round(e["coups"] / 1e6, 3)), []).append(e[m]["victoires"])
            elif e["type"] == "iter":
                k = int((e["coups"] - 1) // TRANCHE)
                tranches.setdefault(k, []).append(e["agents"][rep]["entropie"])
        for (m, c), xs in sorted(evals.items()):
            courbes.append(dict(base, mesure=m, coups_M=c, valeur=round(float(np.mean(xs)), 4)))
        for k, xs in sorted(tranches.items()):
            courbes.append(dict(base, mesure="entropie", coups_M=round((k + 1) * TRANCHE / 1e6, 3),
                                valeur=round(float(np.mean(xs)), 4)))
        nb_agents = len({a for a, _ in mem})
        if nb_agents > 1:
            for (a, c), xs in sorted(mem.items()):
                membres.append(dict(base, agent=a, representant=(a == rep), coups_M=c, valeur=round(float(np.mean(xs)), 4)))
        ligne = dict(base)
        a = os.path.join(d, "ancres.json")
        if os.path.exists(a):
            an = list(json.load(open(a))["ancres"].values())
            if an:
                for k, v in an[0].items():
                    ligne[k] = round(v["victoires"], 4)
        x = os.path.join(d, "X", "resultat.json")
        if os.path.exists(x):
            ligne["vs_exploiteur"] = round(json.load(open(x))["defaites"], 4)
        cx = os.path.join(d, "X", "courbe.jsonl")
        if os.path.exists(cx):
            pts = [json.loads(l) for l in open(cx)]
            ligne["casse_M"] = next((round(p["coups"] / 1e6, 2) for p in pts if p["score"] >= 0.5), None)
        finaux.append(ligne)
    code = open(os.path.abspath(__file__)).read()
    meta = [dict(label="courbes_dash.py", value=code, type="code", lang="python"),
            dict(label="Entrée", value="experiences/runs_kaggle/<noyau>/<tâche>/ (resume.json, journal.jsonl, ancres.json, X/resultat.json)")]
    json.dump(dict(rows=courbes, meta=meta), open(os.path.join(DEST, "courbes.json"), "w"), ensure_ascii=False)
    json.dump(dict(rows=finaux, meta=meta), open(os.path.join(DEST, "finaux.json"), "w"), ensure_ascii=False)
    json.dump(dict(rows=membres, meta=meta), open(os.path.join(DEST, "membres.json"), "w"), ensure_ascii=False)
    print(len(courbes), "points,", len(finaux), "runs,", len(membres), "points membres")


if __name__ == "__main__":
    main()
