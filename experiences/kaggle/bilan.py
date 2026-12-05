"""Bilan (taux de victoire) des tâches rapatriées (experiences/runs_kaggle/<noyau>/<tâche>/) : ancres, exploiteur, tournoi croisé.

    python bilan.py                       # tableau par variante (moyenne ± écart-type sur les graines)
    python bilan.py --croise croise.json  # ajoute le score moyen au tournoi croisé (fichier de ligue.py eval --croise)
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIES = os.path.join(ICI, "..", "runs_kaggle")


def taches():
    res = {}
    for d in sorted(glob.glob(os.path.join(SORTIES, "*", "*", "resume.json"))):
        d = os.path.dirname(d)
        r = json.load(open(os.path.join(d, "resume.json")))
        if r["budget"] < 1e6:
            continue
        x = os.path.join(d, "X", "resultat.json")
        a = os.path.join(d, "ancres.json")
        ligne = dict(id=os.path.basename(d), dossier=d, var=r["variante"] + ("_gpu" if d.endswith("_gpu") else ""), graine=r["graine"], budget=r["budget"],
                     minutes=r["minutes"], debit=r.get("debit"))
        if os.path.exists(a):
            an = json.load(open(a))["ancres"]
            if an:
                sc = list(an.values())[0]
                for k, v in sc.items():
                    ligne[k] = v["victoires"]                      # taux de victoire (pas le score avec ½ nulle)
        if os.path.exists(x):
            ligne["vs_exploiteur"] = json.load(open(x))["defaites"]   # victoires de l'agent contre son exploiteur
        res[ligne["id"]] = ligne
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--croise")
    a = ap.parse_args()
    t = taches()
    if a.croise and os.path.exists(a.croise):
        cr = json.load(open(a.croise))["croise"]
        tot = defaultdict(list)
        for k, v in cr.items():
            x, y = k.split("|")
            tot[x].append(v["score"])
            tot[y].append(1 - v["score"])
        for i, l in t.items():
            if i in tot:
                l["croise"] = float(np.mean(tot[i]))
    cols = ["aleatoire", "glouton", "pgx", "vs_exploiteur", "croise", "minutes"]
    par = defaultdict(list)
    for l in t.values():
        par[(l["var"], l["budget"])].append(l)
    print(f"{'variante':10s} {'budget':>6s} {'n':>2s} " + " ".join(f"{c:>13s}" for c in cols))
    for (v, b), ls in sorted(par.items(), key=lambda x: -np.mean([l.get("croise", l.get("pgx", 0)) for l in x[1]])):
        cases = []
        for c in cols:
            xs = [l[c] for l in ls if l.get(c) is not None]
            if not xs:
                cases.append(f"{'—':>13s}")
            elif c == "minutes":
                cases.append(f"{np.mean(xs):13.0f}")
            else:
                cases.append(f"{np.mean(xs) * 100:7.0f} ± {np.std(xs) * 100:3.0f}")
        print(f"{v:10s} {b / 1e6:5.0f}M {len(ls):2d} " + " ".join(cases))
    json.dump(t, open(os.path.join(ICI, "bilan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
