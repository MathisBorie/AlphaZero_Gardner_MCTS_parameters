"""Placement rapide de nouveaux agents sur un classement Elo existant (sans refaire de tournoi).

Chaque nouveau joueur joue quelques centaines de parties contre des « ancres » dont l'Elo est connu ; on estime
son Elo par maximum de vraisemblance (Bradley-Terry, nulle = ½), les Elo des ancres restant fixes. Écart-type par
l'information de Fisher. Moins précis qu'un tournoi (±25 Elo environ par agent), mais quelques minutes de calcul.

    python3 placement_rapide.py --motif _NC_ --classement elo.json --sortie placement_nc.json
    python3 placement_rapide.py --motif _AZ_ --classement elo_avec_az.json --mode az --sortie placement_az.json
"""
import argparse
import base64
import gzip
import json
import pathlib
import re

import numpy as np

ICI = pathlib.Path(__file__).resolve().parent
TOURNOI = ICI / "runs_kaggle" / "tournoi"
POINTS = ["1M", "2M", "4M", "8M"]


def choisir_ancres(E, n=25, bas=80, haut=680):
    """~n ancres réparties régulièrement en Elo sur [bas, haut] (réseaux bruts, rapides) + baselines.
    Beaucoup d'ancres différentes plutôt que beaucoup de parties contre peu d'ancres : même précision statistique,
    mais l'erreur propre à chaque ancre et les effets de style (non-transitivité) se moyennent."""
    bases = [b for b in ("aleatoire", "glouton", "pgx", "minimax2") if b in E]
    bruts = {k: r for k, r in E.items() if "@" in k and "+" not in k}
    pris = []
    for c in np.linspace(bas, haut, n - len(bases)):
        k = min((k for k in bruts if k not in pris), key=lambda k: abs(bruts[k] - c))
        pris.append(k)
    return bases + pris


def ajuster(res, E, a_priori=0.1):
    """Elo de chaque nouveau joueur, ancres fixes : Newton sur la log-vraisemblance (1 paramètre par joueur)."""
    c = np.log(10) / 400
    par = {}
    for a, b, v, nu, d in res:
        par.setdefault(a, []).append((E[b], v + nu / 2, v + nu + d))
    out = {}
    for a, L in par.items():
        Rj = np.array([x[0] for x in L]); S = np.array([x[1] for x in L]) + a_priori / 2; n = np.array([x[2] for x in L]) + a_priori
        R = float(np.average(Rj, weights=n))
        for _ in range(100):
            p = 1 / (1 + 10 ** (-(R - Rj) / 400))
            g = c * (S - n * p).sum(); h = c * c * (n * p * (1 - p)).sum()
            R += g / h
            if abs(g / h) < 1e-3:
                break
        out[a] = dict(elo=R, et=float(1 / np.sqrt(h)), parties=int(n.sum() - a_priori * len(L)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motif", required=True, help="regex sur le nom du dossier de run, ex. ^C_(MB_)?AZ_b8M")
    ap.add_argument("--classement", default="elo.json")
    ap.add_argument("--mode", default="")
    ap.add_argument("--unites", type=int, default=1, help="paquets de 8 parties par ancre")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--mcts8", action="store_true", help="placer aussi les joueurs +MCTS8 (mode az)")
    a = ap.parse_args()
    e = json.loads((TOURNOI / a.classement).read_text())
    E = dict(zip(e["noms"], e["elo"]))
    runs = sorted({p.name for p in (ICI / "runs_kaggle" / "modal").glob("*_b8M_s*_gpu") if re.search(a.motif, p.name)})
    nouveaux = [re.sub(r"_b8M(_s\d)_gpu", r"\1", r) + "@" + pt for r in runs for pt in POINTS]
    if a.mcts8:
        nouveaux += [n + "+MCTS8" for n in nouveaux if n.endswith("@8M")]
    ancres = choisir_ancres(E)
    print(len(nouveaux), "joueurs à placer ;", len(ancres), "ancres :", {n: round(E[n]) for n in ancres}, flush=True)
    import modal
    f = modal.Function.from_name("gardner-ligue", "placement")
    res = json.loads(gzip.decompress(base64.b64decode(f.remote(nouveaux, ancres, a.unites, a.mode))))
    P = ajuster(res, E)
    (TOURNOI / a.sortie).write_text(json.dumps(dict(classement=a.classement, ancres={n: E[n] for n in ancres},
                                                    joueurs=P, resultats=res), indent=0))
    print(len(res) * 8, "parties ; écart-type médian", round(float(np.median([x["et"] for x in P.values()]))), "Elo")


if __name__ == "__main__":
    main()
