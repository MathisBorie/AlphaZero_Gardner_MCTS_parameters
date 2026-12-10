"""B contre A sur toutes les graines disponibles : différence moyenne, IC 95 % par bootstrap sur les graines (même
méthode que rapport/figures.py : rééchantillonnage indépendant des graines de chaque version, 20 000 tirages) et test
de Welch, à 4 M et à 8 M. Donne aussi, à titre indicatif, la version appariée par graine (même graine = même
initialisation du réseau).

    python 4_tournoi_elo/b_contre_a.py [--elo 4_tournoi_elo/resultats/elo_fusion.json] [--graines 0-14]
    python 4_tournoi_elo/b_contre_a.py --ancres [--graines 0-14]

Mode --ancres (sans tournoi, donc sans les anciens poids) : chaque run mesure lui-même, à chaque sauvegarde, son
score contre le modèle de Pgx (ancres.json, même protocole pour toutes les graines). Le score s est converti en
Elo par 538 + 400 log10(s / (1 - s)), où 538 est l'Elo de Pgx sur l'échelle fusionnée.
"""
import argparse
import json
import re

import numpy as np
from scipy import stats

from outils.chemins import TOURNOI


def diff_bootstrap(x, y, B=20000, graine=0):
    rng = np.random.default_rng(graine)
    d = rng.choice(x, (B, len(x))).mean(1) - rng.choice(y, (B, len(y))).mean(1)
    return np.mean(x) - np.mean(y), np.percentile(d, 2.5), np.percentile(d, 97.5)


def analyse(E, graines, points=("4M", "8M")):
    out = {}
    for p in points:
        a = {g: E[f"A_s{g}@{p}"] for g in graines if f"A_s{g}@{p}" in E}
        b = {g: E[f"B_s{g}@{p}"] for g in graines if f"B_s{g}@{p}" in E}
        x, y = np.array(list(b.values())), np.array(list(a.values()))
        m, lo, hi = diff_bootstrap(x, y)
        w = stats.ttest_ind(x, y, equal_var=False)
        comm = sorted(set(a) & set(b))
        dp = np.array([b[g] - a[g] for g in comm])
        tp = stats.ttest_rel([b[g] for g in comm], [a[g] for g in comm])
        out[p] = dict(n_A=len(y), n_B=len(x), A=[y.mean(), y.std(ddof=1)], B=[x.mean(), x.std(ddof=1)],
                      diff=m, ic95=[lo, hi], welch_t=float(w.statistic), welch_p=float(w.pvalue),
                      welch_ddl=float(w.df), apparie_diff=float(dp.mean()), apparie_p=float(tp.pvalue),
                      corr_graines=float(np.corrcoef([a[g] for g in comm], [b[g] for g in comm])[0, 1]))
    return out


def elo_ancres(graines, elo_pgx=538.0):
    import glob
    E = {}
    for v in ("A", "B"):
        for g in graines:
            d = sorted(glob.glob(str(TOURNOI.parent / f"**/{v}_b8M_s{g}_gpu/ancres.json"), recursive=True))
            if not d:
                continue
            for k, r in json.load(open(d[0]))["ancres"].items():
                m = re.fullmatch(r".*pt_(\d+M)", k)
                if m:
                    s = min(max(r["pgx"]["score"], 1e-3), 1 - 1e-3)
                    E[f"{v}_s{g}@{m[1]}"] = elo_pgx + 400 * np.log10(s / (1 - s))
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    _t5 = TOURNOI / "resultats" / "elo_fusion_t5.json"
    ap.add_argument("--elo", default=str(_t5 if _t5.exists() else TOURNOI / "resultats" / "elo_fusion.json"))
    ap.add_argument("--graines", default="0-14")
    ap.add_argument("--out")
    ap.add_argument("--ancres", action="store_true", help="score contre Pgx des ancres.json, sans tournoi")
    a = ap.parse_args()
    g0, g1 = map(int, a.graines.split("-"))
    if a.ancres:
        E = elo_ancres(range(g0, g1 + 1))
    else:
        e = json.load(open(a.elo))
        E = dict(zip(e["noms"], e["elo"]))
    res = analyse(E, range(g0, g1 + 1))
    for p, r in res.items():
        print(f"{p} : A {r['A'][0]:.0f} ± {r['A'][1]:.0f} (n={r['n_A']}), B {r['B'][0]:.0f} ± {r['B'][1]:.0f} (n={r['n_B']}) | "
              f"B - A = {r['diff']:+.1f} [{r['ic95'][0]:+.1f}, {r['ic95'][1]:+.1f}] | Welch t={r['welch_t']:.2f}, "
              f"ddl={r['welch_ddl']:.1f}, p={r['welch_p']:.3f} | apparié {r['apparie_diff']:+.1f}, p={r['apparie_p']:.3f}, "
              f"corr. graines {r['corr_graines']:+.2f}")
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))
