"""Placement Elo sur Kaggle (sans Modal) : de nouveaux réseaux jouent contre des ancres déjà classées (elo_final.json).

Les poids sont lus dans les sorties de noyaux Kaggle (kernel_sources) : ancres = runs PPO de ligue-059/060 (classés
dans le tournoi final) + baselines ; nouveaux = points pt_<x>M de runs d'autres noyaux, bruts et +MCTS8.
pgx_mcts32 (non classé) sert de pont vers le haut de l'échelle : il joue contre les ancres et contre les nouveaux,
et son Elo est estimé avec eux (ajustement Bradley-Terry joint, ancres fixes).

    python3 placement_kaggle.py pousser --slug place-001 --noyaux ligue-071 --mcts 0
    python3 placement_kaggle.py pousser --slug place-002 --noyaux ligue-071 ligue-072 --mcts 1
    python3 placement_kaggle.py rapatrier --slugs place-001 place-002 --sortie placement_az32.json
"""
import argparse
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import pilote as PL                                                    # noqa: E402

TOURNOI = PL.SORTIES / "tournoi"
NOYAUX_ANCRES = ["ligue-059", "ligue-060"]
BASES_ANCRES = ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8"]

CORPS = r'''
(code / "tournoi_elo.py").write_bytes(base64.b64decode("__TE__"))
(code / "place.py").write_bytes(base64.b64decode("__PLACE__"))
CFGP = "__CFG__"
r = subprocess.run([sys.executable, str(code / "place.py"), CFGP], env=env)
print("@@BILAN " + json.dumps([dict(id="placement", statut="finie" if r.returncode == 0 else f"erreur_{r.returncode}",
                                     minutes=(time.time() - T0) / 60, gpu=GPU)]), flush=True)
'''

PLACE = r'''
import base64, glob, gzip, json, os, random, shutil, sys, time
T0 = time.time()
C = json.loads(base64.b64decode(sys.argv[1]))
R = "/tmp/runs"; os.makedirs(R, exist_ok=True)
def relier(src_dir, nom):
    d = os.path.join(R, nom); os.makedirs(d, exist_ok=True)
    for f in ("final.pkl", "resume.json"):
        if os.path.exists(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), os.path.join(d, f))
    return d
# ancres : dossiers de run complets (final.pkl + pt_1M/2M/4M)
for run in C["runs_ancres"]:
    src = sorted(glob.glob(f"/kaggle/input/**/{run}/final.pkl", recursive=True))
    if not src:
        print("ANCRE INTROUVABLE", run, flush=True); continue
    s = os.path.dirname(src[0]); d = relier(s, run)
    for pt in ("pt_1M", "pt_2M", "pt_4M"):
        if os.path.exists(os.path.join(s, pt, "final.pkl")):
            relier(os.path.join(s, pt), os.path.join(run, pt))
# nouveaux : chaque point pt_<x>M devient un pseudo-run « 8M » nommé <var>X<x>M_b8M_s<g>_gpu
for run in C["runs_nouveaux"]:
    var, g = run.split("_b")[0], run.split("_s")[-1].split("_")[0]
    for x in C["points"]:
        src = sorted(glob.glob(f"/kaggle/input/**/{run}/pt_{x}M/final.pkl", recursive=True)
                     + glob.glob(f"/kaggle/working/{run}/pt_{x}M/final.pkl"))
        if not src:
            print("POINT INTROUVABLE", run, x, flush=True); continue
        relier(os.path.dirname(src[0]), f"{var}X{x}M_b8M_s{g}_gpu")
print("runs :", sorted(os.listdir(R)), flush=True)
os.environ["TOURNOI"] = "az"                       # joueurs +MCTS8 pour les réseaux _AZ à « 8M »
import tournoi_elo as TE
if C["pont"] and C["pont"] not in TE.BASES:
    TE.BASES.append(C["pont"])
noms, N, jouer = TE.moteur(R)
idx = {n: k for k, n in enumerate(noms)}
ancres = [a for a in C["ancres"] if a in idx]
print("ancres absentes :", [a for a in C["ancres"] if a not in idx], flush=True)
nouveaux = [n for n in noms if "X" in n.split("@")[0] and (n.endswith("+MCTS8") == bool(C["mcts"]))]
print(len(nouveaux), "nouveaux,", len(ancres), "ancres", flush=True)
paires = [(idx[a], idx[b], C["unites"]) for a in nouveaux for b in ancres + ([C["pont"]] if C["pont"] else [])]
if C["pont"] and C["pont_ancres"]:
    paires += [(idx[C["pont"]], idx[b], C["pont_ancres"]) for b in ancres]
morceaux = TE.decouper(noms, paires, lots_par_morceau=4)
random.Random(0).shuffle(morceaux)
print(len(paires), "paires,", len(morceaux), "morceaux", flush=True)
res = []
def emettre(tag):
    b = base64.b64encode(gzip.compress(json.dumps({"resultats.json": json.dumps(res)}).encode())).decode()
    n = (len(b) + 2999) // 3000
    for i in range(n):
        print(f"@@R {tag} {i} {n} {b[i * 3000:(i + 1) * 3000]}", flush=True)
    json.dump(res, open("/kaggle/working/resultats.json", "w"))
dernier = time.time()
for k, (t, e) in enumerate(morceaux):
    if time.time() - T0 > C["limite_min"] * 60:
        print("limite de temps : arrêt à", k, "/", len(morceaux), flush=True); break
    t1 = time.time()
    res += [(noms[i], noms[j], v, nu, d) for i, j, v, nu, d in jouer(t, e)]
    print(f"{k + 1}/{len(morceaux)} {t} {len(e)} entrées {time.time() - t1:.0f}s total {(time.time() - T0) / 60:.0f} min", flush=True)
    if time.time() - dernier > 1800:
        emettre("partiel"); dernier = time.time()
emettre("placement")
'''


def charger_elo():
    e = json.loads((TOURNOI / "elo_final.json").read_text())
    return dict(zip(e["noms"], e["elo"]))


def runs_de(noyau):
    b = json.loads((PL.SORTIES / noyau / "bilan.json").read_text())
    return [x["id"] for x in b]


def cmd_pousser(a):
    E = charger_elo()
    runs_ancres = [r for n in NOYAUX_ANCRES for r in runs_de(n)]
    ancres = BASES_ANCRES + [k for k in E if any(k.startswith(r.replace("_b8M", "").replace("_gpu", "") + "@")
                                                   for r in runs_ancres)]
    runs_nouveaux = [r for n in a.noyaux for r in runs_de(n)]
    cfg = dict(runs_ancres=runs_ancres, runs_nouveaux=runs_nouveaux, points=a.points, ancres=ancres, mcts=a.mcts,
               unites=a.unites, pont=a.pont, pont_ancres=a.pont_ancres, limite_min=a.limite)
    print(len(ancres), "ancres :", {k: round(E[k]) for k in ancres})
    tete = PL.SCRIPT.split("bilan = []")[0]
    s = (tete + CORPS).replace("__TACHES__", base64.b64encode(b"[]").decode()) \
        .replace("__CODE__", base64.b64encode((PL.RACINE / "ligue.py").read_bytes()).decode()) \
        .replace("__TE__", base64.b64encode((PL.RACINE / "tournoi_elo.py").read_bytes()).decode()) \
        .replace("__PLACE__", base64.b64encode(PLACE.encode()).decode()) \
        .replace("__CFG__", base64.b64encode(json.dumps(cfg).encode()).decode()) \
        .replace("__LIMITE__", str(PL.LIMITE_MIN)).replace("__GPU__", "True").replace("__TPU__", "False")
    d = PL.TRAVAIL / a.slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.slug}.py").write_text(s)
    (d / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{PL.UTILISATEUR}/{a.slug}", title=a.slug, code_file=f"{a.slug}.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
        dataset_sources=[PL.DATASET], kernel_sources=[f"{PL.UTILISATEUR}/{n}" for n in NOYAUX_ANCRES + a.noyaux],
        competition_sources=[])))
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"],
                       capture_output=True, text=True)
    print(r.stdout.strip()[-300:], r.stderr.strip()[-300:])


def ajuster(res, E, iters=50, a_priori=0.1):
    """Bradley-Terry joint, ancres (dans E) fixes, autres joueurs libres ; Newton coordonnée par coordonnée."""
    c = np.log(10) / 400
    libres = sorted({x for a, b, *_ in res for x in (a, b) if x not in E})
    R = {k: 400.0 for k in libres}
    par = {k: [] for k in libres}
    for a, b, v, nu, d in res:
        if a in par:
            par[a].append((b, v + nu / 2, v + nu + d))
        if b in par:
            par[b].append((a, d + nu / 2, v + nu + d))
    out = {}
    for _ in range(iters):
        for k in libres:
            L = par[k]
            Rj = np.array([E.get(o, R.get(o)) for o, _, _ in L])
            S = np.array([s for _, s, _ in L]) + a_priori / 2
            n = np.array([m for _, _, m in L]) + a_priori
            for _ in range(20):
                p = 1 / (1 + 10 ** (-(R[k] - Rj) / 400))
                g = c * (S - n * p).sum(); h = c * c * (n * p * (1 - p)).sum()
                R[k] += g / h
                if abs(g / h) < 1e-3:
                    break
            out[k] = dict(elo=R[k], et=float(1 / np.sqrt(h)), parties=int(round(n.sum() - a_priori * len(L))))
    return out


def cmd_rapatrier(a):
    E = charger_elo()
    res = []
    for slug in a.slugs:
        d = PL.SORTIES / slug
        d.mkdir(parents=True, exist_ok=True)
        ok = PL.depuis_logs(slug, d)
        f = d / "placement" / "resultats.json"
        if not f.exists():
            f = d / "partiel" / "resultats.json"
        print(slug, "bilan" if ok else "pas de bilan", f if f.exists() else "pas de résultats")
        if f.exists():
            res += [tuple(x) for x in json.loads(f.read_text())]
    P = ajuster(res, E)
    (TOURNOI / a.sortie).write_text(json.dumps(dict(classement="elo_final.json", joueurs=P, resultats=res), indent=0))
    print(len(res) * 8, "parties ; écart-type médian", round(float(np.median([x["et"] for x in P.values()]))), "Elo")
    for k in sorted(P, key=lambda k: -P[k]["elo"])[:15]:
        print(f"{k:40s} {P[k]['elo']:6.0f} ± {P[k]['et']:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pousser")
    p.add_argument("--slug", required=True); p.add_argument("--noyaux", nargs="+", required=True)
    p.add_argument("--points", nargs="+", default=["1", "2", "4", "8", "16", "32"])
    p.add_argument("--mcts", type=int, default=0); p.add_argument("--unites", type=int, default=1)
    p.add_argument("--pont", default="pgx_mcts32"); p.add_argument("--pont_ancres", type=int, default=0)
    p.add_argument("--limite", type=float, default=600)
    r = sp.add_parser("rapatrier")
    r.add_argument("--slugs", nargs="+", required=True); r.add_argument("--sortie", required=True)
    a = ap.parse_args()
    {"pousser": cmd_pousser, "rapatrier": cmd_rapatrier}[a.cmd](a)
