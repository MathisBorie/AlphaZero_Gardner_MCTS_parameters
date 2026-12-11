"""Un noyau GPU (2 × T4) : entraîne C_STAB_AZ_2048 (graines en parallèle, une par GPU) jusqu'à 8 M avec points
1/2/4/8 M, puis place ces points sur l'échelle du tournoi final (même placement que placement_kaggle.py).

    python3 trou_kaggle.py pousser --slug trou-001 --graines 0 1 2 3
    python3 placement_kaggle.py rapatrier --slugs trou-001 --sortie placement_trou.json
"""
import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import pilote as PL                                                    # noqa: E402
import placement_kaggle as PK                                          # noqa: E402

CORPS = r'''
(code / "tournoi_elo.py").write_bytes(base64.b64decode("__TE__"))
(code / "place.py").write_bytes(base64.b64decode("__PLACE__"))
C = json.loads(base64.b64decode("__CFG__"))
def train(g, dev):
    d = W / f"{C['var']}_b8M_s{g}_gpu"; d.mkdir(exist_ok=True)
    e = dict(env, CUDA_VISIBLE_DEVICES=str(dev))
    return subprocess.Popen([sys.executable, str(code / "ligue.py"), "train", "--var", C["var"], "--budget", "8e6",
                             "--graine", str(g), "--out", str(d), "--points", "1e6", "2e6", "4e6", "8e6"],
                            stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT, env=e), d
faits = []
for k in range(0, len(C["graines"]), 2):
    if k and time.time() - T0 > C["vague_max_min"] * 60:
        print("pas de nouvelle vague :", (time.time() - T0) / 60, "min", flush=True); break
    ps = [(g,) + train(g, i) for i, g in enumerate(C["graines"][k:k + 2])]
    for g, p, d in ps:
        rc = p.wait()
        print("graine", g, "code", rc, f"{(time.time() - T0) / 60:.0f} min", flush=True)
        print("\n".join((d / "log.txt").read_text().splitlines()[-6:]), flush=True)
        if rc == 0:
            faits.append(d.name)
C["place"]["runs_nouveaux"] = faits
cfg = base64.b64encode(json.dumps(C["place"]).encode()).decode()
r = subprocess.run([sys.executable, str(code / "place.py"), cfg], env=env)
print("@@BILAN " + json.dumps([dict(id="trou", statut="finie" if r.returncode == 0 else f"erreur_{r.returncode}",
                                     runs=faits, minutes=(time.time() - T0) / 60, gpu=GPU)]), flush=True)
'''


def cmd_pousser(a):
    E = PK.charger_elo()
    runs_ancres = [r for n in PK.NOYAUX_ANCRES for r in PK.runs_de(n)]
    ancres = PK.BASES_ANCRES + [k for k in E if any(k.startswith(r.replace("_b8M", "").replace("_gpu", "") + "@")
                                                      for r in runs_ancres)]
    place = dict(runs_ancres=runs_ancres, runs_nouveaux=[], points=["1", "2", "4", "8"], ancres=ancres, mcts=0,
                 unites=a.unites, pont="", pont_ancres=0, limite_min=a.limite)
    cfg = dict(var=a.var, graines=a.graines, vague_max_min=a.vague_max, place=place)
    s = (PL.SCRIPT.split("bilan = []")[0] + CORPS).replace("__TACHES__", base64.b64encode(b"[]").decode()) \
        .replace("__CODE__", base64.b64encode((PL.RACINE / "ligue.py").read_bytes()).decode()) \
        .replace("__TE__", base64.b64encode((PL.RACINE / "tournoi_elo.py").read_bytes()).decode()) \
        .replace("__PLACE__", base64.b64encode(PK.PLACE.encode()).decode()) \
        .replace("__CFG__", base64.b64encode(json.dumps(cfg).encode()).decode()) \
        .replace("__LIMITE__", str(PL.LIMITE_MIN)).replace("__GPU__", "True").replace("__TPU__", "False")
    d = PL.TRAVAIL / a.slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.slug}.py").write_text(s)
    (d / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{PL.UTILISATEUR}/{a.slug}", title=a.slug, code_file=f"{a.slug}.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
        dataset_sources=[PL.DATASET], kernel_sources=[f"{PL.UTILISATEUR}/{n}" for n in PK.NOYAUX_ANCRES],
        competition_sources=[])))
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"],
                       capture_output=True, text=True)
    print(r.stdout.strip()[-300:], r.stderr.strip()[-300:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pousser")
    p.add_argument("--slug", required=True); p.add_argument("--var", default="C_STAB_AZ_2048")
    p.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--unites", type=int, default=2); p.add_argument("--vague_max", type=float, default=50)
    p.add_argument("--limite", type=float, default=30)
    a = ap.parse_args()
    {"pousser": cmd_pousser}[a.cmd](a)
