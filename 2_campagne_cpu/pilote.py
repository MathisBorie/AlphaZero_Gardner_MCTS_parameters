"""Pilote Kaggle : file de tâches -> noyaux Kaggle CPU (scripts privés) -> sorties rapatriées dans 2_campagne_cpu/resultats/.

Une tâche = un entraînement outils/ligue.py (variante, graine, budget), suivi dans le même noyau de l'exploiteur du représentant
(budget X) et des ancres (aléatoire, glouton, modèle Pgx). Plusieurs tâches par noyau, dans la limite de ~11 h.
Le noyau reçoit le paquet outils/ (archive zip en base64) et lance python -m outils.ligue.

    python 2_campagne_cpu/pilote.py ajouter --var HOF --graines 0 1 2 [--budget 6e6] [--prio 1]
    python pilote.py etat
    python pilote.py suivre [--max 5]          # boucle : pousse, surveille, rapatrie (à lancer en arrière-plan)
"""
import argparse
import base64
import json
import re
import os
import subprocess
import sys
import time
from pathlib import Path

from outils.chemins import CAMPAGNE_CPU, OUTILS

ETAT = CAMPAGNE_CPU / "etat.json"
SORTIES = CAMPAGNE_CPU / "resultats"     # les noyaux GPU déjà faits (ligue-059, 060) sont dans 3_versions_gpu/resultats/kaggle_gpu
TRAVAIL = Path(os.environ.get("TRAVAIL_PILOTE", "/tmp/pilote_kaggle"))
UTILISATEUR = "mathisborie"
DATASET = f"{UTILISATEUR}/gardner-pgx-baseline"
LIMITE_MIN = 660                       # au-delà, le noyau ne commence plus de tâche

# minutes estimées sur Kaggle CPU pour 6 M coups (entraînement) ; l'exploiteur et les ancres en plus
# recalé le 4 déc. sur ligue-002/005 : entraînement ≈ 1,42 × l'estimation initiale, exploiteur 2 M + ancres ≈ 29 min
MIN_6M = {k: round(v * 1.42) for k, v in dict(
    A=55, B=70, B50=68, BPFSP=70, AZ=84, BAZ=95, C=95, CENT=95, HOF=100, HOF2=90, PFSP=100, STYLES=100,
    MIX=100, MIX2=90, SCHED=100, PRINC=95, PRINCN=95, LIGUE=100).items()}
# variantes de stabilisation (estimées : C plus le coût des mini-lots de 512 et des moyennes de poids)
MIN_6M.update(PRINC=220, PRINCN=225, LIGUE=145, PRINC2=200, PRINCMIX=225, PRINC_SP=215)  # mesurés / estimés
MIN_6M.update(C_MB=200, C_PBT=190, C_ADAPT=215, C_MOY=185, C_EMA=195, C_STAB=255, C_STAB_SM=250, HOF_STAB=260)  # mesurés sur Kaggle
MIN_X_2M = 20
MIN_ANCRES = 10


def lire():
    if ETAT.exists():
        return json.loads(ETAT.read_text())
    return dict(file=[], noyaux={}, compteur=0)


def ecrire(e):
    ETAT.write_text(json.dumps(e, indent=1, ensure_ascii=False))


def estimer(t):
    if t.get("cibles"):                                   # réévaluation (ancres) et éventuel tournoi croisé
        n = len(t["cibles"])
        m = 10 * n + (3.5 * n * (n - 1) / 2 if "--croise" in t.get("args_eval", []) else 0)
        return m / (FACTEUR_GPU if t.get("acc") in ("gpu", "tpu") else 1)
    entr = t["budget"] - (t.get("reprise") or {}).get("depart", 0)      # une reprise ne refait que la fin
    m = MIN_6M.get(t["var"], 100) * entr / 6e6 + MIN_X_2M * t["budget_x"] / 2e6 + MIN_ANCRES
    return m / FACTEUR_GPU if t.get("acc") in ("gpu", "tpu") else m


FACTEUR_GPU = 8.0          # accélération GPU (T4) / CPU : mesurée ~12x sur A 6M (ligue-031, 8,8 min tout compris), gardée prudente


def cmd_ajouter(a):
    e = lire()
    for g in a.graines:
        tid = f"{a.var}_b{a.budget / 1e6:g}M_s{g}"
        if any(t["id"] == tid for t in e["file"]):
            print("déjà là :", tid)
            continue
        e["file"].append(dict(id=tid, var=a.var, graine=g, budget=a.budget, budget_x=a.budget_x, prio=a.prio,
                              statut="attente", **({"acc": a.acc} if a.acc != "cpu" else {})))
        print("ajouté :", tid)
    ecrire(e)


SCRIPT = r'''
import os, sys, subprocess, base64, time, json, pathlib, shutil, glob
T0 = time.time()
TACHES = json.loads(base64.b64decode("__TACHES__"))
LIMITE = __LIMITE__ * 60
W = pathlib.Path("/kaggle/working")
code = pathlib.Path("/tmp/code"); code.mkdir(exist_ok=True)
import io, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode("__CODE__"))).extractall(code)          # paquet outils/
(code / "baselines").mkdir(exist_ok=True)
for f in glob.glob("/kaggle/input/**/gardner_chess_v0.ckpt", recursive=True):
    shutil.copy(f, code / "baselines" / "gardner_chess_v0.ckpt"); break
def ok():
    try:
        import pgx, flax, optax, haiku
        return True
    except Exception:
        return False
GPU = __GPU__
TPU = __TPU__
if not ok():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pgx==2.6.0", "flax", "optax", "dm-haiku"], check=False)
def plateforme():
    r = subprocess.run([sys.executable, "-c", "import jax; print('@@PLAT', jax.default_backend(), jax.__version__)"],
                       capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS=""))
    m = [l.split() for l in r.stdout.splitlines() if l.startswith("@@PLAT")]
    return (m[0][1], m[0][2]) if m else ("aucune", "?")
if GPU:
    pl, v = plateforme()
    print("plateforme avant", pl, v, flush=True)
    for extra in ("cuda12", "cuda13"):
        if pl == "gpu":
            break
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"jax[{extra}]=={v}"], check=False)
        pl, v = plateforme()
        print("plateforme après", extra, pl, v, flush=True)
    GPU = pl == "gpu"
if TPU:
    pl, v = plateforme()
    print("plateforme avant", pl, v, flush=True)
    if pl != "tpu":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"jax[tpu]=={v}", "-f",
                        "https://storage.googleapis.com/jax-releases/libtpu_releases.html"], check=False)
        pl, v = plateforme()
        print("plateforme après tpu", pl, v, flush=True)
    TPU = pl == "tpu"
    GPU = TPU                                             # outils.ligue n'a pas de cas TPU : « GPU » = accélérateur
env = dict(os.environ, JAX_PLATFORMS=("tpu,cpu" if TPU else "cuda,cpu") if GPU else "cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
           DOSSIER_PGX=str(code / "baselines"), PYTHONUNBUFFERED="1", PYTHONPATH=str(code))
subprocess.run([sys.executable, "-c", "import os, jax, pgx, flax; print('jax', jax.__version__, 'pgx', pgx.__version__, jax.devices(), os.cpu_count())"], env=env)
bilan = []
import gzip
def emettre(tid, d):
    charge = {}
    for nom in ("resume.json", "X/resultat.json", "ancres.json", "journal.jsonl"):
        f = d / nom
        if f.exists():
            charge[nom] = f.read_text()
    if (d / "X/journal.jsonl").exists():
        charge["X/courbe.jsonl"] = "".join(l for l in open(d / "X/journal.jsonl") if '"exploit"' in l)
    if (d / "log.txt").exists():
        charge["log.txt"] = "\n".join((d / "log.txt").read_text().splitlines()[-80:])
    b = base64.b64encode(gzip.compress(json.dumps(charge).encode())).decode()
    n = (len(b) + 2999) // 3000
    for i in range(n):
        print(f"@@R {tid} {i} {n} {b[i * 3000:(i + 1) * 3000]}", flush=True)
def lancer(args, journal):
    with open(journal, "a") as j:
        return subprocess.run([sys.executable, "-m", "outils.ligue"] + args, stdout=j, stderr=subprocess.STDOUT, env=env).returncode
for t in TACHES:
    ecoule = time.time() - T0
    if ecoule + t["estime"] * 60 * 0.8 > LIMITE:
        bilan.append(dict(id=t["id"], statut="sautee", ecoule=ecoule / 60)); continue
    d = W / t["id"]; d.mkdir(exist_ok=True)
    t1 = time.time()
    if t.get("cibles"):                                   # réévaluer des agents d'autres noyaux (montés dans /kaggle/input)
        runs = []
        for c in t["cibles"]:
            src = sorted(glob.glob(f"/kaggle/input/**/{c['tache']}/final.pkl", recursive=True))
            if src:
                dd = d / c["tache"]; dd.mkdir(exist_ok=True)
                for nom in ("final.pkl", "resume.json"):
                    s = pathlib.Path(src[0]).parent / nom
                    if s.exists():
                        shutil.copy(s, dd / nom)
                runs.append(str(dd))
        if t.get("suite_de"):                               # résultats d'un tournoi précédent : paires déjà jouées sautées
            prec = sorted(glob.glob(f"/kaggle/input/**/{t['suite_de']['tache']}/ancres.json", recursive=True))
            if prec:
                shutil.copy(prec[0], d / "ancres.json")
        rc = lancer(["eval", "--runs"] + runs + ["--out", str(d / "ancres.json")] + t.get("args_eval", []), d / "log.txt") if runs else 1
        bilan.append(dict(id=t["id"], statut="finie" if rc == 0 else f"erreur_eval_{rc}", minutes=(time.time() - t1) / 60, gpu=GPU))
        json.dump(bilan, open(W / "bilan.json", "w"), indent=1)
        emettre(t["id"], d)
        continue
    args = ["train", "--var", t["var"], "--budget", str(t["budget"]), "--graine", str(t["graine"]), "--out", str(d)]
    if t.get("reprise"):                                  # poids finaux d'un noyau précédent, monté dans /kaggle/input
        src = sorted(glob.glob(f"/kaggle/input/**/{t['reprise']['tache']}/final.pkl", recursive=True))
        if not src:
            bilan.append(dict(id=t["id"], statut="reprise_introuvable")); emettre(t["id"], d); continue
        args += ["--reprise", src[0], "--depart", str(t["reprise"]["depart"])]
    if t.get("points"):                                   # points de contrôle complets (pt_<x>M/)
        args += ["--points"] + [str(x) for x in t["points"]]
    if t.get("etat_reprise"):                             # reprise exacte depuis un point de contrôle complet
        er = t["etat_reprise"]
        pt = f"pt_{er['point'] / 1e6:g}M"
        src = sorted(glob.glob(f"/kaggle/input/**/{er['tache']}/{pt}/etat.pkl", recursive=True)
                     + glob.glob(f"{W}/**/{er['tache']}/{pt}/etat.pkl", recursive=True))
        if not src:
            bilan.append(dict(id=t["id"], statut="etat_introuvable")); emettre(t["id"], d); continue
        args += ["--etat_reprise", src[0]]
    rc = lancer(args, d / "log.txt")
    st = "entrainee" if rc == 0 else f"erreur_train_{rc}"
    if rc == 0 and t["budget_x"] > 0 and time.time() - T0 < LIMITE + 30 * 60:
        rep = json.load(open(d / "resume.json"))["representant"]
        rc = lancer(["exploit", "--cible", str(d / "final.pkl"), "--agent", str(rep), "--budget", str(t["budget_x"]), "--out", str(d / "X")], d / "log.txt")
        st = "finie" if rc == 0 else f"erreur_x_{rc}"
    if rc == 0 and time.time() - T0 < LIMITE + 45 * 60:
        lancer(["eval", "--runs", str(d)] + sorted(str(x) for x in d.glob("pt_*")) + ["--out", str(d / "ancres.json")],
               d / "log.txt")
    bilan.append(dict(id=t["id"], statut=st, minutes=(time.time() - t1) / 60, gpu=GPU))
    json.dump(bilan, open(W / "bilan.json", "w"), indent=1)
    emettre(t["id"], d)
json.dump(bilan, open(W / "bilan.json", "w"), indent=1)
print("@@BILAN " + json.dumps(bilan), flush=True)
'''


def archive_outils():
    """Paquet outils/ (fichiers .py) en archive zip, pour l'embarquer dans le script du noyau."""
    import io
    import zipfile
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUTILS.glob("*.py")):
            z.write(f, f"outils/{f.name}")
    return tampon.getvalue()


def pousser(e, taches, acc="cpu"):
    e["compteur"] += 1
    slug = f"ligue-{e['compteur']:03d}"
    d = TRAVAIL / slug
    d.mkdir(parents=True, exist_ok=True)
    charge = [dict(t, estime=estimer(t)) for t in taches]
    s = (SCRIPT.replace("__TACHES__", base64.b64encode(json.dumps(charge).encode()).decode())
         .replace("__CODE__", base64.b64encode(archive_outils()).decode())
         .replace("__LIMITE__", str(LIMITE_MIN)).replace("__GPU__", str(acc == "gpu")).replace("__TPU__", str(acc == "tpu")))
    (d / f"{slug}.py").write_text(s)
    (d / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{UTILISATEUR}/{slug}", title=slug, code_file=f"{slug}.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=acc == "gpu", enable_tpu=acc == "tpu", enable_internet=True, dataset_sources=[DATASET],
        kernel_sources=sorted({f"{UTILISATEUR}/{t['reprise']['noyau']}" for t in taches if t.get("reprise")}
                              | {f"{UTILISATEUR}/{c['noyau']}" for t in taches for c in t.get("cibles", [])}
                              | {f"{UTILISATEUR}/{t['suite_de']['noyau']}" for t in taches if t.get("suite_de")}
                              | {f"{UTILISATEUR}/{t['etat_reprise']['noyau']}" for t in taches
                                 if t.get("etat_reprise", {}).get("noyau")}),
        competition_sources=[])))
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)] + (["--accelerator", {"gpu": "NvidiaTeslaT4", "tpu": "TpuV5E8"}[acc]] if acc != "cpu" else []),
                       capture_output=True, text=True)
    print(r.stdout.strip()[-300:], r.stderr.strip()[-300:], flush=True)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
        e["compteur"] -= 1
        return False
    e["noyaux"][slug] = dict(taches=[t["id"] for t in taches], statut="pousse", pousse=time.time(), acc=acc)
    for t in taches:
        t["statut"] = "lancee"
        t["noyau"] = slug
    print(time.strftime("%H:%M"), "poussé", slug, acc, [t["id"] for t in taches], flush=True)
    return True


def statut(slug):
    r = subprocess.run(["kaggle", "kernels", "status", f"{UTILISATEUR}/{slug}"], capture_output=True, text=True)
    s = (r.stdout + r.stderr).lower()
    m = re.search(r'has status "(?:kernelworkerstatus\.)?(\w+)"', s)     # ne pas confondre « 429 Client Error » avec un noyau en erreur
    if m:
        for k in ("complete", "error", "cancel", "running", "queued"):
            if k in m.group(1):
                return k
    if "rate limited" in s or "429" in s:                # statut bloqué : le journal dit si le noyau a fini
        lg = subprocess.run(["kaggle", "kernels", "logs", f"{UTILISATEUR}/{slug}"], capture_output=True, text=True).stdout
        if "@@BILAN" in lg:
            return "complete"
    return "inconnu:" + s.strip()[-120:]


def depuis_logs(slug, d):
    """Reconstruit bilan.json et les petits fichiers de chaque tâche à partir du stdout du noyau."""
    import gzip
    r = subprocess.run(["kaggle", "kernels", "logs", f"{UTILISATEUR}/{slug}"], capture_output=True, text=True)
    try:
        lignes = "".join(x["data"] for x in json.loads(r.stdout) if x.get("stream_name") == "stdout").splitlines()
    except Exception:
        return False
    morceaux = {}
    for l in lignes:
        if l.startswith("@@R "):
            _, tid, i, n, b = l.split(" ", 4)
            morceaux.setdefault(tid, [None] * int(n))[int(i)] = b
        elif l.startswith("@@BILAN "):
            (d / "bilan.json").write_text(l[8:])
    for tid, ms in morceaux.items():
        if None in ms:
            continue
        for nom, txt in json.loads(gzip.decompress(base64.b64decode("".join(ms)))).items():
            f = d / tid / nom
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(txt)
    return (d / "bilan.json").exists()


def rapatrier(slug):
    d = SORTIES / slug
    d.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["kaggle", "kernels", "output", f"{UTILISATEUR}/{slug}", "-p", str(d), "-o"],
                       capture_output=True, text=True)
    if r.returncode == 0 and (d / "bilan.json").exists():
        return True
    return depuis_logs(slug, d)


def lots(file, budget_min=LIMITE_MIN - 30, acc="cpu"):
    """Regroupe les tâches en attente (par priorité) en noyaux d'au plus budget_min minutes."""
    att = sorted([t for t in file if t["statut"] == "attente" and t.get("acc", "cpu") == acc],
                 key=lambda t: (t["prio"], t["id"]))
    res = []
    while att:
        lot, tot = [], 0
        for t in list(att):
            if tot + estimer(t) <= budget_min or not lot:
                lot.append(t)
                tot += estimer(t)
                att.remove(t)
        res.append(lot)
    return res


def cmd_suivre(a):
    while True:
        e = lire()
        actifs = dict(cpu=0, gpu=0, tpu=0)
        for slug, k in e["noyaux"].items():
            if k["statut"] in ("fini", "rate"):
                continue
            s = statut(slug)
            if s in ("complete", "error", "cancel"):
                ok = rapatrier(slug)
                if not ok and k.get("essais", 0) < 3:          # API limitée (429) : on réessaie au tour suivant
                    k["essais"] = k.get("essais", 0) + 1
                    print(time.strftime("%H:%M"), slug, s, "rapatriement reporté", flush=True)
                    continue
                bil = SORTIES / slug / "bilan.json"
                faits = {b["id"]: b["statut"] for b in json.loads(bil.read_text())} if bil.exists() else {}
                for t in e["file"]:
                    if t.get("noyau") == slug and t["statut"] == "lancee":
                        st = faits.get(t["id"], "absente")
                        t["statut"] = "faite" if st in ("finie", "entrainee") else "attente"
                        if t["statut"] == "attente":
                            t["echecs"] = t.get("echecs", 0) + 1
                            if t["echecs"] >= 2:
                                t["statut"] = f"abandon_{st}"
                k["statut"] = "fini" if s == "complete" else "rate"
                k["fin"] = time.time()
                print(time.strftime("%H:%M"), slug, s, "rapatrié" if ok else "RAPATRIEMENT RATÉ", faits, flush=True)
            else:
                actifs[k.get("acc", "cpu")] += 1
                k["dernier"] = s
        ecrire(e)
        for acc, mx in (("cpu", a.max), ("gpu", a.max_gpu), ("tpu", a.max_tpu)):
            for lot in lots(e["file"], a.lot if acc == "cpu" else a.lot_gpu, acc):
                if actifs[acc] >= mx:
                    break
                if pousser(e, lot, acc):
                    actifs[acc] += 1
                    ecrire(e)
                else:
                    break
        ecrire(e)
        if sum(actifs.values()) == 0 and not any(t["statut"] == "attente" for t in e["file"]):
            print("plus rien à faire", flush=True)
            return
        time.sleep(a.pause)


def cmd_etat(a):
    e = lire()
    for slug, k in e["noyaux"].items():
        print(slug, k.get("acc", "cpu"), k["statut"], k.get("dernier", ""), k["taches"])
    from collections import Counter
    print(Counter(t["statut"] for t in e["file"]))
    for t in e["file"]:
        if t["statut"] == "attente":
            print("  attente", t["id"], t.get("acc", "cpu"), f"{estimer(t):.0f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("ajouter"); x.add_argument("--var", required=True); x.add_argument("--graines", type=int, nargs="+")
    x.add_argument("--budget", type=float, default=6e6); x.add_argument("--budget_x", type=float, default=2e6)
    x.add_argument("--prio", type=int, default=1); x.add_argument("--acc", default="cpu", choices=["cpu", "gpu", "tpu"])
    s = sp.add_parser("suivre"); s.add_argument("--max", type=int, default=5); s.add_argument("--pause", type=int, default=300)
    s.add_argument("--max_gpu", type=int, default=1); s.add_argument("--max_tpu", type=int, default=0)
    s.add_argument("--lot", type=float, default=LIMITE_MIN - 30)
    s.add_argument("--lot_gpu", type=float, default=120)
    sp.add_parser("etat")
    a = ap.parse_args()
    dict(ajouter=cmd_ajouter, suivre=cmd_suivre, etat=cmd_etat)[a.cmd](a)
