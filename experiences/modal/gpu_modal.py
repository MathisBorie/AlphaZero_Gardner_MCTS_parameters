"""Lance les runs GPU de la campagne (etat.json, acc="modal") sur Modal, en parallèle.

Chaque tâche fait exactement ce que fait un noyau Kaggle (pilote.py) : entraînement avec points de contrôle
complets (pt_<x>M/ : final.pkl + etat.pkl), exploiteur, mesures contre les ancres pour la fin et chaque point.
Tout le dossier de run (poids compris) est gardé dans le volume Modal « gardner-runs » (reprise à 16 M possible) ;
les petits fichiers sont rapatriés dans experiences/runs_kaggle/modal/<tâche>/ pour bilan.py.

    python3 gpu_modal.py lancer [--ids A_b8M_s2_gpu ...] [--essai]   # déploie l'app et lance les tâches (spawn)
    python3 gpu_modal.py rapatrier                                   # copie les résultats finis du volume
"""
import argparse
import json
import pathlib
import sys

import modal

ICI = pathlib.Path(__file__).resolve().parent
EXP = ICI.parent
ETAT = EXP / "kaggle" / "etat.json"
SORTIES = EXP / "runs_kaggle" / "modal"
BASELINE = ICI / "baselines"                      # gardner_chess_v0.ckpt (non versionné, copié du jeu Kaggle)

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("jax[cuda12]", "pgx==2.6.0", "flax", "optax", "dm-haiku")
         .add_local_file(EXP / "ligue.py", "/root/code/ligue.py")
         .add_local_dir(BASELINE, "/root/code/baselines"))
vol = modal.Volume.from_name("gardner-runs", create_if_missing=True)
app = modal.App("gardner-ligue", image=image)
PETITS = ("resume.json", "ancres.json", "journal.jsonl", "log.txt", "X/resultat.json", "X/journal.jsonl", "bilan.json")


@app.function(gpu="T4", timeout=3 * 3600, volumes={"/runs": vol}, max_containers=10)
def executer(t: dict) -> dict:
    import os
    import subprocess
    import time
    t1 = time.time()
    d = pathlib.Path("/runs") / t["id"]
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               DOSSIER_PGX="/root/code/baselines", PYTHONUNBUFFERED="1")

    def lancer(args):
        with open(d / "log.txt", "a") as j:
            return subprocess.run([sys.executable, "/root/code/ligue.py"] + args, stdout=j,
                                  stderr=subprocess.STDOUT, env=env).returncode

    subprocess.run([sys.executable, "-c", "import jax, pgx; print('jax', jax.__version__, 'pgx', pgx.__version__, jax.devices())"],
                   env=env)
    args = ["train", "--var", t["var"], "--budget", str(t["budget"]), "--graine", str(t["graine"]), "--out", str(d)]
    if t.get("points"):
        args += ["--points"] + [str(x) for x in t["points"]]
    if t.get("etat_reprise"):                         # reprise exacte depuis un point de contrôle du volume
        er = t["etat_reprise"]
        src = d.parent / er["tache"] / f"pt_{er['point'] / 1e6:g}M" / "etat.pkl"
        if not src.exists():
            return dict(id=t["id"], statut="etat_introuvable")
        args += ["--etat_reprise", str(src)]
    rc = lancer(args)
    st = "entrainee" if rc == 0 else f"erreur_train_{rc}"
    if rc == 0 and t.get("budget_x", 0) > 0:
        rep = json.load(open(d / "resume.json"))["representant"]
        rc = lancer(["exploit", "--cible", str(d / "final.pkl"), "--agent", str(rep), "--budget", str(t["budget_x"]),
                     "--out", str(d / "X")])
        st = "finie" if rc == 0 else f"erreur_x_{rc}"
    if rc == 0:
        lancer(["eval", "--runs", str(d)] + sorted(str(x) for x in d.glob("pt_*")) + ["--out", str(d / "ancres.json")])
    b = dict(id=t["id"], statut=st, minutes=(time.time() - t1) / 60, gpu=True, plateforme="modal-T4")
    (d / "bilan.json").write_text(json.dumps([b], indent=1))
    vol.commit()
    return b


@app.function(volumes={"/runs": vol}, timeout=600)
def lire(ids: list) -> str:
    """Petits fichiers des tâches finies, lus dans le volume (le téléchargement direct du volume est bloqué ici)."""
    import base64
    import gzip
    vol.reload()
    res = {}
    for i in ids:
        d = pathlib.Path("/runs") / i
        if not (d / "bilan.json").exists():
            continue
        res[i] = {nom: (d / nom).read_text() for nom in PETITS if (d / nom).exists()}
    return base64.b64encode(gzip.compress(json.dumps(res).encode())).decode()


def cmd_lancer(a):
    e = json.loads(ETAT.read_text())
    if a.essai:
        taches = [dict(id="SMOKE_MODAL_A", var="A", graine=0, budget=2e5, budget_x=0, points=[1e5])]
    else:
        taches = [t for t in e["file"] if t.get("acc") == "modal" and t["statut"] == "attente"
                  and (not a.ids or t["id"] in a.ids)]
    print(len(taches), "tâches :", [t["id"] for t in taches], flush=True)
    if not taches:
        return
    # app déployée (modal deploy) + spawn : les appels tournent côté Modal sans connexion longue depuis ici
    import subprocess
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(pathlib.Path(__file__).resolve())], check=True)
    f = modal.Function.from_name("gardner-ligue", "executer")
    for t in taches:
        c = f.spawn(t)
        print("@@SPAWN", t["id"], c.object_id, flush=True)


def cmd_rapatrier(a):
    import base64
    import gzip
    e = json.loads(ETAT.read_text())
    ids = [t["id"] for t in e["file"] if t.get("acc") == "modal" and t["statut"] == "lancee"] + (a.ids or [])
    f = modal.Function.from_name("gardner-ligue", "lire")
    res = json.loads(gzip.decompress(base64.b64decode(f.remote(ids))))
    for tid, fichiers in res.items():
        d = SORTIES / tid
        for nom, contenu in fichiers.items():
            (d / nom).parent.mkdir(parents=True, exist_ok=True)
            (d / nom).write_text(contenu)
        b = json.loads(fichiers["bilan.json"])[0]
        for t in e["file"]:
            if t["id"] == tid:
                t["statut"] = "faite" if b["statut"] in ("finie", "entrainee") else "attente"
                t["noyau"] = "modal"
        print(tid, b["statut"], f"{b.get('minutes', 0):.1f} min", flush=True)
    ETAT.write_text(json.dumps(e, indent=1, ensure_ascii=False))
    print(len(res), "rapatriées sur", len(ids), "demandées")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("lancer"); x.add_argument("--ids", nargs="*"); x.add_argument("--essai", action="store_true")
    r = sp.add_parser("rapatrier"); r.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    dict(lancer=cmd_lancer, rapatrier=cmd_rapatrier)[a.cmd](a)
