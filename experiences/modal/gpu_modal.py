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
         .pip_install("jax[cuda12]", "pgx==2.6.0", "flax", "optax", "dm-haiku", "mctx")
         .add_local_file(EXP / "ligue.py", "/root/code/ligue.py")
         .add_local_file(EXP / "tournoi_elo.py", "/root/code/tournoi_elo.py")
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


@app.function(volumes={"/runs": vol}, timeout=600)
def lister() -> dict:
    """Runs présents dans le volume (pour le tournoi) + petits fichiers du tournoi."""
    vol.reload()
    r = pathlib.Path("/runs")
    out = dict(runs={d.name: sorted(x.name for x in d.iterdir()) for d in r.iterdir() if d.is_dir()})
    t = r / "tournoi"
    out["tournoi"] = {x.name: x.read_text() for x in t.glob("*.json") if x.name != "resultats.json"} if t.exists() else {}
    return out


@app.function(volumes={"/runs": vol}, timeout=600)
def poids_morceau(dossier: str, k: int = 0, taille: int = 700_000) -> dict:
    """Poids du représentant d'un run (dossier relatif à /runs), en numpy float16 picklé + gzip, découpé en morceaux
    (les gros résultats passent par un hôte de téléchargement bloqué ici)."""
    import base64, gzip, pickle
    import numpy as np
    import jax
    d = pathlib.Path("/runs") / dossier
    rep = json.loads((d / "resume.json").read_text()).get("representant", 0)
    p = pickle.load(open(d / "final.pkl", "rb"))
    p = jax.tree_util.tree_map(lambda x: np.asarray(x).astype(np.float16), p[rep])   # final.pkl : liste par apprenant
    b = base64.b64encode(gzip.compress(pickle.dumps(p))).decode()
    n = (len(b) + taille - 1) // taille
    return dict(n=n, morceau=b[k * taille:(k + 1) * taille], representant=rep)


# ----------------------------------------------------------------------------- tournoi Elo
ENV_GPU = dict(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", DOSSIER_PGX="/root/code/baselines")
_MOTEUR = {}


def _moteur(mode=""):
    """mode "az" : configuration du tournoi AlphaZero (variable TOURNOI lue par tournoi_elo à l'import)."""
    import os
    os.environ.update(ENV_GPU, TOURNOI=mode)
    sys.path.insert(0, "/root/code")
    if mode not in _MOTEUR:
        import importlib
        import tournoi_elo as TE
        TE = importlib.reload(TE)
        _MOTEUR[mode] = TE.moteur("/runs")
    return _MOTEUR[mode]


@app.function(gpu="T4", timeout=3 * 3600, volumes={"/runs": vol}, max_containers=10)
def tournoi_travail(morceau) -> list:
    t, entrees, *mode = morceau
    _, _, jouer = _moteur(mode[0] if mode else "")
    return jouer(t, [tuple(e) for e in entrees])


@app.function(gpu="T4", timeout=3600, volumes={"/runs": vol})
def tournoi_essai(types: list = None) -> dict:
    """Temps d'un lot de chaque type (compilation comprise / à chaud)."""
    import time
    noms, N, jouer = _moteur()
    import tournoi_elo as TE
    out = dict(joueurs=len(noms), reseaux=N)
    premier = {}                                          # genre -> premier joueur de ce genre (le dernier pour 'n')
    for k, n in enumerate(noms):
        g = TE.genre(n)
        if g != "b" and (g not in premier or g == "n"):
            premier[g] = k
    for t in types or (["nn"] + TE.BASES + ["bb"]):
        if t == "bb":
            e = [(noms.index("aleatoire"), noms.index("glouton"))]
        elif t == "nn":
            e = [(0, N - 1)] * TE.lot_de(t)
        elif ":" in t:
            g, base = t.split(":")
            e = [(premier[g], noms.index(base))] * TE.lot_de(t)
        elif "|" in t:
            ga, gb = t.split("|")
            ib = premier[gb] if ga != gb else premier[gb] + 1
            e = [(premier[ga], ib)] * TE.lot_de(t)
        else:
            e = [(N - 1, noms.index(t))] * TE.lot_de(t)
        t0 = time.time(); r1 = jouer(t, e); t1 = time.time(); jouer(t, e); t2 = time.time()
        out[t] = dict(premier=round(t1 - t0, 1), chaud=round(t2 - t1, 1), parties=len(e) * TE.PARTIES_UNITE,
                      vnd=[sum(x[k] for x in r1) for k in (2, 3, 4)])
        print(t, out[t], flush=True)
    return out


@app.function(timeout=12 * 3600, volumes={"/runs": vol})
def tournoi_chef(parties_phase2: int = 100000, tours: int = 3) -> str:
    """Orchestration côté Modal : phase 1 (toutes les paires), puis tours de phase 2 au prorata de p(1-p)."""
    import os
    import numpy as np
    sys.path.insert(0, "/root/code")
    import tournoi_elo as TE
    vol.reload()
    noms = TE.joueurs("/runs")
    M, ref = len(noms), noms.index("aleatoire")
    d = pathlib.Path("/runs/tournoi"); d.mkdir(exist_ok=True)
    fres = d / "resultats.json"
    resultats = json.loads(fres.read_text())["resultats"] if fres.exists() else []
    etat = json.loads((d / "etat.json").read_text()) if (d / "etat.json").exists() else dict(fait=0)
    rng = np.random.default_rng(etat["fait"])

    def sauver(phase):
        S, n = TE.agreger(resultats, M)
        R = TE.bradley_terry(S, n, ref)
        fres.write_text(json.dumps(dict(noms=noms, resultats=resultats)))
        (d / "elo.json").write_text(json.dumps(dict(noms=noms, elo=R.tolist(), parties=n.sum(1).tolist(), phase=phase)))
        (d / "etat.json").write_text(json.dumps(dict(fait=phase)))
        vol.commit()
        print("phase", phase, "parties", int(n.sum() / 2), flush=True)
        return R

    plans = [("phase1", None)] + [("phase2", k) for k in range(tours)]
    R = None
    for k, (nom, _) in enumerate(plans):
        if k < etat["fait"]:
            continue
        if nom == "phase1":
            paires = TE.phase1(noms)
        else:
            if R is None:
                R = TE.bradley_terry(*TE.agreger(resultats, M), ref)
            paires = TE.phase2(noms, R, parties_phase2 / tours, rng)
        morceaux = TE.decouper(noms, paires)
        print(nom, len(paires), "paires,", len(morceaux), "morceaux", flush=True)
        for r in tournoi_travail.map(morceaux, return_exceptions=True):
            if isinstance(r, Exception):
                print("ERREUR", repr(r)[:300], flush=True)
                continue
            resultats.extend(r)
        R = sauver(k + 1)
    lo, hi = TE.bootstrap(resultats, M, ref)
    S, n = TE.agreger(resultats, M)
    (d / "elo.json").write_text(json.dumps(dict(noms=noms, elo=R.tolist(), bas=lo.tolist(), haut=hi.tolist(),
                                                parties=n.sum(1).tolist(), phase="fini")))
    vol.commit()
    return "fini"


@app.function(timeout=12 * 3600, volumes={"/runs": vol})
def tournoi_complement(parties_phase2: int = 30000, tours: int = 2, partenaires_mcts: int = None,
                       source: str = "resultats.json", sortie: str = "", mode: str = "") -> str:
    """Ajoute au tournoi les joueurs nouveaux du volume : leurs paires contre tout le monde (1 unité), puis des tours
    au prorata de p(1-p) restreints aux paires qui les touchent. Les anciens résultats sont gardés (réindexés par nom).
    sortie : suffixe des fichiers écrits (resultats<sortie>.json, elo<sortie>.json) ; mode "az" : tournoi AlphaZero."""
    import os
    import numpy as np
    os.environ["TOURNOI"] = mode
    sys.path.insert(0, "/root/code")
    import tournoi_elo as TE
    vol.reload()
    d = pathlib.Path("/runs/tournoi")
    old = json.loads((d / source).read_text())               # source : résultats du tournoi auquel on ajoute
    garder = set(old["noms"])
    noms = TE.joueurs("/runs")
    idx = {n: k for k, n in enumerate(noms)}
    resultats = [(idx[old["noms"][i]], idx[old["noms"][j]], v, nu, dd) for i, j, v, nu, dd in old["resultats"]
                 if old["noms"][i] in idx and old["noms"][j] in idx]
    nouveaux = {k for k, n in enumerate(noms) if n not in set(old["noms"])}
    print(len(noms), "joueurs dont", len(nouveaux), "nouveaux :", sorted(noms[k] for k in nouveaux), flush=True)
    if not nouveaux:
        return "rien de nouveau"
    M, ref = len(noms), noms.index("aleatoire")
    rng = np.random.default_rng(len(resultats))
    R = None
    for k in range(tours + 1):
        if k == 0:
            paires = TE.phase1(noms, sous=nouveaux, rng=rng, partenaires_mcts=partenaires_mcts)
        else:
            R = TE.bradley_terry(*TE.agreger(resultats, M), ref)
            paires = TE.phase2(noms, R, parties_phase2 / tours, rng, sous=nouveaux)
        morceaux = [(t, e, mode) for t, e in TE.decouper(noms, paires)]
        print("complément", k, len(paires), "paires,", len(morceaux), "morceaux", flush=True)
        for r in tournoi_travail.map(morceaux, return_exceptions=True):
            if isinstance(r, Exception):
                print("ERREUR", repr(r)[:300], flush=True)
                continue
            resultats.extend(r)
        (d / f"resultats{sortie}.json").write_text(json.dumps(dict(noms=noms, resultats=resultats)))
        vol.commit()
        print("complément", k, "fini, parties", sum(v + nu + dd for _, _, v, nu, dd in resultats), flush=True)
    S, n = TE.agreger(resultats, M)
    R = TE.bradley_terry(S, n, ref)
    lo, hi = TE.bootstrap(resultats, M, ref)
    (d / f"elo{sortie}.json").write_text(json.dumps(dict(noms=noms, elo=R.tolist(), bas=lo.tolist(), haut=hi.tolist(),
                                                         parties=n.sum(1).tolist(), phase="fini+complement")))
    vol.commit()
    return "fini"


@app.function(timeout=3600, volumes={"/runs": vol})
def placement(nouveaux: list, ancres: list, unites: int = 3, mode: str = "") -> str:
    """Placement rapide : chaque nouveau joueur joue `unites` × 8 parties contre chaque ancre (Elo déjà connu).
    Renvoie [(nom_i, nom_j, V, N, D)] (gzip + base64). À lancer quand plus aucun run ne se termine (ordre des joueurs)."""
    import base64, gzip, os
    os.environ["TOURNOI"] = mode
    sys.path.insert(0, "/root/code")
    import tournoi_elo as TE
    vol.reload()
    noms = TE.joueurs("/runs")
    idx = {n: k for k, n in enumerate(noms)}
    manquants = [n for n in nouveaux + ancres if n not in idx]
    assert not manquants, f"joueurs introuvables : {manquants[:5]}"
    paires = [(idx[a], idx[b], unites) for a in nouveaux for b in ancres]
    morceaux = [(t, e, mode) for t, e in TE.decouper(noms, paires)]
    print(len(paires), "paires,", len(morceaux), "morceaux", flush=True)
    res, erreurs = [], []
    for r in tournoi_travail.map(morceaux, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERREUR", repr(r)[:300], flush=True)
            erreurs.append(repr(r)[:500])
            continue
        res.extend((noms[i], noms[j], v, nu, d) for i, j, v, nu, d in r)
    assert res, "aucune partie jouée : " + " | ".join(erreurs[:3])
    return base64.b64encode(gzip.compress(json.dumps(res).encode())).decode()


def cmd_lancer(a):
    e = json.loads(ETAT.read_text())
    if a.essai:
        taches = [dict(id=f"SMOKE_MODAL_{v}", var=v, graine=0, budget=1e5, budget_x=0, points=[1e5])
                  for v in (a.essai_vars or ["A"])]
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
    x = sp.add_parser("lancer"); x.add_argument("--ids", nargs="*"); x.add_argument("--essai", action="store_true"); x.add_argument("--essai_vars", nargs="*")
    r = sp.add_parser("rapatrier"); r.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    dict(lancer=cmd_lancer, rapatrier=cmd_rapatrier)[a.cmd](a)
