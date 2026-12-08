"""Rapatrie les fichiers du tournoi Elo (volume Modal « gardner-runs », dossier tournoi/) dans experiences/runs_kaggle/tournoi/.

App séparée de gardner-ligue : on peut la déployer pendant que le tournoi tourne sans toucher aux fonctions en cours.

    python3 lecture_tournoi.py            # resultats.json (toutes les rencontres brutes), elo.json, etat.json
"""
import base64
import gzip
import json
import pathlib
import subprocess
import sys

import modal

ICI = pathlib.Path(__file__).resolve().parent
SORTIE = ICI.parent / "runs_kaggle" / "tournoi"
vol = modal.Volume.from_name("gardner-runs")
app = modal.App("gardner-lecture", image=modal.Image.debian_slim(python_version="3.11"))


@app.function(volumes={"/runs": vol}, timeout=600)
def lire_tournoi() -> str:
    vol.reload()
    d = pathlib.Path("/runs/tournoi")
    res = {x.name: x.read_text() for x in d.glob("*.json")} if d.exists() else {}
    return base64.b64encode(gzip.compress(json.dumps(res).encode())).decode()


@app.function(volumes={"/runs": vol}, timeout=300)
def queue_logs(ids: list, n: int = 5) -> dict:
    """Dernières lignes de log.txt des runs (suivi des entraînements en cours)."""
    vol.reload()
    out = {}
    for i in ids:
        f = pathlib.Path("/runs") / i / "log.txt"
        out[i] = f.read_text().splitlines()[-n:] if f.exists() else ["(pas encore de log.txt)"]
    return out


@app.function(volumes={"/runs": vol}, timeout=600)
def fichiers(chemins: list) -> dict:
    """Octets bruts (base64) de fichiers du volume, chemins relatifs à /runs (ex. poids pour jouer contre un agent)."""
    vol.reload()
    out = {}
    for c in chemins:
        f = pathlib.Path("/runs") / c
        if f.exists():
            out[c] = base64.b64encode(f.read_bytes()).decode()
    return out


if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(pathlib.Path(__file__).resolve())], check=True,
                   stdout=subprocess.DEVNULL)
    res = json.loads(gzip.decompress(base64.b64decode(modal.Function.from_name("gardner-lecture", "lire_tournoi").remote())))
    SORTIE.mkdir(parents=True, exist_ok=True)
    for nom, txt in res.items():
        (SORTIE / nom).write_text(txt)
        print(nom, len(txt) // 1024, "Ko")
    if not res:
        print("rien encore dans tournoi/")
