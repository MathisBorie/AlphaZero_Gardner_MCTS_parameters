"""Chemins du dépôt : un dossier par partie du rapport (rapport/rapport.tex)."""
import os
import pathlib

RACINE = pathlib.Path(__file__).resolve().parents[1]

OUTILS = RACINE / "outils"
MINI_ETUDE = RACINE / "1_mini_etude"           # étude préliminaire A / B / C
CAMPAGNE_CPU = RACINE / "2_campagne_cpu"       # §9 + annexe : campagne exploratoire sur CPU (Kaggle)
VERSIONS_GPU = RACINE / "3_versions_gpu"       # §4-5 : protocole commun, 9 versions sur GPU (Modal)
TOURNOI = RACINE / "4_tournoi_elo"             # §6 : tournoi et classement Elo
MCTS_AU_JEU = RACINE / "5_mcts_au_jeu"         # §7 : la recherche au moment de jouer
ALPHAZERO = RACINE / "6_alphazero"             # §8 : la recherche pendant l'entraînement
JOUER = RACINE / "7_jouer"                     # appli locale + export vers le site
RAPPORT = RACINE / "rapport"                   # rapport final LaTeX
DOCS = RACINE / "docs"                         # site GitHub Pages

LIGUE = OUTILS / "ligue.py"
AGENTS = JOUER / "agents"
ELO = TOURNOI / "resultats" / "elo.json"

# modèle AlphaZero de Pgx (gardner_chess_v0.ckpt), téléchargé à la demande ; dossier ignoré par git
BASELINES = pathlib.Path(os.environ.get("DOSSIER_PGX", RACINE / "baselines"))


# ----------------------------------------------------------------------------- résultats bruts des runs
# Avant la réorganisation, tous les runs étaient sous experiences/runs_kaggle/<noyau>/<tâche>/ (noyau = ligue-0XX pour
# un noyau Kaggle, « modal » pour les runs GPU Modal, « tournoi » pour le tournoi Elo). Ils sont maintenant rangés par
# partie ; ces fonctions les parcourent tous, dans le même ordre qu'avant.
def noyaux():
    """[(nom du noyau, dossier)] : ligue-0XX (CPU puis GPU Kaggle), modal (PPO puis AlphaZero), tournoi."""
    res = [(d.name, d) for d in (CAMPAGNE_CPU / "resultats").glob("ligue-*")]
    res += [(d.name, d) for d in (VERSIONS_GPU / "resultats" / "kaggle_gpu").glob("ligue-*")]
    res += [("modal", VERSIONS_GPU / "resultats" / "modal"), ("modal", ALPHAZERO / "resultats" / "modal"),
            ("tournoi", TOURNOI / "resultats")]
    return res


def taches(motif="*", fichier=None):
    """Équivalent trié de glob("runs_kaggle/*/<motif>[/<fichier>]") : chemins (str) des tâches de tous les noyaux."""
    res = []
    for nom, d in noyaux():
        for p in d.glob(motif if fichier is None else f"{motif}/{fichier}"):
            res.append((f"{nom}/{p.relative_to(d)}", str(p)))
    return [p for _, p in sorted(res)]


def tache(chemin):
    """'ligue-039/TOURNOI_6_12' (ancien chemin sous runs_kaggle/) -> dossier actuel."""
    nom, reste = chemin.split("/", 1)
    for n, d in noyaux():
        if n == nom and (d / reste).exists():
            return d / reste
    return dict(noyaux())[nom] / reste
