"""Agents publiés (7_jouer/agents/) : catalogue, poids, évaluateurs. Utilisé par l'appli, l'export du site et ses tests."""
import functools
import gzip
import json
import pickle

import jax
import jax.numpy as jnp

from outils.chemins import AGENTS, BASELINES
from outils.jeu import NB_ACTIONS
from outils.reseau import ActeurCritique

reseau = ActeurCritique(32, 2, NB_ACTIONS)
appliquer = jax.jit(reseau.apply)


@functools.lru_cache(maxsize=1)
def catalogue():
    """{nom: dict(fichier, elo, elo_mcts…)} lu dans agents/catalogue.json."""
    return json.loads((AGENTS / "catalogue.json").read_text())


def parametres(nom):
    """Paramètres flax bruts (tels que sauvegardés) d'un agent du catalogue."""
    return pickle.loads(gzip.decompress((AGENTS / catalogue()[nom]["fichier"]).read_bytes()))


def evaluateur(nom):
    """Fonction obs -> (logits, valeur) d'un agent du catalogue (poids en float32)."""
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), parametres(nom))
    return lambda obs: appliquer(p, obs)


def modele_pgx():
    """Modèle AlphaZero de Pgx (haiku), téléchargé dans BASELINES au premier appel."""
    import pgx
    return pgx.make_baseline_model("gardner_chess_v0", download_dir=str(BASELINES))
