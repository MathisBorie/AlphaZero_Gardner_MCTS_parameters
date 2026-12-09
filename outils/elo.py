"""Classement Elo : lecture de elo.json, agrégation des résultats de parties, Bradley-Terry et bootstrap."""
import json
import pathlib

import numpy as np

from outils.chemins import ELO


def lire_elo(source=ELO):
    """[(nom, dict(elo, bas, haut, parties))] dans l'ordre du tournoi ; bas/haut (IC 95 %) valent elo s'ils manquent.
    source : chemin de elo.json, ou son contenu déjà lu (dict)."""
    e = source if isinstance(source, dict) else json.loads(pathlib.Path(source).read_text())
    return [(nom, dict(elo=e["elo"][k], bas=e.get("bas", e["elo"])[k], haut=e.get("haut", e["elo"])[k],
                       parties=e["parties"][k])) for k, nom in enumerate(e["noms"])]


def agreger(resultats, M):
    """resultats : [(i, j, V, N, D)] du point de vue de i -> matrices S (score de i contre j) et n (parties)."""
    S = np.zeros((M, M))
    n = np.zeros((M, M))
    for i, j, v, nu, d in resultats:
        S[i, j] += v + nu / 2
        S[j, i] += d + nu / 2
        n[i, j] += v + nu + d
        n[j, i] += v + nu + d
    return S, n


def bradley_terry(S, n, ref, iters=3000, a_priori=0.1):
    """MM (Hunter 2004) avec une nulle compte ½ ; a priori faible (0,1 partie nulle par paire) contre les infinis."""
    M = S.shape[0]
    S = S + a_priori / 2 * (1 - np.eye(M))
    n = n + a_priori * (1 - np.eye(M))
    W = S.sum(1)
    g = np.ones(M)
    for _ in range(iters):
        g_new = W / (n / (g[:, None] + g[None, :])).sum(1)
        g_new /= np.exp(np.log(g_new).mean())
        if np.abs(np.log(g_new / g)).max() < 1e-9:
            g = g_new
            break
        g = g_new
    R = 400 * np.log10(g)
    return R - R[ref]


def bootstrap(resultats, M, ref, B=200, graine=0):
    rng = np.random.default_rng(graine)
    tirages = []
    tab = np.array([r[2:] for r in resultats], dtype=float)
    tot = tab.sum(1)
    for _ in range(B):
        nouv = [(r[0], r[1], *rng.multinomial(int(t), f / t)) for r, f, t in zip(resultats, tab, tot) if t > 0]
        tirages.append(bradley_terry(*agreger(nouv, M), ref, iters=800))
    T = np.array(tirages)
    return np.percentile(T, 2.5, axis=0), np.percentile(T, 97.5, axis=0)


