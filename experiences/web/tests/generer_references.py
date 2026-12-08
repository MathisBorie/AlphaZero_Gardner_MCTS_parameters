"""Références pour tester le site (docs/js) contre pgx, jax et mctx.

    python3 experiences/web/tests/generer_references.py      # écrit references.json.gz (à côté)
    node experiences/web/tests/test.mjs                      # compare le JS à ces références

- règles : parties aléatoires (avec des allers-retours pour provoquer des répétitions) ; à chaque demi-coup,
  CRC32 de l'observation pgx (float32) et du masque des coups légaux, fin de partie et gain du joueur qui a joué ;
- réseau : logits et valeur (flax pour nos agents, haiku pour Pgx) sur des positions de ces parties ;
- recherche : mctx.gumbel_muzero_policy avec gumbel_scale = 0 (déterministe) : coup, visites, π′.
"""
import gzip
import json
import pathlib
import pickle
import sys
import zlib

import jax
import jax.numpy as jnp
import mctx
import numpy as np
import pgx
from pgx._src.gardner_chess_utils import PLANE_MAP, TO_MAP

ICI = pathlib.Path(__file__).resolve().parent
RACINE = ICI.parents[2]
sys.path.insert(0, str(RACINE / "experiences" / "jouer"))
env = pgx.make("gardner_chess")
step = jax.jit(env.step)
PLANE_MAP, TO_MAP = np.asarray(PLANE_MAP), np.asarray(TO_MAP)
crc = lambda x: zlib.crc32(np.ascontiguousarray(x).tobytes())


def parties(nb, rng, calme=False, debut=0):
    """calme : on évite prises et coups de pion, et les positions déjà vues deux fois -> règle des 100 demi-coups
    et limite des 256 demi-coups."""
    out = []
    for g in range(debut, debut + nb):
        s = env.init(jax.random.PRNGKey(g))
        dernier = {0: None, 1: None}
        actions, etapes = [], [dict(obs=crc(np.asarray(s.observation, np.float32)), legaux=crc(np.asarray(s.legal_action_mask, np.uint8)),
                                    fini=False, gain=0)]
        while not bool(s.terminated):
            legaux = np.nonzero(np.asarray(s.legal_action_mask))[0]
            if calme and rng.random() < 0.97:
                b = np.asarray(s._board)
                calmes = [x for x in legaux if b[x // 49] != 1 and b[TO_MAP[x // 49, x % 49]] >= 0]
                if calmes:
                    vus = np.asarray(s._hash_history)
                    ok = [x for x in calmes if ((vus == np.asarray(step(s, jnp.int32(x))._zobrist_hash)).all(1).sum() < 2)]
                    legaux = np.asarray(ok or calmes)
            a = int(rng.choice(legaux))
            j = int(s._turn)
            if not calme and dernier[j] is not None and rng.random() < 0.4:          # aller-retour -> répétitions
                de, vers = dernier[j]
                retour = vers * 49 + PLANE_MAP[vers, de]
                if PLANE_MAP[vers, de] >= 0 and s.legal_action_mask[retour]:
                    a = int(retour)
            dernier[j] = (a // 49, int(TO_MAP[a // 49, a % 49]))
            joueur = int(s.current_player)
            s = step(s, jnp.int32(a))
            actions.append(a)
            etapes.append(dict(obs=crc(np.asarray(s.observation, np.float32)), legaux=crc(np.asarray(s.legal_action_mask, np.uint8)),
                               fini=bool(s.terminated), gain=float(s.rewards[joueur])))
        out.append(dict(actions=actions, etapes=etapes))
        print(f"partie {g} : {len(actions)} demi-coups, gain final {etapes[-1]['gain']}", flush=True)
    return out


def rejouer(actions):
    s = env.init(jax.random.PRNGKey(0))
    for a in actions:
        s = step(s, jnp.int32(a))
    return s


def evaluateurs():
    import jouer as J                                      # même réseau et mêmes poids que l'appli locale
    ev = {nom: J.joueur(nom) for nom in ["A_s0@8M", "C_STAB_s2@8M"]}
    ev["pgx"] = pgx.make_baseline_model("gardner_chess_v0", download_dir=str(RACINE / "experiences" / "modal" / "baselines"))
    return ev


_CACHE = {}


def recherche(nom, evaluer, etat, n, m):
    if (nom, n, m) not in _CACHE:
        step_lot = jax.vmap(env.step)

        def rec(params, rng, action, state):
            cp = state.current_player
            state = step_lot(state, action)
            logits, value = evaluer(state.observation)
            logits = logits - logits.max(-1, keepdims=True)
            logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
            reward = state.rewards[jnp.arange(cp.shape[0]), cp]
            value = jnp.where(state.terminated, 0.0, value)
            discount = jnp.where(state.terminated, 0.0, -1.0 * jnp.ones_like(value))
            return mctx.RecurrentFnOutput(reward=reward, discount=discount, prior_logits=logits, value=value), state

        @jax.jit
        def f(etats):
            logits, value = evaluer(etats.observation)
            out = mctx.gumbel_muzero_policy(params=None, rng_key=jax.random.PRNGKey(0),
                                            root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=etats),
                                            recurrent_fn=rec, num_simulations=n, max_num_considered_actions=m,
                                            invalid_actions=~etats.legal_action_mask,
                                            qtransform=mctx.qtransform_completed_by_mix_value, gumbel_scale=0.0)
            return out.action[0], out.action_weights[0], out.search_tree.summary().visit_counts[0]
        _CACHE[(nom, n, m)] = f
    a, pi, vis = _CACHE[(nom, n, m)](jax.tree_util.tree_map(lambda x: x[None], etat))
    vis, pi = np.asarray(vis), np.asarray(pi)
    legaux = np.nonzero(np.asarray(etat.legal_action_mask))[0]
    return dict(action=int(a), visites=[[int(a), int(vis[a])] for a in np.nonzero(vis)[0]],
                pi=[[int(a), float(pi[a])] for a in legaux])


def main():
    rng = np.random.default_rng(0)
    P = parties(120, rng) + parties(20, rng, calme=True, debut=120)
    # positions variées : début, milieu, fin de plusieurs parties (non finies)
    positions = []
    for g in range(0, 120, 12):
        L = len(P[g]["actions"])
        for k in sorted({0, L // 3, (2 * L) // 3, L - 1}):
            positions.append(P[g]["actions"][:k])
    ev = evaluateurs()
    reseau = []
    for nom, f in ev.items():
        for pos in positions:
            s = rejouer(pos)
            logits, v = f(s.observation[None])
            reseau.append(dict(agent=nom, actions=pos, logits=np.asarray(logits[0], np.float64).round(6).tolist(),
                               valeur=float(v[0])))
        print(f"réseau {nom} : {len(positions)} positions", flush=True)
    rech = []
    for nom in ["A_s0@8M", "pgx"]:
        for pos in positions[::2]:
            s = rejouer(pos)
            for n, m in [(8, 8), (16, 8), (32, 16), (32, 8)]:
                rech.append(dict(agent=nom, actions=pos, n=n, m=m, **recherche(nom, ev[nom], s, n, m)))
        print(f"recherche {nom} : {len(positions[::2])} positions × 4 réglages", flush=True)
    data = dict(parties=P, reseau=reseau, recherche=rech)
    (ICI / "references.json.gz").write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode()))
    print("écrit", ICI / "references.json.gz")


if __name__ == "__main__":
    main()
