"""Ligue : variantes de tournoi pour PPO sur le minichess de Gardner, à budget total égal (demi-coups simulés).

Généralise mini_tournoi.py. Une « banque » de paramètres contient les apprenants (indices 0..L-1), un pool de copies gelées
(indices L..L+P-1) et, si besoin, le modèle AlphaZero de Pgx (indice L+P, blocs fixes à la fin). Les 512 parties sont groupées
en 16 blocs de 32 ; chaque bloc oppose deux entrées de la banque, tirées à chaque itération par l'appariement de la variante.
Chaque apprenant n'apprend que de ses coups (GAE par siège, comme dans mini_tournoi.py).

Usage :
    python ligue.py liste
    python ligue.py bench --var HOF
    python ligue.py train --var HOF --budget 6e6 --graine 0 --out runs/HOF_s0
    python ligue.py eval  --agents runs/*/agents.json --out eval.json
    python ligue.py exploit --cible runs/A_s0/final.pkl --agent 0 --budget 2e6 --out runs/X_A_s0
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import functools
import glob
import json
import pickle
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pgx

CFG = dict(
    nb_parties=512, nb_blocs=16, pas_par_rollout=32, epoques=4, taille_mb=2048, lr=3e-4, clip=0.2,
    coef_entropie=0.01, coef_valeur=0.5, norme_grad_max=0.5, gamma=1.0, lam=0.95, canaux=32, blocs=2,
    parties_eval=128, temperature_eval=0.5, eval_tous_les=1e6, taille_pool=16,
)
G = CFG["nb_parties"]
T = CFG["pas_par_rollout"]
NB_BLOCS = CFG["nb_blocs"]
GPB = G // NB_BLOCS
BLOC_DE = jnp.arange(G) // GPB

env = pgx.make("gardner_chess")
NB_ACTIONS = env.num_actions
init_lot = jax.vmap(env.init)
step_lot = jax.vmap(env.step)
DOSSIER_PGX = os.environ.get("DOSSIER_PGX", os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines"))


# ----------------------------------------------------------------------------- réseau
class BlocResiduel(nn.Module):
    canaux: int

    @nn.compact
    def __call__(self, x):
        y = nn.relu(nn.Conv(self.canaux, (3, 3))(x))
        y = nn.Conv(self.canaux, (3, 3))(y)
        return nn.relu(x + y)


class ActeurCritique(nn.Module):
    canaux: int
    blocs: int
    nb_actions: int

    @nn.compact
    def __call__(self, obs):
        x = obs.astype(jnp.float32)
        x = nn.relu(nn.Conv(self.canaux, (3, 3))(x))
        for _ in range(self.blocs):
            x = BlocResiduel(self.canaux)(x)
        p = nn.relu(nn.Conv(32, (1, 1))(x)).reshape(x.shape[0], -1)
        logits = nn.Dense(self.nb_actions, kernel_init=nn.initializers.orthogonal(0.01))(p)
        v = nn.relu(nn.Conv(8, (1, 1))(x)).reshape(x.shape[0], -1)
        v = nn.relu(nn.Dense(64)(v))
        v = jnp.tanh(nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v))
        return logits, v.squeeze(-1)


reseau = ActeurCritique(CFG["canaux"], CFG["blocs"], NB_ACTIONS)
optimiseur = optax.chain(optax.clip_by_global_norm(CFG["norme_grad_max"]), optax.adam(CFG["lr"], eps=1e-5))


def masquer(logits, masque):
    return jnp.where(masque, logits, -1e9)


def empiler(arbres):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *arbres)


def prendre(arbre, i):
    return jax.tree_util.tree_map(lambda x: x[i], arbre)


def reinit_si_fini(etats, cle):
    fini = etats.terminated | etats.truncated
    neufs = init_lot(jax.random.split(cle, fini.shape[0]))
    return jax.tree_util.tree_map(
        lambda a, b: jnp.where(fini.reshape(fini.shape + (1,) * (a.ndim - 1)), b, a), etats, neufs)


def avant_blocs(pb, obs):
    ob = obs.reshape((NB_BLOCS, GPB) + obs.shape[1:])
    logits, v = jax.vmap(reseau.apply)(pb, ob)
    return logits.reshape(G, -1), v.reshape(G)


_MODELE_AZ = None


def modele_az():
    global _MODELE_AZ
    if _MODELE_AZ is None:
        _MODELE_AZ = pgx.make_baseline_model("gardner_chess_v0", download_dir=DOSSIER_PGX)
    return _MODELE_AZ


# ----------------------------------------------------------------------------- rollout + GAE
def rollout(banque, sieges, etats, cle, meme_reseau, idx_az, nb_blocs_az):
    if meme_reseau:
        p = prendre(banque, 0)
        avant = lambda obs, cur: reseau.apply(p, obs)
    else:
        p0, p1 = prendre(banque, sieges[:, 0]), prendre(banque, sieges[:, 1])

        def avant(obs, cur):
            l0, v0 = avant_blocs(p0, obs)
            l1, v1 = avant_blocs(p1, obs)
            c = cur == 0
            logits, v = jnp.where(c[:, None], l0, l1), jnp.where(c, v0, v1)
            if nb_blocs_az:                                   # blocs AlphaZero : toujours les derniers
                d = (NB_BLOCS - nb_blocs_az) * GPB
                la, _ = modele_az()(obs[d:])
                siege_az = sieges[BLOC_DE[d:], cur[d:]] == idx_az
                logits = logits.at[d:].set(jnp.where(siege_az[:, None], la, logits[d:]))
            return logits, v

    def un_pas(c, _):
        etats, cle = c
        cle, ka, kr = jax.random.split(cle, 3)
        cur = etats.current_player
        logits, valeur = avant(etats.observation, cur)
        logits = masquer(logits, etats.legal_action_mask)
        action = jax.random.categorical(ka, logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], axis=1)[:, 0]
        suivants = step_lot(etats, action)
        fini = suivants.terminated | suivants.truncated
        trans = dict(obs=etats.observation, masque=etats.legal_action_mask, action=action, logp=logp,
                     valeur=valeur, joueur=cur, rec=suivants.rewards, fini=fini)
        return (reinit_si_fini(suivants, kr), cle), trans

    (etats, cle), traj = jax.lax.scan(un_pas, (etats, cle), None, T)
    cur = etats.current_player
    if meme_reseau:
        _, v = reseau.apply(p, etats.observation)
        v0 = v1 = v
    else:
        _, v0 = avant_blocs(p0, etats.observation)
        _, v1 = avant_blocs(p1, etats.observation)
    boot = jnp.stack([jnp.where(cur == 0, v0, -v0), jnp.where(cur == 1, v1, -v1)])
    return etats, traj, boot


def rollout_az(banque, sieges, etats, cle, meme_reseau, nb_sims):
    """Comme rollout, mais chaque coup est choisi par une recherche Gumbel MuZero (mctx) de nb_sims simulations,
    guidée par le réseau du joueur au trait (chacun cherche avec son propre réseau, sans connaître celui d'en face).
    Enregistre la politique améliorée par la recherche (cible de la politique, comme AlphaZero)."""
    import mctx
    if meme_reseau:
        p = prendre(banque, 0)
        avant = lambda obs, qui: reseau.apply(p, obs)
    else:
        p0, p1 = prendre(banque, sieges[:, 0]), prendre(banque, sieges[:, 1])

        def avant(obs, qui):                                   # qui : joueur dont on utilise le réseau
            l0, v0 = avant_blocs(p0, obs)
            l1, v1 = avant_blocs(p1, obs)
            c = qui == 0
            return jnp.where(c[:, None], l0, l1), jnp.where(c, v0, v1)

    def un_pas(c, _):
        etats, cle = c
        cle, km, kr = jax.random.split(cle, 3)
        cur = etats.current_player

        def rec(params, rng, action, state):                   # nœud fils : évalué par le réseau du joueur à la racine
            cp = state.current_player
            state = step_lot(state, action)
            logits, value = avant(state.observation, cur)
            logits = masquer(logits - logits.max(-1, keepdims=True), state.legal_action_mask)
            reward = state.rewards[jnp.arange(G), cp]
            fin = state.terminated | state.truncated
            value = jnp.where(fin, 0.0, value)
            discount = jnp.where(fin, 0.0, -jnp.ones_like(value))
            return mctx.RecurrentFnOutput(reward=reward, discount=discount, prior_logits=logits, value=value), state

        logits, valeur = avant(etats.observation, cur)
        racine = mctx.RootFnOutput(prior_logits=masquer(logits - logits.max(-1, keepdims=True), etats.legal_action_mask),
                                   value=valeur, embedding=etats)
        fini0 = etats.terminated | etats.truncated
        out = mctx.gumbel_muzero_policy(params=None, rng_key=km, root=racine, recurrent_fn=rec, num_simulations=nb_sims,
                                        invalid_actions=~etats.legal_action_mask & ~fini0[:, None],
                                        qtransform=mctx.qtransform_completed_by_mix_value, gumbel_scale=1.0)
        action = out.action
        suivants = step_lot(etats, action)
        fini = suivants.terminated | suivants.truncated
        trans = dict(obs=etats.observation, masque=etats.legal_action_mask, pi=out.action_weights, action=action,
                     valeur=valeur, joueur=cur, rec=suivants.rewards, fini=fini)
        return (reinit_si_fini(suivants, kr), cle), trans

    (etats, cle), traj = jax.lax.scan(un_pas, (etats, cle), None, T)
    cur = etats.current_player
    if meme_reseau:
        _, v = reseau.apply(p, etats.observation)
        v0 = v1 = v
    else:
        _, v0 = avant_blocs(p0, etats.observation)
        _, v1 = avant_blocs(p1, etats.observation)
    boot = jnp.stack([jnp.where(cur == 0, v0, -v0), jnp.where(cur == 1, v1, -v1)])
    return etats, traj, boot


def gae_par_siege(traj, boot):
    g, lam = CFG["gamma"], CFG["lam"]
    sorties = []
    for s in range(2):
        def pas(c, t):
            acc, v_suiv, gae_suiv, cont = c
            rec, fini, mien, v = t
            acc = jnp.where(fini, 0.0, acc)
            v_suiv = jnp.where(fini, 0.0, v_suiv)
            gae_suiv = jnp.where(fini, 0.0, gae_suiv)
            cont = jnp.where(fini, 0.0, cont)
            acc = acc + rec
            delta = acc + g * cont * v_suiv - v
            gae = delta + g * lam * cont * gae_suiv
            nouv = (jnp.where(mien, 0.0, acc), jnp.where(mien, v, v_suiv),
                    jnp.where(mien, gae, gae_suiv), jnp.where(mien, 1.0, cont))
            return nouv, jnp.where(mien, gae, 0.0)

        init = (jnp.zeros(G), boot[s], jnp.zeros(G), jnp.ones(G))
        _, adv = jax.lax.scan(pas, init, (traj["rec"][..., s], traj["fini"], traj["joueur"] == s, traj["valeur"]),
                              reverse=True)
        sorties.append(adv)
    adv = jnp.where(traj["joueur"] == 0, sorties[0], sorties[1])
    return adv, adv + traj["valeur"]


# ----------------------------------------------------------------------------- PPO
def perte_ppo(params, mb, coef_ent, clip=None):
    """clip : ε du ratio (None = CFG ; 1e9 = sans clip, objectif r·Â)."""
    eps = CFG["clip"] if clip is None else clip
    logits, valeur = reseau.apply(params, mb["obs"])
    logits = masquer(logits, mb["masque"])
    logp_tous = jax.nn.log_softmax(logits)
    logp = jnp.take_along_axis(logp_tous, mb["action"][:, None], axis=1)[:, 0]
    w = mb["w"]
    ws = w.sum() + 1e-8
    moy = lambda x: (x * w).sum() / ws
    adv = mb["adv"]
    mu = moy(adv)
    adv = (adv - mu) / (jnp.sqrt(moy((adv - mu) ** 2)) + 1e-8)
    ratio = jnp.exp(logp - mb["logp"])
    perte_pol = -moy(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv))
    perte_val = 0.5 * moy((valeur - mb["ret"]) ** 2)
    entropie = moy(-jnp.where(mb["masque"], jnp.exp(logp_tous) * logp_tous, 0.0).sum(-1))
    total = perte_pol + CFG["coef_valeur"] * perte_val - coef_ent * entropie
    return total, dict(perte_val=perte_val, entropie=entropie, kl=moy((ratio - 1) - jnp.log(ratio)))


def perte_az(params, mb, coef_ent):
    """AlphaZero : entropie croisée vers la politique de la recherche + erreur quadratique de la valeur
    (cible : retour λ, comme le critique de PPO, car les parties continuent d'une itération à l'autre)."""
    logits, valeur = reseau.apply(params, mb["obs"])
    logp_tous = jax.nn.log_softmax(masquer(logits, mb["masque"]))
    w = mb["w"]
    ws = w.sum() + 1e-8
    moy = lambda x: (x * w).sum() / ws
    pi = mb["pi"]
    ce = -(pi * jnp.where(mb["masque"], logp_tous, 0.0)).sum(-1)
    h_pi = -(pi * jnp.log(jnp.where(pi > 0, pi, 1.0))).sum(-1)
    perte_pol = moy(ce)
    perte_val = 0.5 * moy((valeur - mb["ret"]) ** 2)
    entropie = moy(-jnp.where(mb["masque"], jnp.exp(logp_tous) * logp_tous, 0.0).sum(-1))
    return perte_pol + perte_val, dict(perte_val=perte_val, entropie=entropie, kl=moy(ce - h_pi))


def tailles(part, taille_mb=None):
    n = T * G * part
    nmb = max(1, round(n / (taille_mb or CFG["taille_mb"])))
    m = min(T * G, int(np.ceil(n * 1.04 / nmb)) * nmb)
    m = (m // nmb) * nmb
    return nmb, m


def faire_iteration(parts, ents, meme_reseau, idx_az=-1, nb_blocs_az=0, taille_mb=None, mcts=0, clip=None, epoques=None):
    """parts[n] : part maximale des coups jouée par l'apprenant n (fixe la taille de son échantillon).
    taille_mb : taille des mini-lots (par défaut CFG) ; plus petite = plus de mises à jour par échantillon.
    mcts : 0 = PPO ; > 0 = AlphaZero (recherche Gumbel de mcts simulations, perte perte_az)."""
    assert not (mcts and nb_blocs_az), "AlphaZero : pas de blocs contre le modèle Pgx"
    perte = perte_az if mcts else functools.partial(perte_ppo, clip=clip)
    L = len(parts)
    dims = [tailles(p, taille_mb) for p in parts]

    @jax.jit
    def iteration(apprenants, opts, pool, sieges, etats, cle):
        banque = empiler(list(apprenants))
        if pool is not None:
            banque = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), banque, pool)
        cle, kr = jax.random.split(cle)
        if mcts:
            etats, traj, boot = rollout_az(banque, sieges, etats, kr, meme_reseau, mcts)
        else:
            etats, traj, boot = rollout(banque, sieges, etats, kr, meme_reseau, idx_az, nb_blocs_az)
        adv, ret = gae_par_siege(traj, boot)
        agent = sieges[BLOC_DE[None, :], traj["joueur"]]
        plat = lambda x: x.reshape((T * G,) + x.shape[2:])
        donnees = {k: plat(traj[k]) for k in (("obs", "masque", "pi") if mcts else ("obs", "masque", "action", "logp"))}
        donnees.update(adv=plat(adv), ret=plat(ret))
        agent = plat(agent)
        nouv_p, nouv_o, infos = [], [], []
        for n in range(L):
            nmb, m = dims[n]
            tmb = m // nmb
            masque = agent == n
            nb = masque.sum()
            idx = jnp.nonzero(masque, size=m, fill_value=0)[0]
            d = {k: v[idx] for k, v in donnees.items()}
            d["w"] = (jnp.arange(m) < nb).astype(jnp.float32)
            p, o = apprenants[n], opts[n]
            inf_n = []
            for _ in range(epoques or CFG["epoques"]):
                cle, kp = jax.random.split(cle)
                perm = jax.random.permutation(kp, m)
                for b in range(nmb):
                    mb = {k: v[perm[b * tmb:(b + 1) * tmb]] for k, v in d.items()}
                    (_, inf), gr = jax.value_and_grad(perte, has_aux=True)(p, mb, ents[n])
                    up, o = optimiseur.update(gr, o, p)
                    p = optax.apply_updates(p, up)
                    inf_n.append(inf)
            nouv_p.append(p)
            nouv_o.append(o)
            inf_n = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x)), *inf_n)
            inf_n["nb_trans"] = nb
            infos.append(inf_n)
        fini = traj["fini"]
        r0 = jnp.where(fini, traj["rec"][..., 0], 0.0)              # résultat du joueur 0, parties finies
        res_somme = jax.ops.segment_sum(r0.sum(0), BLOC_DE, NB_BLOCS)
        res_n = jax.ops.segment_sum(fini.sum(0).astype(jnp.float32), BLOC_DE, NB_BLOCS)
        decis = (fini & (traj["rec"][..., 0] != 0)).sum()
        return tuple(nouv_p), tuple(nouv_o), etats, cle, dict(agents=infos, finies=fini.sum(), decisives=decis,
                                                               res_somme=res_somme, res_n=res_n)

    return iteration


# ----------------------------------------------------------------------------- variantes
def derangement(rng, membres):
    n = len(membres)
    while True:
        s = rng.permutation(n)
        if (s != np.arange(n)).all():
            return [(membres[i], membres[s[i]]) for i in range(n)]


class Ligue:
    """État de la ligue : apprenants, pool de copies gelées, statistiques de scores (EMA) pour PFSP."""

    def __init__(self, var, rng):
        self.v, self.rng = var, rng
        self.L = len(var["apprenants"])
        self.P = CFG["taille_pool"] if var.get("pool") else 0
        self.idx_az = self.L + self.P
        self.pool_rempli = [False] * self.P
        self.pool_info = [None] * self.P               # (apprenant d'origine, coups)
        self.score = {}                                # (a, b) -> score EMA de a contre b (ids : 'a3' ou 'p5')

    def ident(self, i):
        return f"a{i}" if i < self.L else (f"p{i - self.L}" if i < self.idx_az else "az")

    def remplis(self):
        return [self.L + j for j in range(self.P) if self.pool_rempli[j]]

    def s(self, a, b):
        return self.score.get((self.ident(a), self.ident(b)), 0.5)

    def tirer_pool(self, focal=None, pfsp=False):
        r = self.remplis()
        if not r:
            return None
        if pfsp and focal is not None:
            w = np.array([(1 - self.s(focal, j)) ** 2 + 1e-3 for j in r])
            return r[self.rng.choice(len(r), p=w / w.sum())]
        return r[self.rng.integers(len(r))]

    def sieges(self, coups):
        return self.v["apparier"](self, coups)

    def noter(self, sieges, res_somme, res_n, alpha=0.05):
        for b in range(NB_BLOCS):
            if res_n[b] == 0:
                continue
            a, c = int(sieges[b, 0]), int(sieges[b, 1])
            if a == c:
                continue
            sc = float((res_somme[b] / res_n[b] + 1) / 2)
            w = float(1 - (1 - alpha) ** float(res_n[b]))
            for x, y, val in ((a, c, sc), (c, a, 1 - sc)):
                k = (self.ident(x), self.ident(y))
                self.score[k] = (1 - w) * self.score.get(k, 0.5) + w * val


def blocs(paires, rng):
    """Liste de paires -> tableau [NB_BLOCS, 2], siège tiré au hasard dans chaque bloc."""
    assert len(paires) == NB_BLOCS, len(paires)
    s = np.zeros((NB_BLOCS, 2), np.int32)
    for b, (x, y) in enumerate(paires):
        s[b] = (x, y) if rng.integers(2) == 0 else (y, x)
    return s


def ap_selfplay(lg, coups):
    return np.zeros((NB_BLOCS, 2), np.int32)


def fabriquer_ap_snap(nb_pool, pfsp=False, nb_az=0):
    """Un apprenant : self-play, nb_pool blocs contre le pool, nb_az blocs contre AlphaZero (à la fin)."""
    def ap(lg, coups):
        paires = [(0, 0)] * (NB_BLOCS - nb_pool - nb_az)
        for _ in range(nb_pool):
            j = lg.tirer_pool(0, pfsp)
            paires.append((0, 0 if j is None else j))
        paires += [(0, lg.idx_az)] * nb_az
        return blocs(paires, lg.rng)
    return ap


def fabriquer_ap_pop(N, nb_groupes, nb_pool_par_membre=0, pfsp=False, nb_self_par_membre=0):
    """Population : nb_groupes dérangements (N blocs chacun), blocs contre le pool, blocs de self-play."""
    assert nb_groupes * N + N * (nb_pool_par_membre + nb_self_par_membre) == NB_BLOCS

    def ap(lg, coups):
        paires = []
        for _ in range(nb_groupes):
            paires += derangement(lg.rng, list(range(N)))
        for n in range(N):
            for _ in range(nb_pool_par_membre):
                j = lg.tirer_pool(n, pfsp)
                if j is None:                              # pool vide au début : un autre membre
                    j = (n + 1 + lg.rng.integers(N - 1)) % N
                paires.append((n, j))
            paires += [(n, n)] * nb_self_par_membre
        return blocs(paires, lg.rng)
    return ap


def fabriquer_ap_adapt(N, nb_groupes, max_extra):
    """Population : nb_groupes dérangements, puis les blocs restants en self-play pour les membres les plus faibles
    au tournoi interne (poids (1 − score moyen)², au plus max_extra blocs chacun)."""
    def ap(lg, coups):
        paires = []
        for _ in range(nb_groupes):
            paires += derangement(lg.rng, list(range(N)))
        moy = np.array([np.mean([lg.s(n, m) for m in range(N) if m != n]) for n in range(N)])
        w = (1 - moy) ** 2 + 1e-3
        extra = np.zeros(N, int)
        for _ in range(NB_BLOCS - len(paires)):
            q = np.where(extra < max_extra, w, 0.0)
            n = int(lg.rng.choice(N, p=q / q.sum()))
            extra[n] += 1
            paires.append((n, n))
        return blocs(paires, lg.rng)
    return ap


def fabriquer_ap_mix_sched(N):
    """Self-play puis tournoi : la part de self-play passe de 75 % à 25 % ; le reste contre les autres et le pool."""
    def ap(lg, coups):
        f = min(1.0, coups / lg.v["budget"])
        nb_self = int(round((0.75 - 0.5 * f) * NB_BLOCS / N)) * N     # 12 -> 4 blocs
        paires = []
        for n in range(N):
            paires += [(n, n)] * (nb_self // N)
        reste = NB_BLOCS - nb_self
        nb_pool = N                                                     # un bloc contre le pool par membre
        for _ in range((reste - nb_pool) // N):
            paires += derangement(lg.rng, list(range(N)))
        for n in range(N):
            j = lg.tirer_pool(n, True)
            paires.append((n, j if j is not None else (n + 1) % N))
        return blocs(paires, lg.rng)
    return ap


def fabriquer_ap_principal(nb_aides, nb_blocs_aide, nb_pool):
    """Un principal (indice 0) + des aides (exploiteurs du principal, réinitialisés sur une copie du principal)."""
    def ap(lg, coups):
        paires = []
        for a in range(1, nb_aides + 1):
            paires += [(0, a)] * nb_blocs_aide
        for _ in range(nb_pool):
            j = lg.tirer_pool(0, True)
            paires.append((0, j if j is not None else 1))
        paires += [(0, 0)] * (NB_BLOCS - len(paires))
        return blocs(paires, lg.rng)
    return ap


def fabriquer_ap_principaux(nb_princ, nb_aides):
    """Deux principaux qui jouent entre eux, en self-play et contre le pool (PFSP) ; un aide par principal."""
    def ap(lg, coups):
        paires = []
        for k in range(nb_princ):                                          # aide de k : indice nb_princ + k
            paires += [(k, nb_princ + k)] * 2
            j = lg.tirer_pool(k, True)
            paires.append((k, j if j is not None else 1 - k))
            paires += [(k, k)] * 3
        paires += [(0, 1)] * (NB_BLOCS - len(paires))
        return blocs(paires, lg.rng)
    return ap


def membre(ent=0.01, role="membre"):
    return dict(ent=ent, role=role)


# snap : liste de (apprenants copiés, tous les X coups) ; aides : (indices, réinitialisés tous les X coups, sur l'indice)
VARIANTES = {
    "A": dict(desc="self-play", apprenants=[membre()], apparier=ap_selfplay, meme_reseau=True),
    "B": dict(desc="self-play + 25 % de blocs contre 16 anciennes versions (uniforme)", apprenants=[membre()],
              pool=True, snap=[([0], 2.5e5)], apparier=fabriquer_ap_snap(4)),
    "B50": dict(desc="self-play + 50 % de blocs contre les anciennes versions", apprenants=[membre()],
                pool=True, snap=[([0], 2.5e5)], apparier=fabriquer_ap_snap(8)),
    "BPFSP": dict(desc="self-play + 25 % contre les anciennes versions, tirées en PFSP", apprenants=[membre()],
                  pool=True, snap=[([0], 2.5e5)], apparier=fabriquer_ap_snap(4, pfsp=True)),
    "AZ": dict(desc="self-play + 2 blocs sur 16 contre le modèle AlphaZero de Pgx", apprenants=[membre()],
               apparier=fabriquer_ap_snap(0, nb_az=2), az=2),
    "BAZ": dict(desc="B + 2 blocs contre AlphaZero", apprenants=[membre()], pool=True, snap=[([0], 2.5e5)],
                apparier=fabriquer_ap_snap(4, nb_az=2), az=2),
    "C": dict(desc="population N=4 naïve (dérangements)", apprenants=[membre()] * 4,
              apparier=fabriquer_ap_pop(4, 4)),
    "CENT": dict(desc="population naïve, entropie 0,02", apprenants=[membre(0.02)] * 4,
                 apparier=fabriquer_ap_pop(4, 4)),
    # stabilisation des populations (même budget) : mini-lots, PBT, appariement adaptatif, moyenne des poids
    "C_MB": dict(desc="C, mini-lots de 512 : autant de mises à jour par membre que A", apprenants=[membre()] * 4,
                 apparier=fabriquer_ap_pop(4, 4), taille_mb=512),
    "C_PBT": dict(desc="C + PBT : tous les 1 M coups, le plus faible au tournoi interne copie le meilleur",
                  apprenants=[membre()] * 4, apparier=fabriquer_ap_pop(4, 4), pbt=(1e6, 0.1)),
    "C_ADAPT": dict(desc="C, 2 dérangements + 8 blocs de self-play donnés aux membres qui perdent le plus",
                    apprenants=[membre()] * 4, apparier=fabriquer_ap_adapt(4, 2, 4), parts=[0.375] * 4),
    "C_MOY": dict(desc="C + moyenne douce des poids (τ = 0,05 par itération)", apprenants=[membre()] * 4,
                  apparier=fabriquer_ap_pop(4, 4), moyenne=0.05),
    "C_EMA": dict(desc="C + aimant de paramètres : rappel (τ = 0,05) vers sa propre moyenne glissante (taux 0,01)",
                  apprenants=[membre()] * 4, apparier=fabriquer_ap_pop(4, 4), aimant=(0.01, 0.05)),
    "C_STAB": dict(desc="C + mini-lots 512 + PBT + appariement adaptatif + moyenne douce",
                   apprenants=[membre()] * 4, apparier=fabriquer_ap_adapt(4, 2, 4), parts=[0.375] * 4,
                   taille_mb=512, pbt=(1e6, 0.1), moyenne=0.05),
    "C_STAB_SM": dict(desc="C_STAB sans la moyenne douce des poids (mini-lots 512 + PBT + appariement adaptatif)",
                      apprenants=[membre()] * 4, apparier=fabriquer_ap_adapt(4, 2, 4), parts=[0.375] * 4,
                      taille_mb=512, pbt=(1e6, 0.1)),
    "HOF_STAB": dict(desc="HOF + mini-lots 512 + PBT + moyenne douce", apprenants=[membre()] * 4, pool=True,
                     snap=[([0, 1, 2, 3], 1e6)], apparier=fabriquer_ap_pop(4, 3, 1), taille_mb=512,
                     pbt=(1e6, 0.1), moyenne=0.05),
    "HOF": dict(desc="population N=4 + hall of fame commun (1 bloc sur 4 contre le pool)", apprenants=[membre()] * 4,
                pool=True, snap=[([0, 1, 2, 3], 1e6)], apparier=fabriquer_ap_pop(4, 3, 1)),
    "HOF2": dict(desc="population N=2 + hall of fame", apprenants=[membre()] * 2, pool=True,
                 snap=[([0, 1], 5e5)], apparier=fabriquer_ap_pop(2, 6, 2)),
    "PFSP": dict(desc="population N=4, 2 groupes de dérangements + 2 blocs PFSP par membre contre le pool",
                 apprenants=[membre()] * 4, pool=True, snap=[([0, 1, 2, 3], 1e6)],
                 apparier=fabriquer_ap_pop(4, 2, 2, pfsp=True)),
    "STYLES": dict(desc="hall of fame, entropies 0,005 / 0,01 / 0,02 / 0,04",
                   apprenants=[membre(0.005), membre(0.01), membre(0.02), membre(0.04)], pool=True,
                   snap=[([0, 1, 2, 3], 1e6)], apparier=fabriquer_ap_pop(4, 3, 1)),
    "MIX": dict(desc="N=4 : 2 blocs de self-play, 1 dérangement, 1 bloc PFSP contre le pool, par membre",
                apprenants=[membre()] * 4, pool=True, snap=[([0, 1, 2, 3], 1e6)],
                apparier=fabriquer_ap_pop(4, 1, 1, pfsp=True, nb_self_par_membre=2)),
    "MIX2": dict(desc="N=2 : 4 blocs de self-play, 2 dérangements, 2 blocs PFSP pool, par membre",
                 apprenants=[membre()] * 2, pool=True, snap=[([0, 1], 5e5)],
                 apparier=fabriquer_ap_pop(2, 2, 2, pfsp=True, nb_self_par_membre=4)),
    "SCHED": dict(desc="N=4 : self-play de 75 % à 25 % des blocs, puis tournoi + pool PFSP",
                  apprenants=[membre()] * 4, pool=True, snap=[([0, 1, 2, 3], 1e6)], apparier=fabriquer_ap_mix_sched(4)),
    "PRINC": dict(desc="1 principal + 3 aides-exploiteurs (copiés du principal tous les 1 M), pool PFSP",
                  apprenants=[membre(role="principal")] + [membre(role="aide")] * 3, pool=True,
                  snap=[([0], 5e5)], aides=([1, 2, 3], 1e6, 0), apparier=fabriquer_ap_principal(3, 2, 2)),
    "PRINCN": dict(desc="1 principal + 3 aides neufs (réinitialisés au hasard tous les 1,5 M), pool PFSP",
                   apprenants=[membre(role="principal")] + [membre(role="aide")] * 3, pool=True,
                   snap=[([0], 5e5)], aides=([1, 2, 3], 1.5e6, None), apparier=fabriquer_ap_principal(3, 2, 2)),
    # variantes « principal + aides » complémentaires
    "PRINC2": dict(desc="1 principal + 2 aides-exploiteurs (copiés du principal tous les 1 M), pool PFSP, 10 blocs de self-play",
                   apprenants=[membre(role="principal")] + [membre(role="aide")] * 2, pool=True,
                   snap=[([0], 5e5)], aides=([1, 2], 1e6, 0), apparier=fabriquer_ap_principal(2, 2, 2)),
    "PRINCMIX": dict(desc="1 principal + 3 aides : 2 copiés du principal, 1 neuf (réinitialisés tous les 1 M), pool PFSP",
                     apprenants=[membre(role="principal")] + [membre(role="aide")] * 3, pool=True,
                     snap=[([0], 5e5)], aides=([1, 2, 3], 1e6, [0, 0, None]), apparier=fabriquer_ap_principal(3, 2, 2)),
    "PRINC_SP": dict(desc="PRINC sans blocs contre le pool : 6 blocs contre les aides, 10 de self-play",
                     apprenants=[membre(role="principal")] + [membre(role="aide")] * 3, pool=True,
                     snap=[([0], 5e5)], aides=([1, 2, 3], 1e6, 0), apparier=fabriquer_ap_principal(3, 2, 0)),
    "PRINC_AIDES": dict(desc="1 principal + 4 aides-exploiteurs (copiés du principal tous les 1 M), 16 blocs contre les aides, "
                             "ni self-play ni pool",
                        apprenants=[membre(role="principal")] + [membre(role="aide")] * 4, pool=True,
                        snap=[([0], 5e5)], aides=([1, 2, 3, 4], 1e6, 0), apparier=fabriquer_ap_principal(4, 4, 0)),
    "LIGUE": dict(desc="2 principaux (jouent entre eux, self-play, pool PFSP) + 1 aide-exploiteur chacun",
                  apprenants=[membre(role="principal")] * 2 + [membre(role="aide")] * 2, pool=True,
                  snap=[([0, 1], 5e5)], aides=([2, 3], 1e6, "propre"), apparier=fabriquer_ap_principaux(2, 2)),
}

# AlphaZero (Gumbel, 8 simulations) avec les mêmes appariements que la variante PPO correspondante
for _v in ("A", "B", "C_STAB", "PRINC_SP"):
    VARIANTES[_v + "_AZ"] = dict(VARIANTES[_v], mcts=8,
                                 desc="AlphaZero Gumbel (8 simulations) ; appariements de " + _v + " : " + VARIANTES[_v]["desc"])
# Pourquoi la population gagne en AlphaZero : plus de mises à jour par donnée, ou effet d'ensemble de la moyenne des poids ?
# PPO sans clip : la population (ou les anciennes versions) peut-elle remplacer ce garde-fou ?
for _v in ("A", "B", "C_STAB", "PRINC_SP"):
    VARIANTES[_v + "_NC"] = dict(VARIANTES[_v], clip=1e9, desc="sans clip (objectif r·Â) ; " + VARIANTES[_v]["desc"])
for _v in ("A", "B", "C_STAB", "PRINC_SP"):
    VARIANTES[_v + "_A2C"] = dict(VARIANTES[_v], clip=1e9, epoques=1,
                                  desc="A2C (1 époque, sans clip : chaque transition sert une fois) ; " + VARIANTES[_v]["desc"])
VARIANTES["A_AZ_MB"] = dict(VARIANTES["A_AZ"], taille_mb=512,
                            desc="A_AZ avec des mini-lots de 512 (autant de mises à jour par donnée que C_STAB)")
VARIANTES["C_AZ"] = dict(VARIANTES["C"], mcts=8,
                         desc="AlphaZero Gumbel (8 simulations) ; population naïve, paramètres de A_AZ")
VARIANTES["C_MB_AZ"] = dict(VARIANTES["C_MB"], mcts=8,
                            desc="C_AZ + mini-lots de 512 (autant de mises à jour par membre que A_AZ)")
VARIANTES["C_STAB_SM_AZ"] = dict(VARIANTES["C_STAB_SM"], mcts=8,
                                 desc="C_STAB_AZ sans la moyenne douce des poids (mini-lots 512 + PBT + appariement adaptatif)")
VARIANTES["C_STAB_AZ_2048"] = dict(VARIANTES["C_STAB_AZ"], taille_mb=2048,
                                   desc="C_STAB_AZ avec les mini-lots de 2048 de A_AZ (PBT + appariement adaptatif + moyenne des poids seuls)")


@jax.jit
def moyenner(apprenants, tau):
    """Rapproche chaque apprenant de la moyenne des poids de la population : θ_i ← (1 − τ) θ_i + τ θ̄."""
    m = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x), 0), *apprenants)
    return tuple(jax.tree_util.tree_map(lambda a, b: (1 - tau) * a + tau * b, p, m) for p in apprenants)


@jax.jit
def aimanter(apprenants, aimants, a, tau):
    """Aimant de paramètres (style EMAgnet / R-NaD) : chaque apprenant suit sa propre moyenne glissante
    a_i ← (1 − a) a_i + a θ_i, puis est tiré vers elle : θ_i ← (1 − τ) θ_i + τ a_i."""
    aimants = tuple(jax.tree_util.tree_map(lambda m, t: (1 - a) * m + a * t, m_, t_) for m_, t_ in zip(aimants, apprenants))
    apprenants = tuple(jax.tree_util.tree_map(lambda t, m: (1 - tau) * t + tau * m, t_, m_) for t_, m_ in zip(apprenants, aimants))
    return apprenants, aimants


def capacites(var, rng):
    """Part maximale des coups par apprenant, estimée en tirant l'appariement avec un pool plein."""
    lg = Ligue(var, rng)
    lg.pool_rempli = [True] * lg.P
    cnt = np.zeros(lg.L)
    for _ in range(300):
        s = lg.sieges(var.get("budget", 6e6) * rng.random())
        for n in range(lg.L):
            cnt[n] = max(cnt[n], (s == n).sum())
    return [c / (2 * NB_BLOCS) for c in cnt]


# ----------------------------------------------------------------------------- adversaires fixes et matchs
VALEURS = jnp.array([1.0, 3.0, 3.0, 5.0, 9.0, 0.0])
MAX_COUPS = 48


def materiel(obs):
    obs = obs.astype(jnp.float32)
    return (obs[..., 0:6].sum((0, 1)) * VALEURS).sum() - (obs[..., 6:12].sum((0, 1)) * VALEURS).sum()


def coup_aleatoire(cle, etat):
    return jax.random.categorical(cle, jnp.where(etat.legal_action_mask, 0.0, -jnp.inf))


def coup_glouton(cle, etat):
    coups = jnp.nonzero(etat.legal_action_mask, size=MAX_COUPS, fill_value=0)[0]
    valide = jnp.arange(MAX_COUPS) < etat.legal_action_mask.sum()
    suivants = jax.vmap(env.step, in_axes=(None, 0))(etat, coups)
    note = -jax.vmap(materiel)(suivants.observation)
    note = note + 1000.0 * suivants.rewards[:, etat.current_player]
    note = note + 1e-3 * jax.random.uniform(cle, (MAX_COUPS,))
    return coups[jnp.argmax(jnp.where(valide, note, -jnp.inf))]


def en_lot(pol):
    return lambda cle, etats: jax.vmap(pol)(jax.random.split(cle, etats.current_player.shape[0]), etats)


def pol_reseau(params, temperature=CFG["temperature_eval"]):
    def f(cle, etats):
        logits, _ = reseau.apply(params, etats.observation)
        return jax.random.categorical(cle, masquer(logits, etats.legal_action_mask) / temperature)
    return f


ANCRES = {"aleatoire": en_lot(coup_aleatoire), "glouton": en_lot(coup_glouton)}


def charger_pgx():
    try:
        m = modele_az()

        def f(cle, etats):
            logits, _ = m(etats.observation)
            return jax.random.categorical(cle, masquer(logits, etats.legal_action_mask) / CFG["temperature_eval"])
        ANCRES["pgx"] = f
        print("modèle Pgx chargé", flush=True)
    except (Exception, SystemExit) as e:
        print("modèle Pgx indisponible :", repr(e)[:200], flush=True)


def match(pol0, pol1, cle, n):
    cle, k = jax.random.split(cle)
    etats = init_lot(jax.random.split(k, n))

    def cont(c):
        return ~(c[0].terminated | c[0].truncated).all()

    def corps(c):
        etats, cle, tot = c
        cle, k0, k1 = jax.random.split(cle, 3)
        a = jnp.where(etats.current_player == 0, pol0(k0, etats), pol1(k1, etats))
        deja = etats.terminated | etats.truncated
        etats = step_lot(etats, a)
        return etats, cle, tot + jnp.where(deja, 0.0, etats.rewards[:, 0])

    _, _, r = jax.lax.while_loop(cont, corps, (etats, cle, jnp.zeros(n)))
    return dict(score=((r + 1) / 2).mean(), victoires=(r > 0).mean(), nulles=(r == 0).mean(), defaites=(r < 0).mean())


_cache = {}


def match_ancre(params, nom, cle, n=CFG["parties_eval"]):
    if (nom, n) not in _cache:
        _cache[(nom, n)] = jax.jit(lambda p, c: match(pol_reseau(p), ANCRES[nom], c, n))
    return {k: float(v) for k, v in jax.device_get(_cache[(nom, n)](params, cle)).items()}


def match_reseaux(pa, pb, cle, n=CFG["parties_eval"]):
    if ("rr", n) not in _cache:
        _cache[("rr", n)] = jax.jit(lambda a, b, c: match(pol_reseau(a), pol_reseau(b), c, n))
    return {k: float(v) for k, v in jax.device_get(_cache[("rr", n)](pa, pb, cle)).items()}


# ----------------------------------------------------------------------------- entraînement
def entrainer(nom_var, budget, dossier, graine=0, cible=None, journal_eval=True, var=None, reprise=None, depart=0,
              points=None, etat_reprise=None):
    """reprise : final.pkl d'un run de la même variante arrêté à `depart` coups ; l'entraînement reprend de ces poids
    jusqu'à `budget` coups au total. Optimiseurs neufs, scores de ligue remis à 0,5, pool réamorcé avec les membres.
    points : budgets (en coups) où l'on sauvegarde un point de contrôle complet dans dossier/pt_<x>M/ :
    final.pkl + resume.json (comme un run fini) et etat.pkl (tous les réseaux, aides compris, états Adam, pool,
    scores de ligue, échéanciers, clés aléatoires, parties en cours).
    etat_reprise : etat.pkl d'un point de contrôle ; l'entraînement reprend exactement là où il s'était arrêté."""
    os.makedirs(dossier, exist_ok=True)
    var = dict(var or VARIANTES[nom_var], budget=budget)
    rng = np.random.default_rng(graine)
    L = len(var["apprenants"])
    if cible is not None:                                    # exploiteur : la cible gelée occupe le pool (1 entrée)
        parts = [0.5]
    elif var.get("parts"):
        parts = list(var["parts"])
    else:
        parts = capacites(var, np.random.default_rng(graine + 1000))
    ents = [a["ent"] for a in var["apprenants"]]
    lg = Ligue(var, rng)
    nb_az = var.get("az", 0)
    if cible is not None:
        lg.P, lg.idx_az = 1, 2
        lg.pool_rempli, lg.pool_info = [True], [("cible", 0)]
    iteration = faire_iteration(parts, ents, var.get("meme_reseau", False), lg.idx_az, nb_az, var.get("taille_mb"),
                                var.get("mcts", 0), var.get("clip"), var.get("epoques"))
    cle = jax.random.PRNGKey(graine)
    cle, ke = jax.random.split(cle)
    etats = init_lot(jax.random.split(ke, G))

    def neuf():
        nonlocal cle
        cle, k = jax.random.split(cle)
        return reseau.init(k, etats.observation[:1])

    apprenants = tuple(neuf() for _ in range(L))
    if reprise:
        repris = charger(reprise)
        assert len(repris) == L, f"reprise : {len(repris)} réseaux pour {L} apprenants"
        apprenants = tuple(jax.tree_util.tree_map(jnp.asarray, p) for p in repris)
        cle = jax.random.fold_in(cle, int(depart))
    opts = tuple(optimiseur.init(p) for p in apprenants)
    pool = None
    if cible is not None:
        pool = empiler([cible])
    elif lg.P or nb_az:
        pool = empiler([apprenants[0]] * (lg.P + (1 if nb_az else 0)))   # + entrée factice pour AlphaZero
    prochains_snaps = [x[1] for x in var.get("snap", [])]
    pbt = var.get("pbt")                                      # (période en coups, écart minimal de score moyen)
    prochain_pbt = pbt[0] if pbt else None
    tau_moy = var.get("moyenne")
    aimant = var.get("aimant")                               # (taux de la moyenne glissante, force de rappel)
    aimants = None
    aides = var.get("aides")
    prochain_reset = aides[1] if aides else None
    decalage = {}                                             # réinitialisations décalées des aides
    if aides:
        for k, a in enumerate(aides[0]):
            decalage[a] = aides[1] * (1 + k / len(aides[0]))

    f_journal = open(os.path.join(dossier, "journal.jsonl"), "a" if etat_reprise else "w")

    def ecrire(d):
        f_journal.write(json.dumps(d) + "\n")
        f_journal.flush()

    def evaluer(coups, minutes):
        nonlocal cle
        for n, p in enumerate(apprenants):
            ligne = dict(type="eval", agent=n, coups=coups, minutes=minutes)
            for nom in ("aleatoire", "glouton"):
                cle, k = jax.random.split(cle)
                ligne[nom] = match_ancre(p, nom, k)
            ecrire(ligne)
            print(f"[{nom_var} {minutes:5.1f} min | {coups / 1e6:5.2f} M] agent {n} : "
                  f"aléatoire {ligne['aleatoire']['score']:.0%}  glouton {ligne['glouton']['score']:.0%}", flush=True)

    def mettre_au_pool(params, origine, coups):
        nonlocal pool
        libres = [j for j in range(lg.P) if not lg.pool_rempli[j]]
        j = libres[0] if libres else int(rng.integers(lg.P))
        pool = jax.tree_util.tree_map(lambda s, a: s.at[j].set(a), pool, params)
        lg.pool_rempli[j] = True
        lg.pool_info[j] = (origine, coups)
        ident = f"p{j}"
        for k in [k for k in lg.score if ident in k]:
            del lg.score[k]

    roles = [a["role"] for a in var["apprenants"]]

    def choisir_representant(params, k_rr):
        """Le principal, ou le meilleur membre en round-robin interne (jamais les aides ni les ancres)."""
        rr = {}
        if cible is None and L > 1:
            cands = [n for n in range(L) if roles[n] != "aide"]
            tot = {n: [] for n in cands}
            for i, a in enumerate(cands):
                for b in cands[i + 1:]:
                    k_rr, k = jax.random.split(k_rr)
                    r = match_reseaux(params[a], params[b], k)
                    rr[f"{a}|{b}"] = r
                    tot[a].append(r["score"])
                    tot[b].append(1 - r["score"])
            return max(cands, key=lambda n: np.mean(tot[n]) if tot[n] else 0), rr
        return 0, rr

    points_restants = sorted(points or [])

    def sauver_point(nominal, minutes):
        dd = os.path.join(dossier, f"pt_{nominal / 1e6:g}M")
        os.makedirs(dd, exist_ok=True)
        params = [jax.device_get(p) for p in apprenants]
        with open(os.path.join(dd, "final.pkl"), "wb") as f:
            pickle.dump(params, f)
        etat = dict(variante=nom_var, graine=graine, coups=coups, it=it, apprenants=params,
                    opts=jax.device_get(opts), pool=None if pool is None else jax.device_get(pool),
                    pool_rempli=list(lg.pool_rempli), pool_info=list(lg.pool_info), score=dict(lg.score),
                    aimants=None if aimants is None else jax.device_get(aimants), decalage=dict(decalage),
                    prochains_snaps=list(prochains_snaps), prochain_pbt=prochain_pbt,
                    cle=jax.device_get(cle), rng=rng.bit_generator.state, etats=jax.device_get(etats))
        with open(os.path.join(dd, "etat.pkl"), "wb") as f:
            pickle.dump(etat, f)
        # clé séparée : sauvegarder un point ne change pas la suite de l'entraînement
        r, rr = choisir_representant(params, jax.random.fold_in(jax.random.PRNGKey(graine + 777), coups))
        with open(os.path.join(dd, "resume.json"), "w") as f:
            json.dump(dict(variante=nom_var, graine=graine, budget=nominal, coups=coups, minutes=minutes, roles=roles,
                           representant=r, round_robin=rr), f, indent=1)
        ecrire(dict(type="point", nominal=nominal, coups=coups, minutes=minutes, representant=r))
        print(f"[{nom_var}] point de contrôle {nominal / 1e6:g} M ({coups:,} coups, {minutes:.1f} min), "
              f"représentant {r}", flush=True)

    coups, it = 0, 0
    if reprise:                                              # recaler les échéanciers sur le point de reprise
        coups, it = int(depart), int(round(depart / (G * T)))
        for k, (qui, tous) in enumerate(var.get("snap", [])):
            for n in qui:
                mettre_au_pool(apprenants[n], f"a{n}", coups)
            while prochains_snaps[k] <= coups:
                prochains_snaps[k] += tous
        if aides:
            for a in aides[0]:
                while decalage[a] <= coups:
                    decalage[a] += aides[1]
        while prochain_pbt is not None and prochain_pbt <= coups:
            prochain_pbt += pbt[0]
    if etat_reprise:                                         # reprise exacte depuis un point de contrôle complet
        E = charger(etat_reprise)
        assert E["variante"] == nom_var and len(E["apprenants"]) == L, "point de contrôle d'une autre variante"
        vers_jnp = lambda x: jax.tree_util.tree_map(jnp.asarray, x)
        apprenants = tuple(vers_jnp(p) for p in E["apprenants"])
        opts = vers_jnp(E["opts"])
        pool = None if E["pool"] is None else vers_jnp(E["pool"])
        lg.pool_rempli, lg.pool_info, lg.score = list(E["pool_rempli"]), list(E["pool_info"]), dict(E["score"])
        aimants = None if E["aimants"] is None else vers_jnp(E["aimants"])
        decalage, prochains_snaps, prochain_pbt = dict(E["decalage"]), list(E["prochains_snaps"]), E["prochain_pbt"]
        coups, it = int(E["coups"]), int(E["it"])
        cle = jnp.asarray(E["cle"])
        rng.bit_generator.state = E["rng"]
        etats = vers_jnp(E["etats"])
        points_restants = [x for x in points_restants if x > coups]
        print(f"[{nom_var}] reprise exacte à {coups:,} coups depuis {etat_reprise}", flush=True)
    ecrire(dict(type="config", variante=nom_var, desc=var.get("desc", ""), budget=budget, graine=graine,
                reprise=dict(source=reprise, depart=depart) if reprise else None,
                etat_reprise=dict(source=etat_reprise, coups=coups) if etat_reprise else None, points=points,
                parts=parts, ents=ents, cfg=CFG,
                stab={k: var.get(k) for k in ("taille_mb", "pbt", "moyenne", "aimant", "mcts") if var.get(k)}))
    print(f"[{nom_var}] parts maximales {['%.3f' % p for p in parts]}", flush=True)
    debut, temps_eval = time.perf_counter(), 0.0
    if journal_eval and not etat_reprise:
        evaluer(coups, 0.0)
    prochaine_eval = CFG["eval_tous_les"]
    while prochaine_eval <= coups:
        prochaine_eval += CFG["eval_tous_les"]
    while coups < budget:
        s_np = lg.sieges(coups) if cible is None else np.array([[0, 1] if rng.integers(2) else [1, 0]
                                                                  for _ in range(NB_BLOCS)], np.int32)
        apprenants, opts, etats, cle, infos = iteration(apprenants, opts, pool, jnp.asarray(s_np), etats, cle)
        it += 1
        coups += G * T
        infos = jax.device_get(infos)
        lg.noter(s_np, infos["res_somme"], infos["res_n"])
        if cible is not None and it % 4 == 0:                # courbe d'apprentissage de l'exploiteur (EMA, a0 contre la cible)
            ecrire(dict(type="exploit", coups=coups, score=lg.s(0, 1)))
        minutes = (time.perf_counter() - debut) / 60
        ecrire(dict(type="iter", it=it, coups=coups, minutes=minutes, finies=int(infos["finies"]),
                    decisives=int(infos["decisives"]), sieges=s_np.tolist(),
                    agents=[{k: float(v) for k, v in a.items()} for a in infos["agents"]]))
        if it == 1:
            print(f"[{nom_var}] compilation + 1re itération : {minutes * 60:.1f} s", flush=True)
        for k, (qui, tous) in enumerate(var.get("snap", [])):
            if coups >= prochains_snaps[k]:
                for n in qui:
                    mettre_au_pool(apprenants[n], f"a{n}", coups)
                prochains_snaps[k] += tous
        if aides:
            app_l, opt_l = list(apprenants), list(opts)
            for a in aides[0]:
                if coups >= decalage[a]:
                    mettre_au_pool(apprenants[a], f"aide{a}", coups)
                    src = aides[2][aides[0].index(a)] if isinstance(aides[2], list) else aides[2]   # source par aide
                    if src is None:
                        app_l[a] = neuf()
                    elif src == "propre":                       # LIGUE : aide k copie son principal k
                        app_l[a] = app_l[a - len(aides[0])]
                    else:
                        app_l[a] = app_l[src]
                    opt_l[a] = optimiseur.init(app_l[a])
                    decalage[a] += aides[1]
                    for k in [k for k in lg.score if k[0] == f"a{a}" or k[1] == f"a{a}"]:
                        del lg.score[k]
            apprenants, opts = tuple(app_l), tuple(opt_l)
        if tau_moy:
            apprenants = moyenner(apprenants, tau_moy)
        if aimant:
            if aimants is None:
                aimants = apprenants
            apprenants, aimants = aimanter(apprenants, aimants, aimant[0], aimant[1])
        if pbt and coups >= prochain_pbt:
            membres = [n for n in range(L) if var["apprenants"][n]["role"] != "aide"]
            sm = {n: float(np.mean([lg.s(n, m) for m in membres if m != n])) for n in membres}
            pire, meilleur = min(sm, key=sm.get), max(sm, key=sm.get)
            if sm[meilleur] - sm[pire] >= pbt[1]:
                app_l, opt_l = list(apprenants), list(opts)
                app_l[pire], opt_l[pire] = app_l[meilleur], opt_l[meilleur]
                apprenants, opts = tuple(app_l), tuple(opt_l)
                for k in [k for k in lg.score if f"a{pire}" in k]:
                    del lg.score[k]
                print(f"[{nom_var}] PBT à {coups / 1e6:.2f} M : agent {pire} ({sm[pire]:.2f}) <- agent {meilleur} "
                      f"({sm[meilleur]:.2f})", flush=True)
            ecrire(dict(type="pbt", coups=coups, scores=sm, pire=pire, meilleur=meilleur,
                        copie=bool(sm[meilleur] - sm[pire] >= pbt[1])))
            prochain_pbt += pbt[0]
        if journal_eval and coups >= prochaine_eval:
            t0 = time.perf_counter()
            a = infos["agents"]
            print(f"   it {it} | entropie {[round(float(x['entropie']), 2) for x in a]} | "
                  f"KL {np.mean([x['kl'] for x in a]):.4f} | débit {coups / (minutes * 60 - temps_eval):,.0f} coups/s",
                  flush=True)
            ecrire(dict(type="ligue", coups=coups, score={f"{k[0]}|{k[1]}": v for k, v in lg.score.items()},
                        pool=lg.pool_info))
            evaluer(coups, minutes)
            temps_eval += time.perf_counter() - t0
            prochaine_eval += CFG["eval_tous_les"]
        while points_restants and coups >= points_restants[0]:
            t0 = time.perf_counter()
            sauver_point(points_restants.pop(0), (time.perf_counter() - debut) / 60)
            temps_eval += time.perf_counter() - t0
    minutes = (time.perf_counter() - debut) / 60
    if journal_eval:
        evaluer(coups, minutes)
    finaux = [jax.device_get(p) for p in apprenants]
    with open(os.path.join(dossier, "final.pkl"), "wb") as f:
        pickle.dump(finaux, f)
    # agent représentant : le principal, ou le meilleur membre en round-robin interne (jamais les ancres)
    cle, k_rr = jax.random.split(cle)
    rep, rr = choisir_representant(finaux, k_rr)
    resume = dict(variante=nom_var, graine=graine, budget=budget, minutes=minutes, roles=roles, representant=rep,
                  round_robin=rr, debit=coups / (minutes * 60 - temps_eval))
    with open(os.path.join(dossier, "resume.json"), "w") as f:
        json.dump(resume, f, indent=1)
    f_journal.close()
    print(f"[{nom_var}] fini en {minutes:.1f} min, représentant : agent {rep}", flush=True)
    return apprenants


# ----------------------------------------------------------------------------- commandes
def charger(chemin):
    with open(chemin, "rb") as f:
        return pickle.load(f)


def cmd_bench(args):
    var = dict(VARIANTES[args.var], budget=6e6)
    import tempfile; d = os.path.join(tempfile.gettempdir(), f"bench_{args.var}")
    budget = args.iters * G * T
    t = time.perf_counter()
    entrainer(args.var, budget, d, journal_eval=False, var=var)
    print(f"{args.var}: {budget / (time.perf_counter() - t):,.0f} coups/s (compilation comprise)")


def cmd_exploit(args):
    cible = charger(args.cible)[args.agent]
    app = entrainer("X", args.budget, args.out, graine=args.graine, cible=jax.tree_util.tree_map(jnp.asarray, cible),
                    journal_eval=False, var=dict(desc="exploiteur", apprenants=[membre()], apparier=None))
    r = match_reseaux(app[0], cible, jax.random.PRNGKey(99), 256)
    print(f"exploiteur vs {args.cible}[{args.agent}] : {r['score']:.0%} "
          f"(V{r['victoires']:.0%}/N{r['nulles']:.0%}/D{r['defaites']:.0%})", flush=True)
    r.update(cible=args.cible, agent=args.agent, budget=args.budget, graine=args.graine)
    with open(os.path.join(args.out, "resultat.json"), "w") as f:
        json.dump(r, f)


def cmd_eval(args):
    """Ancres (aléatoire, glouton, Pgx) pour chaque agent listé, puis tournoi croisé complet."""
    charger_pgx()
    agents = {}
    for motif in args.runs:
        for d in sorted(glob.glob(motif)):
            if not os.path.exists(os.path.join(d, "final.pkl")):
                continue
            ps = charger(os.path.join(d, "final.pkl"))
            res = json.load(open(os.path.join(d, "resume.json"))) if os.path.exists(os.path.join(d, "resume.json")) else {}
            nom = os.path.basename(os.path.normpath(d))
            qui = range(len(ps)) if args.tous else [res.get("representant", 0)]
            for i in qui:
                agents[nom if (len(ps) == 1 or not args.tous) else f"{nom}#{i}"] = ps[i]
    print(len(agents), "agents", flush=True)
    sortie = json.load(open(args.out)) if os.path.exists(args.out) else dict(ancres={}, croise={})
    cle = jax.random.PRNGKey(1234)
    for nom, p in agents.items():
        if nom in sortie["ancres"]:
            continue
        sortie["ancres"][nom] = {}
        for a in ANCRES:
            cle, k = jax.random.split(cle)
            sortie["ancres"][nom][a] = match_ancre(p, a, k, args.parties)
        print(nom, {a: f"{r['score']:.0%}" for a, r in sortie["ancres"][nom].items()}, flush=True)
        json.dump(sortie, open(args.out, "w"), indent=1)
    if args.croise:
        noms = list(agents)
        for i, a in enumerate(noms):
            for b in noms[i + 1:]:
                if f"{a}|{b}" in sortie["croise"] or f"{b}|{a}" in sortie["croise"]:
                    continue
                cle, k = jax.random.split(cle)
                sortie["croise"][f"{a}|{b}"] = match_reseaux(agents[a], agents[b], k, args.parties_croise)
            json.dump(sortie, open(args.out, "w"), indent=1)
            print("croisé", a, "fait", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("liste")
    b = sp.add_parser("bench"); b.add_argument("--var", default="A"); b.add_argument("--iters", type=int, default=6)
    t = sp.add_parser("train"); t.add_argument("--var", required=True); t.add_argument("--budget", type=float, default=6e6)
    t.add_argument("--reprise", default=None); t.add_argument("--depart", type=float, default=0)
    t.add_argument("--out", required=True); t.add_argument("--graine", type=int, default=0)
    t.add_argument("--points", type=float, nargs="*", default=None); t.add_argument("--etat_reprise", default=None)
    e = sp.add_parser("eval"); e.add_argument("--runs", nargs="+", required=True); e.add_argument("--out", required=True)
    e.add_argument("--parties", type=int, default=256); e.add_argument("--parties_croise", type=int, default=128)
    e.add_argument("--tous", action="store_true"); e.add_argument("--croise", action="store_true")
    x = sp.add_parser("exploit"); x.add_argument("--cible", required=True); x.add_argument("--agent", type=int, default=0)
    x.add_argument("--budget", type=float, default=2e6); x.add_argument("--out", required=True)
    x.add_argument("--graine", type=int, default=7)
    args = ap.parse_args()
    if args.cmd == "liste":
        for k, v in VARIANTES.items():
            print(f"{k:7s} {v['desc']}")
    else:
        {"bench": cmd_bench, "train": lambda a: entrainer(a.var, a.budget, a.out, a.graine, reprise=a.reprise, depart=a.depart,
                                     points=a.points, etat_reprise=a.etat_reprise),
         "eval": cmd_eval, "exploit": cmd_exploit}[args.cmd](args)
