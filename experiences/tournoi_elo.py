"""Tournoi Elo : nos agents (toutes versions, toutes graines, points 1/2/4/8 M) + baselines, classement Bradley-Terry.

Joueurs
  - réseaux : pour chaque run <var>_b8M_s<g>_gpu, le représentant à 1, 2, 4 M (pt_*) et à la fin (8 M) ;
  - baselines : aléatoire, glouton (1 coup), minimax 2 et 3 demi-coups (matériel), Pgx AlphaZero seul,
    Pgx AlphaZero + MCTS (8 simulations, mctx Gumbel MuZero).
Même protocole que nos évaluations : politiques des réseaux échantillonnées à température 0,5, couleur tirée au hasard
par Pgx au début de chaque partie, une nulle compte ½.

Appariement
  - phase 1 : tout le monde contre tout le monde, 8 parties par paire ;
  - phase 2 : en plusieurs tours, des parties en plus réparties au prorata de p(1-p) (information de Fisher d'une
    partie sur l'écart R_i - R_j) : beaucoup de parties entre niveaux proches, très peu entre niveaux éloignés.

Classement : maximum de vraisemblance Bradley-Terry (algorithme MM), échelle Elo, aléatoire = 0 ;
intervalles à 95 % par bootstrap paramétrique sur les paires.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PARTIES_UNITE = 8                       # une « unité » = 8 parties entre deux joueurs
BASES = ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8"]   # minimax3 retiré : ~48x plus lent que minimax2
POINTS = [("pt_1M", "1M"), ("pt_2M", "2M"), ("pt_4M", "4M"), ("", "8M")]
LOT = {"nn": 64, "aleatoire": 64, "glouton": 64, "minimax2": 32, "minimax3": 8, "pgx": 64, "pgx_mcts8": 32, "bb": 1}
LOTS_PAR_MORCEAU = {"minimax2": 1, "minimax3": 1}              # types lents : un lot par morceau (répartis sur 10 GPU)
# joueurs « réseau + MCTS 8 » (même recherche Gumbel que pgx_mcts8, guidée par notre réseau) :
# les AlphaZero à 8 M (toutes les graines) et la meilleure graine à 8 M de chaque version PPO (Elo du tournoi précédent)
SUFFIXE_MCTS = "+MCTS8"
MCTS_PPO = ["A_s0", "B_s2", "C_STAB_s3", "C_s0", "PRINC2_s2", "PRINCN_s1", "PRINC_AIDES_s2", "PRINC_SP_s2", "PRINC_s1"]
LOT_MCTS = 32
PLAFOND_TOUR = {"minimax2": 150}                                 # unités de 8 parties max. par tour de phase 2 (coût)


# ----------------------------------------------------------------------------- joueurs
def liste_reseaux(racine):
    """[(nom, dossier, indice du représentant)] dans un ordre fixe."""
    res = []
    for d in sorted(glob.glob(os.path.join(racine, "*_b8M_s*_gpu"))):
        base = os.path.basename(d).replace("_b8M", "").replace("_gpu", "")
        for sous, etiquette in POINTS:
            dd = os.path.join(d, sous) if sous else d
            if os.path.exists(os.path.join(dd, "final.pkl")) and os.path.exists(os.path.join(dd, "resume.json")):
                rep = json.load(open(os.path.join(dd, "resume.json"))).get("representant", 0)
                res.append((f"{base}@{etiquette}", dd, rep))
    return res


def liste_mcts(reseaux):
    """[(nom du joueur MCTS, indice du réseau dans reseaux)]."""
    res = []
    for k, (n, _, _) in enumerate(reseaux):
        base, point = n.split("@")
        if point == "8M" and ("_AZ_s" in base or base in MCTS_PPO):
            res.append((n + SUFFIXE_MCTS, k))
    return res


def joueurs(racine):
    r = liste_reseaux(racine)
    return [n for n, _, _ in r] + [n for n, _ in liste_mcts(r)] + BASES


# ----------------------------------------------------------------------------- appariements
def phase1(noms, sous=None, rng=None, partenaires_mcts=None):
    """Toutes les paires (1 unité) ; avec sous : seulement celles qui touchent un joueur de sous (tournoi complémentaire).
    partenaires_mcts : si donné, un joueur MCTS (coûteux) ne joue en phase 1 que contre les baselines, les autres
    joueurs MCTS et partenaires_mcts réseaux bruts tirés au hasard ; la phase 2 complète là où c'est informatif."""
    paires = [(i, j) for i in range(len(noms)) for j in range(i + 1, len(noms)) if sous is None or i in sous or j in sous]
    if partenaires_mcts is not None:
        bruts = [k for k, n in enumerate(noms) if genre(n) == "n"]
        tires = {k: set(rng.choice(bruts, min(partenaires_mcts, len(bruts)), replace=False).tolist())
                 for k, n in enumerate(noms) if genre(n) == "m"}

        def garde(i, j):
            for a, b in ((i, j), (j, i)):
                if genre(noms[a]) == "m" and genre(noms[b]) == "n" and b not in tires[a]:
                    return False
            return True
        paires = [p for p in paires if garde(*p)]
    return [(i, j, 1) for i, j in paires]


def proba(R):
    return 1 / (1 + 10 ** (-(R[:, None] - R[None, :]) / 400))


def phase2(noms, R, parties, rng, sous=None):
    """Unités en plus, au prorata de p(1-p), arrondi stochastique (avec sous : paires touchant sous uniquement)."""
    p = proba(np.asarray(R))
    w = p * (1 - p)
    iu = np.triu_indices(len(noms), 1)
    w = w[iu]
    if sous is not None:
        garde = np.isin(iu[0], list(sous)) | np.isin(iu[1], list(sous))
        w = np.where(garde, w, 0.0)
    u = parties / PARTIES_UNITE * w / w.sum()
    k = np.floor(u + rng.random(u.shape)).astype(int)
    paires = [(int(i), int(j), int(n)) for i, j, n in zip(iu[0], iu[1], k) if n > 0]
    for b, plafond in PLAFOND_TOUR.items():                    # limiter les baselines coûteuses
        if b not in noms:
            continue
        ib = noms.index(b)
        tot = sum(n for i, j, n in paires if ib in (i, j))
        if tot > plafond:
            f = plafond / tot
            paires = [(i, j, int(np.floor(n * f + rng.random())) if ib in (i, j) else n) for i, j, n in paires]
            paires = [x for x in paires if x[2] > 0]
    return paires


def genre(nom):
    return "b" if nom in BASES else "m" if nom.endswith(SUFFIXE_MCTS) else "n"


def type_paire(noms, i, j):
    """nn, nm, mm (réseaux bruts / avec MCTS), <baseline> (réseau brut contre elle), m:<baseline>, bb."""
    gi, gj = genre(noms[i]), genre(noms[j])
    if gi == "b" and gj == "b":
        return "bb"
    if "b" in (gi, gj):
        b, g = (noms[j], gi) if gj == "b" else (noms[i], gj)
        return b if g == "n" else "m:" + b
    return gi + gj if gi == gj else "nm"


def lot_de(t):
    if t in ("nm", "mm") or t.startswith("m:"):
        return min(LOT_MCTS, LOT[t[2:]]) if t.startswith("m:") else LOT_MCTS
    return LOT[t]


def decouper(noms, paires, lots_par_morceau=12):
    """Morceaux de travail homogènes (même type de match) : [(type, [(i, j), ...])], une entrée = 8 parties."""
    par_type = {}
    for i, j, n in paires:
        t = type_paire(noms, i, j)
        par_type.setdefault(t, []).extend([(i, j)] * n)
    morceaux = []
    for t, l in sorted(par_type.items()):
        taille = lot_de(t) * (LOTS_PAR_MORCEAU.get(t.split(":")[-1], lots_par_morceau) if t != "bb" else 64)
        for k in range(0, len(l), taille):
            morceaux.append((t, l[k:k + taille]))
    return morceaux


# ----------------------------------------------------------------------------- classement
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


# ----------------------------------------------------------------------------- jeu (GPU)
def moteur(racine):
    """Charge les joueurs et renvoie jouer(type, [(i, j)]) -> [(i, j, V, N, D)] (8 parties par entrée)."""
    import jax
    import jax.numpy as jnp
    import ligue as L

    env = L.env
    reseaux = liste_reseaux(racine)
    mcts = liste_mcts(reseaux)
    noms = [n for n, _, _ in reseaux] + [n for n, _ in mcts] + BASES
    net_de = {k: k for k in range(len(reseaux))}                    # joueur -> indice de son réseau dans P
    net_de.update({len(reseaux) + k: i for k, (_, i) in enumerate(mcts)})
    P = L.empiler([jax.tree_util.tree_map(jnp.asarray, L.charger(os.path.join(d, "final.pkl"))[rep])
                   for _, d, rep in reseaux])
    N = len(reseaux)
    L.charger_pgx()
    m_az = L.modele_az()
    MAXC = L.MAX_COUPS

    def negamax(etat, prof):
        """Valeur matérielle (point de vue du joueur au trait) par recherche exhaustive à prof demi-coups."""
        if prof == 0:
            return L.materiel(etat.observation)
        coups = jnp.nonzero(etat.legal_action_mask, size=MAXC, fill_value=0)[0]
        valide = jnp.arange(MAXC) < etat.legal_action_mask.sum()
        suivants = jax.vmap(env.step, in_axes=(None, 0))(etat, coups)
        v = -jax.vmap(lambda s: negamax(s, prof - 1))(suivants)
        v = jnp.where(suivants.terminated, 1000.0 * suivants.rewards[:, etat.current_player], v)
        return jnp.max(jnp.where(valide, v, -1e9))

    def coup_minimax(prof):
        def f(cle, etat):
            coups = jnp.nonzero(etat.legal_action_mask, size=MAXC, fill_value=0)[0]
            valide = jnp.arange(MAXC) < etat.legal_action_mask.sum()
            suivants = jax.vmap(env.step, in_axes=(None, 0))(etat, coups)
            v = -jax.lax.map(lambda s: negamax(s, prof - 1), suivants)          # mémoire bornée : un fils à la fois
            v = jnp.where(suivants.terminated, 1000.0 * suivants.rewards[:, etat.current_player], v)
            v = v + 1e-3 * jax.random.uniform(cle, (MAXC,))                    # départage au hasard
            return coups[jnp.argmax(jnp.where(valide, v, -jnp.inf))]
        return L.en_lot(f)

    def pol_mcts(nsim, evaluer=None):
        import mctx
        m_az_ = evaluer or m_az

        def rec(params, rng, action, state):
            cp = state.current_player
            state = L.step_lot(state, action)
            logits, value = m_az_(state.observation)
            logits = logits - logits.max(-1, keepdims=True)
            logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
            reward = state.rewards[jnp.arange(cp.shape[0]), cp]
            value = jnp.where(state.terminated, 0.0, value)
            discount = jnp.where(state.terminated, 0.0, -1.0 * jnp.ones_like(value))
            return mctx.RecurrentFnOutput(reward=reward, discount=discount, prior_logits=logits, value=value), state

        def f(cle, etats):
            logits, value = m_az_(etats.observation)
            root = mctx.RootFnOutput(prior_logits=logits, value=value, embedding=etats)
            fini = etats.terminated | etats.truncated
            invalides = ~etats.legal_action_mask & ~fini[:, None]                # éviter un masque vide (parties finies)
            out = mctx.gumbel_muzero_policy(params=None, rng_key=cle, root=root, recurrent_fn=rec,
                                            num_simulations=nsim, invalid_actions=invalides,
                                            qtransform=mctx.qtransform_completed_by_mix_value, gumbel_scale=1.0)
            return out.action
        return f

    pols = dict(L.ANCRES)
    pols["minimax2"] = coup_minimax(2)
    pols["pgx_mcts8"] = pol_mcts(8)
    n = PARTIES_UNITE

    def compte(r):
        return jnp.stack([(r > 0).sum(), (r == 0).sum(), (r < 0).sum()])

    def match_r(pol0, pol1, cle):
        """Comme ligue.match, mais renvoie (V, N, D) du point de vue de pol0."""
        cle, k = jax.random.split(cle)
        etats = L.init_lot(jax.random.split(k, n))

        def cont(c):
            return ~(c[0].terminated | c[0].truncated).all()

        def corps(c):
            etats, cle, tot = c
            cle, k0, k1 = jax.random.split(cle, 3)
            a = jnp.where(etats.current_player == 0, pol0(k0, etats), pol1(k1, etats))
            deja = etats.terminated | etats.truncated
            etats = L.step_lot(etats, a)
            return etats, cle, tot + jnp.where(deja, 0.0, etats.rewards[:, 0])

        _, _, r = jax.lax.while_loop(cont, corps, (etats, cle, jnp.zeros(n)))
        return compte(r)

    pol_m = lambda p: pol_mcts(8, lambda obs: L.reseau.apply(p, obs))
    f_nn = jax.jit(jax.vmap(lambda a, b, c: match_r(L.pol_reseau(a), L.pol_reseau(b), c)))
    f_nm = jax.jit(jax.vmap(lambda a, b, c: match_r(L.pol_reseau(a), pol_m(b), c)))
    f_mm = jax.jit(jax.vmap(lambda a, b, c: match_r(pol_m(a), pol_m(b), c)))
    f_mb = {b: jax.jit(jax.vmap(lambda a, c, b=b: match_r(pol_m(a), pols[b], c), in_axes=(0, 0))) for b in BASES}
    f_nb = {b: jax.jit(jax.vmap(lambda a, c, b=b: match_r(L.pol_reseau(a), pols[b], c), in_axes=(0, 0)))
            for b in BASES}
    f_bb = {}
    cle0 = [jax.random.PRNGKey(int.from_bytes(os.urandom(4), "little"))]

    def cles(k):
        cle0[0], s = jax.random.split(cle0[0])
        return jax.random.split(s, k)

    def jouer(t, entrees):
        sortie = []
        B = lot_de(t)
        for s in range(0, len(entrees), B):
            lot = entrees[s:s + B]
            if t in ("nn", "nm", "mm"):
                if t == "nm":                                         # le réseau brut d'abord
                    lot = [(i, j) if genre(noms[j]) == "m" else (j, i) for i, j in lot]
                ia = jnp.array([net_de[i] for i, _ in lot]); ib = jnp.array([net_de[j] for _, j in lot])
                r = dict(nn=f_nn, nm=f_nm, mm=f_mm)[t](L.prendre(P, ia), L.prendre(P, ib), cles(len(lot)))
                lot_ij = lot
            elif t == "bb":
                i, j = lot[0]
                cle_ = (noms[i], noms[j])
                if cle_ not in f_bb:
                    f_bb[cle_] = jax.jit(lambda c, a=noms[i], b=noms[j]: match_r(pols[a], pols[b], c))
                r = f_bb[cle_](cles(1)[0])[None]
                lot_ij = lot
            else:                                                     # réseau (brut ou MCTS) contre une baseline
                b = t.split(":")[-1]
                inet = [i if noms[i] not in BASES else j for i, j in lot]
                f = f_mb[b] if t.startswith("m:") else f_nb[b]
                r = f(L.prendre(P, jnp.array([net_de[k] for k in inet])), cles(len(lot)))
                lot_ij = [(k, noms.index(b)) for k in inet]
            r = np.asarray(jax.device_get(r))
            sortie += [(int(i), int(j), int(v), int(nu), int(d)) for (i, j), (v, nu, d) in zip(lot_ij, r)]
        return sortie

    return noms, N, jouer
