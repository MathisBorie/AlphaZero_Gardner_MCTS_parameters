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
import re
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PARTIES_UNITE = 8                       # une « unité » = 8 parties entre deux joueurs
BASES = ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8", "pgx_mcts32"]   # minimax3 retiré : ~48x plus lent
POINTS = [("pt_1M", "1M"), ("pt_2M", "2M"), ("pt_4M", "4M"), ("", "8M")]
LOT = {"nn": 64, "aleatoire": 64, "glouton": 64, "minimax2": 32, "minimax3": 8, "pgx": 64, "pgx_mcts8": 32, "pgx_mcts32": 16, "bb": 1}
LOTS_PAR_MORCEAU = {"minimax2": 1, "minimax3": 1}              # types lents : un lot par morceau (répartis sur 10 GPU)
# joueurs « réseau + MCTS » : même recherche Gumbel (mctx) que pgx_mcts8, guidée par notre réseau PPO à 8 M,
# n simulations et m coups considérés à la racine ; nom : <réseau>+M<n>x<m>
MCTS_VERSIONS = ["A", "B", "C_STAB", "PRINC_SP"]
MCTS_REGLAGES = [(8, 8), (16, 8), (32, 16), (32, 8)]
LOT_MCTS = 32
EXCLURE = ("_AZ_",)                                              # runs AlphaZero retirés du classement
PLAFOND_TOUR = {"minimax2": 150}                                 # unités de 8 parties max. par tour de phase 2 (coût)

# Tournoi « AlphaZero » (TOURNOI=az) : la configuration du tournoi complémentaire à 294 joueurs (elo_avec_az.json),
# pour y ajouter des joueurs sur la même échelle. Runs AlphaZero inclus ; joueurs « +MCTS8 » (8 simulations, 16 coups
# considérés, le défaut de mctx à l'époque) pour tous les runs AlphaZero à 8 M et la meilleure graine PPO de chaque version.
TOURNOI_AZ = os.environ.get("TOURNOI") == "az"
SUFFIXE_MCTS8 = "+MCTS8"
MCTS8_PPO = ["A_s0", "B_s2", "C_STAB_s3", "C_s0", "PRINC2_s2", "PRINCN_s1", "PRINC_AIDES_s2", "PRINC_SP_s2", "PRINC_s1"]
if TOURNOI_AZ:
    BASES = ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8"]
    EXCLURE = ()


# ----------------------------------------------------------------------------- joueurs
def liste_reseaux(racine):
    """[(nom, dossier, indice du représentant)] dans un ordre fixe."""
    res = []
    for d in sorted(glob.glob(os.path.join(racine, "*_b8M_s*_gpu"))):
        base = os.path.basename(d).replace("_b8M", "").replace("_gpu", "")
        if any(x in base + "_" for x in EXCLURE):
            continue
        for sous, etiquette in POINTS:
            dd = os.path.join(d, sous) if sous else d
            if os.path.exists(os.path.join(dd, "final.pkl")) and os.path.exists(os.path.join(dd, "resume.json")):
                rep = json.load(open(os.path.join(dd, "resume.json"))).get("representant", 0)
                res.append((f"{base}@{etiquette}", dd, rep))
    return res


def liste_mcts(reseaux):
    """[(nom du joueur MCTS, indice du réseau dans reseaux)] : versions MCTS_VERSIONS à 8 M, tous les réglages."""
    res = []
    if TOURNOI_AZ:
        for k, (n, _, _) in enumerate(reseaux):
            base, point = n.split("@")
            if point == "8M" and ("_AZ" in base or base in MCTS8_PPO):
                res.append((n + SUFFIXE_MCTS8, k))
        return res
    for n_sim, m in MCTS_REGLAGES:
        for k, (n, _, _) in enumerate(reseaux):
            base, point = n.split("@")
            if point == "8M" and re.fullmatch(r"(.+)_s\d", base)[1] in MCTS_VERSIONS:
                res.append((f"{n}+M{n_sim}x{m}", k))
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
                 for k, n in enumerate(noms) if genre(n).startswith("m")}

        def garde(i, j):
            for a, b in ((i, j), (j, i)):
                if genre(noms[a]).startswith("m") and genre(noms[b]) == "n" and b not in tires[a]:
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
    """'b' (baseline), 'n' (réseau brut) ou 'm<n>x<m>' (réseau + MCTS)."""
    if nom in BASES:
        return "b"
    if nom.endswith(SUFFIXE_MCTS8):
        return "m8x16"
    r = re.search(r"\+(M\d+x\d+)$", nom)
    return r[1].lower() if r else "n"


def reglage(g):
    """'m32x16' -> (32, 16)."""
    a, b = g[1:].split("x")
    return int(a), int(b)


def type_paire(noms, i, j):
    """nn, bb, <baseline> (réseau brut contre elle), <réglage>:<baseline>, et <g1>|<g2> pour deux réseaux dont au moins
    un avec MCTS (g1 <= g2, 'n' = brut)."""
    gi, gj = genre(noms[i]), genre(noms[j])
    if gi == "b" and gj == "b":
        return "bb"
    if "b" in (gi, gj):
        b, g = (noms[j], gi) if gj == "b" else (noms[i], gj)
        return b if g == "n" else f"{g}:{b}"
    if gi == gj == "n":
        return "nn"
    return "|".join(sorted((gi, gj)))


def lot_de(t):
    if ":" in t:
        return min(LOT_MCTS, LOT[t.split(":")[1]])
    if "|" in t:
        return LOT_MCTS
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

    def pol_mcts(nsim, evaluer=None, m=16):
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
                                            num_simulations=nsim, invalid_actions=invalides, max_num_considered_actions=m,
                                            qtransform=mctx.qtransform_completed_by_mix_value, gumbel_scale=1.0)
            return out.action
        return f

    pols = dict(L.ANCRES)
    pols["minimax2"] = coup_minimax(2)
    pols["pgx_mcts8"] = pol_mcts(8)
    pols["pgx_mcts32"] = pol_mcts(32)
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

    def pol_g(g, p):
        """Politique d'un réseau de paramètres p selon son genre : 'n' brut, 'm<n>x<m>' avec MCTS."""
        if g == "n":
            return L.pol_reseau(p)
        n_sim, m = reglage(g)
        return pol_mcts(n_sim, lambda obs: L.reseau.apply(p, obs), m)

    f_paire, f_mb = {}, {}
    f_nn = jax.jit(jax.vmap(lambda a, b, c: match_r(L.pol_reseau(a), L.pol_reseau(b), c)))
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
            if t == "nn" or "|" in t:
                f = f_nn
                if "|" in t:
                    ga, gb = t.split("|")
                    lot = [(i, j) if genre(noms[i]) == ga else (j, i) for i, j in lot]   # le genre ga d'abord
                    if t not in f_paire:
                        f_paire[t] = jax.jit(jax.vmap(lambda a, b, c, ga=ga, gb=gb: match_r(pol_g(ga, a), pol_g(gb, b), c)))
                    f = f_paire[t]
                ia = jnp.array([net_de[i] for i, _ in lot]); ib = jnp.array([net_de[j] for _, j in lot])
                r = f(L.prendre(P, ia), L.prendre(P, ib), cles(len(lot)))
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
                if ":" in t:
                    if t not in f_mb:
                        g = t.split(":")[0]
                        f_mb[t] = jax.jit(jax.vmap(lambda a, c, g=g, b=b: match_r(pol_g(g, a), pols[b], c), in_axes=(0, 0)))
                    f = f_mb[t]
                else:
                    f = f_nb[b]
                r = f(L.prendre(P, jnp.array([net_de[k] for k in inet])), cles(len(lot)))
                lot_ij = [(k, noms.index(b)) for k in inet]
            r = np.asarray(jax.device_get(r))
            sortie += [(int(i), int(j), int(v), int(nu), int(d)) for (i, j), (v, nu, d) in zip(lot_ij, r)]
        return sortie

    return noms, N, jouer
