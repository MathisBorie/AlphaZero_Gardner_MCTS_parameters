"""Mini-étude : self-play (A), self-play + snapshots (B), population N=4 (C), à budget égal.

Même PPO, même réseau, mêmes hyperparamètres ; le budget est le nombre total de demi-coups simulés.
Chaque agent n'apprend que de SES coups, avec un GAE calculé sur sa propre séquence de coups
(les coups de l'adversaire font partie de l'environnement), y compris en self-play.

Usage :
    python mini_tournoi.py bench  --cond C
    python mini_tournoi.py train  --cond A --budget 3e6 --out runs/A
    python mini_tournoi.py eval   --runs runs/A runs/B runs/C --out runs/eval.json
    python mini_tournoi.py exploit --cible runs/A/final.pkl --agent 0 --budget 6e5 --out runs/X_A
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import pickle
import sys
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pgx

CFG = dict(
    nb_parties=512,
    nb_blocs=8,            # les parties sont groupées en blocs ; chaque bloc oppose deux agents fixes
    pas_par_rollout=32,
    epoques=4,
    taille_mb=2048,
    lr=3e-4,
    clip=0.2,
    coef_entropie=0.01,
    coef_valeur=0.5,
    norme_grad_max=0.5,
    gamma=1.0,
    lam=0.95,
    canaux=32,
    blocs=2,
    parties_eval=128,
    temperature_eval=0.5,
    eval_tous_les=5e5,     # demi-coups
    snap_tous_les=2.5e5,   # demi-coups (condition B)
    nb_snaps=8,
    part_snaps=0.25,       # part des blocs contre un snapshot (condition B)
    taille_pop=4,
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
        lambda a, b: jnp.where(fini.reshape(fini.shape + (1,) * (a.ndim - 1)), b, a), etats, neufs
    )


def avant_blocs(pb, obs):
    """pb : params empilés [NB_BLOCS, ...] ; obs [G, ...] -> logits [G, A], valeurs [G]."""
    ob = obs.reshape((NB_BLOCS, GPB) + obs.shape[1:])
    logits, v = jax.vmap(reseau.apply)(pb, ob)
    return logits.reshape(G, -1), v.reshape(G)


# ----------------------------------------------------------------------------- rollout + GAE
def rollout(banque, sieges, etats, cle, meme_reseau):
    """sieges [NB_BLOCS, 2] : indice dans la banque de l'agent qui joue le joueur 0 / 1 de chaque bloc."""
    if meme_reseau:
        p = prendre(banque, 0)
        avant = lambda obs, cur: reseau.apply(p, obs)
    else:
        p0, p1 = prendre(banque, sieges[:, 0]), prendre(banque, sieges[:, 1])

        def avant(obs, cur):
            l0, v0 = avant_blocs(p0, obs)
            l1, v1 = avant_blocs(p1, obs)
            c = cur == 0
            return jnp.where(c[:, None], l0, l1), jnp.where(c, v0, v1)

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

    # valeur finale pour le bootstrap, du point de vue de chaque siège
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
    """GAE sur la séquence de coups de chaque siège ; la récompense d'un coup inclut la réponse adverse."""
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
        _, adv = jax.lax.scan(
            pas, init, (traj["rec"][..., s], traj["fini"], traj["joueur"] == s, traj["valeur"]), reverse=True
        )
        sorties.append(adv)
    adv = jnp.where(traj["joueur"] == 0, sorties[0], sorties[1])
    return adv, adv + traj["valeur"]


# ----------------------------------------------------------------------------- PPO
def perte_ppo(params, mb):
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
    perte_pol = -moy(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - CFG["clip"], 1 + CFG["clip"]) * adv))
    perte_val = 0.5 * moy((valeur - mb["ret"]) ** 2)
    entropie = moy(-jnp.where(mb["masque"], jnp.exp(logp_tous) * logp_tous, 0.0).sum(-1))
    total = perte_pol + CFG["coef_valeur"] * perte_val - CFG["coef_entropie"] * entropie
    return total, dict(perte_val=perte_val, entropie=entropie, kl=moy((ratio - 1) - jnp.log(ratio)))


def tailles(part):
    """Nombre de minibatchs et taille de l'échantillon (fixe) pour un agent qui joue `part` des coups."""
    n = T * G * part
    nmb = max(1, round(n / CFG["taille_mb"]))
    m = min(T * G, int(np.ceil(n * 1.08 / nmb)) * nmb)
    m = (m // nmb) * nmb
    return nmb, m


def faire_iteration(nb_apprenants, part, meme_reseau):
    nmb, m = tailles(part)
    tmb = m // nmb

    @jax.jit
    def iteration(apprenants, opts, snaps, sieges, etats, cle):
        banque = empiler(list(apprenants))
        if snaps is not None:
            banque = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), banque, snaps)
        cle, kr = jax.random.split(cle)
        etats, traj, boot = rollout(banque, sieges, etats, kr, meme_reseau)
        adv, ret = gae_par_siege(traj, boot)
        agent = sieges[BLOC_DE[None, :], traj["joueur"]]             # [T, G]
        plat = lambda x: x.reshape((T * G,) + x.shape[2:])
        donnees = {k: plat(traj[k]) for k in ("obs", "masque", "action", "logp")}
        donnees.update(adv=plat(adv), ret=plat(ret))
        agent = plat(agent)

        nouv_p, nouv_o, infos = [], [], []
        for n in range(nb_apprenants):
            masque = agent == n
            nb = masque.sum()
            idx = jnp.nonzero(masque, size=m, fill_value=0)[0]
            d = {k: v[idx] for k, v in donnees.items()}
            d["w"] = (jnp.arange(m) < nb).astype(jnp.float32)
            p, o = apprenants[n], opts[n]
            inf_n = []
            for _ in range(CFG["epoques"]):
                cle, kp = jax.random.split(cle)
                perm = jax.random.permutation(kp, m)
                for b in range(nmb):                                   # boucle déroulée (piège n° 1)
                    mb = {k: v[perm[b * tmb:(b + 1) * tmb]] for k, v in d.items()}
                    (_, inf), gr = jax.value_and_grad(perte_ppo, has_aux=True)(p, mb)
                    up, o = optimiseur.update(gr, o, p)
                    p = optax.apply_updates(p, up)
                    inf_n.append(inf)
            nouv_p.append(p)
            nouv_o.append(o)
            inf_n = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x)), *inf_n)
            inf_n["nb_trans"] = nb
            infos.append(inf_n)

        fini = traj["fini"]
        decis = (fini & (traj["rec"][..., 0] != 0)).sum()
        return tuple(nouv_p), tuple(nouv_o), etats, cle, dict(agents=infos, finies=fini.sum(), decisives=decis)

    return iteration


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
        modele = pgx.make_baseline_model("gardner_chess_v0")

        def f(cle, etats):
            logits, _ = modele(etats.observation)
            return jax.random.categorical(cle, masquer(logits, etats.legal_action_mask) / CFG["temperature_eval"])
        ANCRES["pgx"] = f
        print("modèle Pgx chargé", flush=True)
    except (Exception, SystemExit) as e:      # piège n° 5
        print("modèle Pgx indisponible :", repr(e)[:200], flush=True)


def match(pol0, pol1, cle, n):
    """pol0 joue le joueur 0 (couleur tirée au hasard par Pgx). Récompenses cumulées (piège n° 3)."""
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


_cache_match = {}


def match_ancre(params, nom, cle, n=CFG["parties_eval"]):
    if nom not in _cache_match:
        _cache_match[nom] = jax.jit(lambda p, c: match(pol_reseau(p), ANCRES[nom], c, n))
    return {k: float(v) for k, v in jax.device_get(_cache_match[nom](params, cle)).items()}


match_reseaux = jax.jit(lambda pa, pb, c: match(pol_reseau(pa), pol_reseau(pb), c, CFG["parties_eval"]))


# ----------------------------------------------------------------------------- conditions
def config_condition(cond):
    if cond == "A":
        return dict(nb_apprenants=1, part=1.0, meme_reseau=True, nb_snaps=0)
    if cond == "B":
        part = 1 - CFG["part_snaps"] / 2
        return dict(nb_apprenants=1, part=part, meme_reseau=False, nb_snaps=CFG["nb_snaps"])
    if cond == "C":
        n = CFG["taille_pop"]
        return dict(nb_apprenants=n, part=1.0 / n, meme_reseau=False, nb_snaps=0)
    if cond == "X":   # exploiteur contre une cible gelée (indice 1 de la banque)
        return dict(nb_apprenants=1, part=0.5, meme_reseau=False, nb_snaps=1)
    raise ValueError(cond)


def tirer_sieges(cond, rng, snaps_remplis):
    s = np.zeros((NB_BLOCS, 2), np.int32)
    if cond == "B":
        nb = int(round(NB_BLOCS * CFG["part_snaps"]))
        if snaps_remplis > 0:
            for b in range(NB_BLOCS - nb, NB_BLOCS):
                s[b, rng.integers(2)] = 1 + rng.integers(snaps_remplis)   # siège au hasard
    elif cond == "C":
        n = CFG["taille_pop"]
        for gr in range(NB_BLOCS // n):
            while True:                                                   # dérangement aléatoire
                sig = rng.permutation(n)
                if (sig != np.arange(n)).all():
                    break
            for i in range(n):
                s[gr * n + i] = (i, sig[i])
    elif cond == "X":
        s[:, 1] = 1
    return s


def entrainer(cond, budget, dossier, graine=0, cible=None, journal_eval=True, sauvegardes=()):
    os.makedirs(dossier, exist_ok=True)
    cc = config_condition(cond)
    iteration = faire_iteration(cc["nb_apprenants"], cc["part"], cc["meme_reseau"])
    rng = np.random.default_rng(graine)
    cle = jax.random.PRNGKey(graine)
    cle, ke = jax.random.split(cle)
    etats = init_lot(jax.random.split(ke, G))
    apprenants = []
    for _ in range(cc["nb_apprenants"]):
        cle, k = jax.random.split(cle)
        apprenants.append(reseau.init(k, etats.observation[:1]))
    apprenants = tuple(apprenants)
    opts = tuple(optimiseur.init(p) for p in apprenants)
    snaps = None
    if cc["nb_snaps"]:
        base = cible if cible is not None else apprenants[0]
        snaps = empiler([base] * cc["nb_snaps"])
    snaps_remplis, prochain_snap = (1 if cond == "X" else 0), CFG["snap_tous_les"]

    f_journal = open(os.path.join(dossier, "journal.jsonl"), "w")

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
            print(f"[{cond} {minutes:5.1f} min | {coups / 1e6:5.2f} M] agent {n} : "
                  f"aléatoire {ligne['aleatoire']['score']:.0%}  glouton {ligne['glouton']['score']:.0%}", flush=True)

    coups, it, debut = 0, 0, time.perf_counter()
    temps_eval = 0.0
    if journal_eval:
        evaluer(0, 0.0)
    prochaine_eval = CFG["eval_tous_les"]
    while coups < budget:
        sieges = jnp.asarray(tirer_sieges(cond, rng, snaps_remplis))
        apprenants, opts, etats, cle, infos = iteration(apprenants, opts, snaps, sieges, etats, cle)
        it += 1
        coups += G * T
        infos = jax.device_get(infos)
        minutes = (time.perf_counter() - debut) / 60
        ecrire(dict(type="iter", it=it, coups=coups, minutes=minutes, finies=int(infos["finies"]),
                    decisives=int(infos["decisives"]),
                    agents=[{k: float(v) for k, v in a.items()} for a in infos["agents"]]))
        if it == 1:
            print(f"[{cond}] compilation + 1re itération : {minutes * 60:.1f} s", flush=True)
        for sv in sauvegardes:                       # points intermédiaires (ex. 12 M dans un run de 24 M)
            if coups - G * T < sv <= coups:
                with open(os.path.join(dossier, f"final_{sv / 1e6:g}M.pkl"), "wb") as f:
                    pickle.dump([jax.device_get(p) for p in apprenants], f)
        if cond == "B" and coups >= prochain_snap:
            slot = (snaps_remplis % CFG["nb_snaps"]) if snaps_remplis < CFG["nb_snaps"] else rng.integers(CFG["nb_snaps"])
            snaps = jax.tree_util.tree_map(lambda s, a: s.at[slot].set(a), snaps, apprenants[0])
            snaps_remplis = min(snaps_remplis + 1, CFG["nb_snaps"])
            prochain_snap += CFG["snap_tous_les"]
        if journal_eval and coups >= prochaine_eval:
            t0 = time.perf_counter()
            a = infos["agents"]
            print(f"   it {it} | entropie {np.mean([x['entropie'] for x in a]):.2f} | "
                  f"KL {np.mean([x['kl'] for x in a]):.4f} | débit {coups / (minutes * 60 - temps_eval):,.0f} coups/s",
                  flush=True)
            evaluer(coups, minutes)
            temps_eval += time.perf_counter() - t0
            prochaine_eval += CFG["eval_tous_les"]
    if journal_eval:
        evaluer(coups, (time.perf_counter() - debut) / 60)
    with open(os.path.join(dossier, "final.pkl"), "wb") as f:
        pickle.dump([jax.device_get(p) for p in apprenants], f)
    f_journal.close()
    return apprenants


# ----------------------------------------------------------------------------- commandes
def cmd_bench(args):
    cc = config_condition(args.cond)
    iteration = faire_iteration(cc["nb_apprenants"], cc["part"], cc["meme_reseau"])
    cle = jax.random.PRNGKey(0)
    etats = init_lot(jax.random.split(cle, G))
    app = tuple(reseau.init(jax.random.PRNGKey(i), etats.observation[:1]) for i in range(cc["nb_apprenants"]))
    opts = tuple(optimiseur.init(p) for p in app)
    snaps = empiler([app[0]] * cc["nb_snaps"]) if cc["nb_snaps"] else None
    rng = np.random.default_rng(0)
    for i in range(args.iters):
        t = time.perf_counter()
        app, opts, etats, cle, infos = iteration(app, opts, snaps, jnp.asarray(tirer_sieges(args.cond, rng, 1)), etats, cle)
        jax.block_until_ready(app)
        dt = time.perf_counter() - t
        print(f"{args.cond} it {i}: {dt:.2f} s ({G * T / dt:,.0f} coups/s) nb_trans "
              f"{[int(a['nb_trans']) for a in infos['agents']]}", flush=True)


def charger(chemin):
    with open(chemin, "rb") as f:
        return pickle.load(f)


def cmd_eval(args):
    charger_pgx()
    agents = {}
    for d in args.runs:
        d, _, fic = d.partition(":")                 # « dossier:fichier.pkl » pour un point intermédiaire
        nom = os.path.basename(os.path.normpath(d)) + (fic.replace("final", "").replace(".pkl", "") if fic else "")
        ps = charger(os.path.join(d, fic or "final.pkl"))
        for i, p in enumerate(ps):
            agents[nom if len(ps) == 1 else f"{nom}{i + 1}"] = p
    cle = jax.random.PRNGKey(1234)
    res = dict(ancres={}, croise={})
    for nom, p in agents.items():
        res["ancres"][nom] = {}
        for a in ANCRES:
            cle, k = jax.random.split(cle)
            r = match_ancre(p, a, k, args.parties)
            res["ancres"][nom][a] = r
        print(nom, {a: f"{r['score']:.0%} (V{r['victoires']:.0%}/N{r['nulles']:.0%}/D{r['defaites']:.0%})"
                    for a, r in res["ancres"][nom].items()}, flush=True)
    noms = list(agents)
    for i, a in enumerate(noms):
        for b in noms[i + 1:]:
            cle, k = jax.random.split(cle)
            r = {k2: float(v) for k2, v in jax.device_get(match_reseaux(agents[a], agents[b], k)).items()}
            res["croise"][f"{a}|{b}"] = r
            print(f"{a} vs {b} : {r['score']:.0%} (V{r['victoires']:.0%}/N{r['nulles']:.0%}/D{r['defaites']:.0%})",
                  flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


def cmd_exploit(args):
    cible = charger(args.cible)[args.agent]
    app = entrainer("X", args.budget, args.out, graine=7, cible=jax.tree_util.tree_map(jnp.asarray, cible),
                    journal_eval=False)
    cle = jax.random.PRNGKey(99)
    r = {k: float(v) for k, v in jax.device_get(match_reseaux(app[0], cible, cle)).items()}
    print(f"exploiteur vs {args.cible}[{args.agent}] : {r['score']:.0%} "
          f"(V{r['victoires']:.0%}/N{r['nulles']:.0%}/D{r['defaites']:.0%})", flush=True)
    with open(os.path.join(args.out, "resultat.json"), "w") as f:
        json.dump(r, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("bench"); b.add_argument("--cond", default="A"); b.add_argument("--iters", type=int, default=3)
    t = sp.add_parser("train"); t.add_argument("--cond", required=True); t.add_argument("--budget", type=float, default=3e6)
    t.add_argument("--out", required=True); t.add_argument("--graine", type=int, default=0)
    t.add_argument("--sauvegardes", type=float, nargs="*", default=[])
    e = sp.add_parser("eval"); e.add_argument("--runs", nargs="+", required=True); e.add_argument("--out", required=True)
    e.add_argument("--parties", type=int, default=256)
    x = sp.add_parser("exploit"); x.add_argument("--cible", required=True); x.add_argument("--agent", type=int, default=0)
    x.add_argument("--budget", type=float, default=6e5); x.add_argument("--out", required=True)
    args = ap.parse_args()
    {"bench": cmd_bench, "train": lambda a: entrainer(a.cond, a.budget, a.out, a.graine, sauvegardes=a.sauvegardes),
     "eval": cmd_eval, "exploit": cmd_exploit}[args.cmd](args)
