"""Place les agents A2C sur l'échelle Elo du tournoi principal (4_tournoi_elo/resultats/elo.json), sans le rejouer.

Le tournoi principal (266 joueurs, 10 GPU sur Modal) est trop cher à refaire. On garde donc ses classements tels quels et
on ajoute seulement les joueurs A2C :
  - références, Elo fixé à leur valeur de elo.json : les 16 agents PPO publiés (7_jouer/agents/, de 279 à 607 Elo),
    aléatoire (0) et glouton (232) ; Pgx et minimax2 sont laissés de côté (trop forts pour A2C : peu d'information) ;
  - joueurs libres : chaque run A2C à 1, 2, 4 et 8 M (représentant du run, comme dans le tournoi principal).
Même protocole de jeu : température 0,5, couleur tirée par Pgx, nulle = ½.

Phase 1 : chaque A2C contre chaque référence (PHASE1_REF parties) et contre chaque autre A2C (PHASE1_AA parties).
Phase 2 : des parties en plus réparties au prorata de p(1 − p) sur les paires qui touchent un A2C (comme le tournoi
principal). Classement : maximum de vraisemblance Bradley-Terry avec les références fixées, IC 95 % par bootstrap
paramétrique sur les paires.

    PYTHONPATH=. python 8_a2c/tournoi_a2c.py --runs <dossier des runs A2C> --out 8_a2c/resultats/elo_a2c.json

Si --out existe déjà, ses parties sont reprises (par nom de joueur) : on peut ajouter des runs sans rejouer les anciens.
"""
import argparse
import glob
import json
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from outils import ligue as L
from outils.agents import catalogue, parametres
from outils.chemins import ELO
from outils.matchs import parties

UNITE = 8                                    # parties par « unité » (une entrée d'un lot vmappé)
POINTS = [("pt_1M", "1M"), ("pt_2M", "2M"), ("pt_4M", "4M"), ("", "8M")]
BASES = ["aleatoire", "glouton"]


def joueurs_a2c(racine):
    res = []
    for d in sorted(glob.glob(os.path.join(racine, "*_A2C*_b8M_s*_gpu"))):
        base = os.path.basename(d).replace("_b8M", "").replace("_gpu", "")
        for sous, etiquette in POINTS:
            dd = os.path.join(d, sous) if sous else d
            if os.path.exists(os.path.join(dd, "final.pkl")) and os.path.exists(os.path.join(dd, "resume.json")):
                rep = json.load(open(os.path.join(dd, "resume.json"))).get("representant", 0)
                res.append((f"{base}@{etiquette}", L.charger(os.path.join(dd, "final.pkl"))[rep]))
    return res


def references():
    e = json.loads(ELO.read_text())
    elo = dict(zip(e["noms"], e["elo"]))
    nets = [(nom, parametres(nom), elo[nom]) for nom in catalogue() if "@" in nom and nom in elo]
    return nets, [(b, elo[b]) for b in BASES]


# ----------------------------------------------------------------------------- jeu
def moteur(params):
    """params : liste de réseaux (indices 0..N-1). jouer(type, [(i, j)]) -> [(i, j, V, N, D)], 8 parties par entrée,
    type = 'nn' (deux réseaux) ou le nom d'une base (j est alors ignoré)."""
    P = L.empiler([jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p) for p in params])

    def compte(r):
        return jnp.stack([(r > 0).sum(), (r == 0).sum(), (r < 0).sum()])

    f_nn = jax.jit(jax.vmap(lambda a, b, c: compte(parties(L.pol_reseau(a), L.pol_reseau(b), c, UNITE))))
    f_nb = {b: jax.jit(jax.vmap(lambda a, c, b=b: compte(parties(L.pol_reseau(a), L.ANCRES[b], c, UNITE))))
            for b in BASES}
    cle = [jax.random.PRNGKey(2026)]

    def cles(k):
        cle[0], s = jax.random.split(cle[0])
        return jax.random.split(s, k)

    def jouer(t, entrees, lot=64):
        sortie = []
        for s in range(0, len(entrees), lot):
            e = entrees[s:s + lot]
            pad = lot - len(e)                                  # taille de lot fixe : une seule compilation
            e2 = e + [e[-1]] * pad
            ia = jnp.array([i for i, _ in e2])
            if t == "nn":
                r = f_nn(L.prendre(P, ia), L.prendre(P, jnp.array([j for _, j in e2])), cles(lot))
            else:
                r = f_nb[t](L.prendre(P, ia), cles(lot))
            r = np.asarray(jax.device_get(r))[:len(e)]
            sortie += [(i, j, *map(int, x)) for (i, j), x in zip(e, r)]
            print(f"   {t} : {min(s + lot, len(entrees))}/{len(entrees)} unités", flush=True)
        return sortie
    return jouer


# ----------------------------------------------------------------------------- classement
def ajuster(res, M, fixes, iters=200):
    """Bradley-Terry (nulle = ½), Elo des indices de `fixes` (dict indice -> Elo) imposés ; Newton par coordonnées."""
    S = np.zeros((M, M)); n = np.zeros((M, M))
    for i, j, v, nu, d in res:
        S[i, j] += v + nu / 2; S[j, i] += d + nu / 2
        n[i, j] += v + nu + d; n[j, i] += v + nu + d
    S += 0.05 * (n > 0); n += 0.1 * (n > 0)                    # a priori faible : pas d'Elo infini
    k = np.log(10) / 400
    R = np.zeros(M)
    for i, r in fixes.items():
        R[i] = r
    libres = [i for i in range(M) if i not in fixes]
    for _ in range(iters):
        p = 1 / (1 + 10 ** (-(R[:, None] - R[None, :]) / 400))
        g = k * (S - n * p).sum(1)
        h = k * k * (n * p * (1 - p)).sum(1) + 1e-9
        pas = np.zeros(M)
        pas[libres] = np.clip(g[libres] / h[libres], -200, 200)
        R += pas
        if np.abs(pas).max() < 1e-4:
            break
    return R


def bootstrap(res, M, fixes, B=200, graine=0):
    rng = np.random.default_rng(graine)
    tab = np.array([r[2:] for r in res], float)
    tot = tab.sum(1)
    T = []
    for _ in range(B):
        nouv = [(r[0], r[1], *rng.multinomial(int(t), f / t)) for r, f, t in zip(res, tab, tot)]
        T.append(ajuster(nouv, M, fixes, iters=100))
    T = np.array(T)
    return np.percentile(T, 2.5, 0), np.percentile(T, 97.5, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase1_ref", type=int, default=16, help="parties A2C contre chaque référence (multiple de 8)")
    ap.add_argument("--phase1_aa", type=int, default=8, help="parties entre deux A2C (multiple de 8)")
    ap.add_argument("--phase2", type=int, default=0, help="parties en plus, au prorata de p(1-p) (0 = 16 par A2C)")
    a = ap.parse_args()

    a2c = joueurs_a2c(a.runs)
    nets_ref, bases = references()
    noms = [n for n, _ in a2c] + [n for n, _, _ in nets_ref] + [b for b, _ in bases]
    NA, NR = len(a2c), len(nets_ref)
    fixes = {NA + k: r for k, (_, _, r) in enumerate(nets_ref)}
    fixes.update({NA + NR + k: r for k, (_, r) in enumerate(bases)})
    print(f"{NA} joueurs A2C, {NR} agents PPO de référence, bases {BASES}", flush=True)
    jouer = moteur([p for _, p in a2c] + [p for _, p, _ in nets_ref])
    idx_base = {b: NA + NR + k for k, b in enumerate(BASES)}

    def jouer_paires(paires):
        """paires : [(i, j, unités)] -> résultats (bases : j est l'indice de la base)."""
        nn, nb = [], {b: [] for b in BASES}
        for i, j, u in paires:
            if j in idx_base.values():
                nb[noms[j]] += [(i, j)] * u
            elif i in idx_base.values():
                nb[noms[i]] += [(j, i)] * u
            else:
                nn += [(i, j)] * u
        res = jouer("nn", nn) if nn else []
        for b, l in nb.items():
            if l:
                res += jouer(b, l)
        return res

    t0 = time.time()
    res, deja = [], {}
    if os.path.exists(a.out):                                   # reprise : parties déjà jouées, par nom de joueur
        anc = json.load(open(a.out))
        for i, j, *x in anc["resultats"]:
            ni, nj = anc["noms"][i], anc["noms"][j]
            if ni in noms and nj in noms:
                ii, jj = noms.index(ni), noms.index(nj)
                res.append((ii, jj, *x))
                cle_ = (min(ii, jj), max(ii, jj))
                deja[cle_] = deja.get(cle_, 0) + sum(x) // UNITE
        print(f"reprise : {sum(sum(r[2:]) for r in res)} parties de {a.out}", flush=True)
    p1 = [(i, j, a.phase1_ref // UNITE) for i in range(NA) for j in range(NA, len(noms))]
    p1 += [(i, j, a.phase1_aa // UNITE) for i in range(NA) for j in range(i + 1, NA)]
    p1 = [(i, j, u - deja.get((i, j), 0)) for i, j, u in p1 if u > deja.get((i, j), 0)]
    nouveaux = {i for i, _, _ in p1} | {j for _, j, _ in p1 if j < NA}
    res += jouer_paires(p1)
    print(f"phase 1 : {sum(sum(r[2:]) for r in res)} parties en {(time.time() - t0) / 60:.1f} min", flush=True)
    R = ajuster(res, len(noms), fixes)
    rng = np.random.default_rng(1)
    extra = a.phase2 or 16 * len(nouveaux)
    p = 1 / (1 + 10 ** (-(R[:, None] - R[None, :]) / 400))
    w = p * (1 - p)
    iu = np.triu_indices(len(noms), 1)
    garde = np.isin(iu[0], list(nouveaux)) | np.isin(iu[1], list(nouveaux))   # paires qui touchent un nouvel A2C
    w = np.where(garde, w[iu], 0.0)
    u = extra / UNITE * w / max(w.sum(), 1e-12)
    k = np.floor(u + rng.random(u.shape)).astype(int)
    res += jouer_paires([(int(i), int(j), int(n)) for i, j, n in zip(iu[0], iu[1], k) if n > 0])
    print(f"phase 2 : {sum(sum(r[2:]) for r in res)} parties au total, {(time.time() - t0) / 60:.1f} min", flush=True)
    R = ajuster(res, len(noms), fixes)
    bas, haut = bootstrap(res, len(noms), fixes)
    nparties = np.zeros(len(noms))
    for i, j, *x in res:
        nparties[i] += sum(x); nparties[j] += sum(x)
    sortie = dict(noms=noms, elo=R.tolist(), bas=bas.tolist(), haut=haut.tolist(), parties=nparties.tolist(),
                  fixes=sorted(fixes), resultats=res, reference=str(ELO.relative_to(ELO.parents[2])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(sortie, open(a.out, "w"))
    for n_, r, b, h in sorted(zip(noms[:NA], R[:NA], bas[:NA], haut[:NA]), key=lambda x: -x[1]):
        print(f"{n_:26s} {r:6.0f}  [{b:5.0f}, {h:5.0f}]")


if __name__ == "__main__":
    main()
