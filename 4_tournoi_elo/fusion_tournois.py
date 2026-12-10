"""Une seule échelle Elo : fusion des deux tournois (sans recalcul de parties).

Les deux tournois partagent un tronc commun : resultats_sans_az.json (185 joueurs, 266 584 parties) est le début exact
de resultats.json (+ 81 joueurs : réseaux + MCTS, Pgx + MCTS 32) ET de resultats_avec_az.json (+ 109 joueurs :
runs AlphaZero, réseaux + MCTS 8). Les parties ajoutées par chaque branche sont disjointes : on les réunit et on
réajuste un seul Bradley-Terry (même a priori, même référence aléatoire = 0, même bootstrap paramétrique).

Remarque : « X@8M+MCTS8 » (branche AlphaZero, recherche de 8 simulations sur 16 coups candidats, défaut de mctx) et
« X@8M+M8x8 » (branche MCTS, 8 simulations sur 8 candidats) restent deux joueurs distincts.

Après T5 (graines 5 à 14 de A et B, ajoutées par tournoi_complement au tournoi de resultats.json) : le fichier
rapatrié resultats_t5.json commence par toutes les parties de resultats.json ; ses parties en plus sont ajoutées de
la même façon (troisième branche).

Variante sans accès au volume d'origine (runs T1 lancés sur un autre compte Modal) : un tournoi neuf entre les
nouveaux réseaux et les 6 références (resultats_perso.json, rapatrié de l'autre volume). Les références sont des
programmes fixes, identiques d'un compte à l'autre : elles relient les deux ensembles de parties dans un seul
ajustement. Seules les références peuvent être communes ; tout autre nom en double est refusé.

    python 4_tournoi_elo/fusion_tournois.py            # écrit resultats/elo_fusion.json (échelle de référence)
    python 4_tournoi_elo/fusion_tournois.py --t5       # + parties de T5 -> resultats/elo_fusion_t5.json

Sans --t5, les parties de T5 ne sont pas lues : l'échelle de référence du rapport (375 joueurs) ne bouge pas. Avec
--t5, l'ajustement contient aussi les graines 5 à 14 de A et B ; il sert à comparer B et A sur 15 graines.
"""
import json
import time

import numpy as np

from outils.chemins import TOURNOI
from outils.elo import agreger, bradley_terry

R = TOURNOI / "resultats"
T5 = False
BASES = ("aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8", "pgx_mcts32")


def nommer(f):
    d = json.loads((R / f).read_text())
    n = d["noms"]
    return n, [(n[i], n[j], v, nu, dd) for i, j, v, nu, dd in d["resultats"]]


def bootstrap_vectorise(res, M, ref, B=200, graine=0):
    """Même bootstrap paramétrique que outils.elo.bootstrap (tirage multinomial de chaque enregistrement selon ses
    fréquences observées), vectorisé pour tenir en quelques minutes sur ~95 000 enregistrements."""
    rng = np.random.default_rng(graine)
    tab = np.array([r[2:] for r in res], dtype=float)
    tot = tab.sum(1)
    ok = tot > 0
    I = np.array([r[0] for r in res])[ok]
    J = np.array([r[1] for r in res])[ok]
    tab, tot = tab[ok], tot[ok].astype(np.int64)
    p = tab / tot[:, None]
    T = []
    for _ in range(B):
        x = rng.multinomial(tot, p)
        S = np.zeros((M, M)); n = np.zeros((M, M))
        np.add.at(S, (I, J), x[:, 0] + x[:, 1] / 2)
        np.add.at(S, (J, I), x[:, 2] + x[:, 1] / 2)
        np.add.at(n, (I, J), tot)
        np.add.at(n, (J, I), tot)
        T.append(bradley_terry(S, n, ref, iters=800))
    T = np.array(T)
    return np.percentile(T, 2.5, axis=0), np.percentile(T, 97.5, axis=0)


def main():
    n0, tronc = nommer("resultats_sans_az.json")
    n1, mcts = nommer("resultats.json")
    n2, az = nommer("resultats_avec_az.json")
    assert mcts[:len(tronc)] == tronc and az[:len(tronc)] == tronc, "le tronc commun n'est pas un préfixe"
    assert set(n1) & set(n2) == set(n0)
    noms = n1 + [x for x in n2 if x not in set(n1)]
    t5 = []
    if T5 and (R / "resultats_t5.json").exists():                    # troisième branche : complément T5
        n3, t5 = nommer("resultats_t5.json")
        assert t5[:len(mcts)] == mcts, "resultats_t5.json ne prolonge pas resultats.json"
        t5 = t5[len(mcts):]
        noms += [x for x in n3 if x not in set(noms)]
        print(f"complément T5 : {len(t5)} enregistrements, {len(set(n3) - set(n1))} nouveaux joueurs")
    perso = []
    if T5 and (R / "resultats_perso.json").exists():                 # tournoi neuf sur un autre volume (voir en tête)
        n4, perso = nommer("resultats_perso.json")
        communs = set(n4) & set(noms)
        assert communs <= set(BASES), f"joueurs en double hors références : {sorted(communs - set(BASES))}"
        noms += [x for x in n4 if x not in set(noms)]
        print(f"tournoi perso : {len(perso)} enregistrements, {len(set(n4) - communs)} nouveaux joueurs, "
              f"reliés par {sorted(communs)}")
    idx = {x: k for k, x in enumerate(noms)}
    tout = tronc + mcts[len(tronc):] + az[len(tronc):] + t5 + perso
    res = [(idx[a], idx[b], v, nu, d) for a, b, v, nu, d in tout]
    M, ref = len(noms), idx["aleatoire"]
    S, n = agreger(res, M)
    Rf = bradley_terry(S, n, ref)
    t = time.time()
    lo, hi = bootstrap_vectorise(res, M, ref)
    print(f"{M} joueurs, {int(n.sum() / 2)} parties, bootstrap {time.time() - t:.0f} s")
    (R / ("elo_fusion_t5.json" if T5 else "elo_fusion.json")).write_text(json.dumps(dict(
        noms=noms, elo=Rf.tolist(), bas=lo.tolist(), haut=hi.tolist(), parties=n.sum(1).tolist(),
        phase="fusion resultats.json + resultats_avec_az.json (tronc commun resultats_sans_az.json)" + (" + resultats_t5.json" if t5 else "") + (" + resultats_perso.json" if perso else ""))))
    # comparaison des trois échelles pour les joueurs communs
    e1 = dict(zip(*[json.loads((R / "elo.json").read_text())[k] for k in ("noms", "elo")]))
    e2 = dict(zip(*[json.loads((R / "elo_avec_az.json").read_text())[k] for k in ("noms", "elo")]))
    print(f"{'joueur':12s} {'tournoi 1':>9s} {'tournoi 2':>9s} {'fusion':>7s}")
    for b in ["glouton", "minimax2", "pgx", "pgx_mcts8", "pgx_mcts32"]:
        print(f"{b:12s} {e1.get(b, float('nan')):9.0f} {e2.get(b, float('nan')):9.0f} {Rf[idx[b]]:7.0f}")
    communs = [x for x in n0 if "@" in x]
    d1 = np.array([Rf[idx[x]] - e1[x] for x in communs])
    d2 = np.array([Rf[idx[x]] - e2[x] for x in communs])
    print(f"180 réseaux communs : fusion - tournoi 1 = {d1.mean():+.1f} (é.-t. {d1.std():.1f}), "
          f"fusion - tournoi 2 = {d2.mean():+.1f} (é.-t. {d2.std():.1f})")


if __name__ == "__main__":
    import sys
    T5 = "--t5" in sys.argv
    main()
