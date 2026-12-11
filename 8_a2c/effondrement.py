"""Pourquoi A2C échoue : effondrement de la politique, à partir des journaux d'entraînement et des réseaux.

    PYTHONPATH=. python3 8_a2c/effondrement.py --runs <runs A2C avec poids> --elo 8_a2c/resultats/elo_final.json \
        --md 8_a2c/effondrement.md --fig 8_a2c/fig

1. Dynamique (journaux, chaque itération = 16 384 demi-coups) : entropie, KL entre la politique qui a joué et la
   politique mise à jour, perte de la valeur, durée moyenne des parties et part des parties décisives.
2. Réseaux : sur 2 048 positions tirées de parties aléatoires, probabilité du coup favori max π(a|s) et entropie
   (température 1, celle de l'entraînement), à 1, 2, 4, 8 M.
3. Après l'effondrement : variation des poids entre points de contrôle, diversité de 256 parties en self-play.
"""
import argparse
import glob
import json
import os
import pickle
import re

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from outils.agents import catalogue, parametres
from outils.chemins import VERSIONS_GPU
from outils.jeu import init_lot, masquer, reinit_si_fini, step_lot
from outils.reseau import ActeurCritique
from outils.jeu import NB_ACTIONS

VERSIONS = ["A", "B", "C_STAB", "PRINC_SP"]
GROUPES = [("PPO", "#2a62b8"), ("A2C", "#c0392b"), ("A2C entropie 0,05", "#e08e0b")]
G, T = 512, 32
reseau = ActeurCritique(32, 2, NB_ACTIONS)


def groupe(nom):
    return "A2C entropie 0,05" if "_A2C_ENT_" in nom else ("A2C" if "_A2C_" in nom else "PPO")


def journaux(runs):
    res = []
    dossiers = sorted(glob.glob(os.path.join(runs, "*_A2C*_b8M_s*_gpu")))
    dossiers += [d for v in VERSIONS for d in sorted(glob.glob(str(VERSIONS_GPU / "resultats/modal" / f"{v}_b8M_s*_gpu")))]
    for d in dossiers:
        f = os.path.join(d, "journal.jsonl")
        if not os.path.exists(f):
            continue
        it = [json.loads(l) for l in open(f)]
        it = [x for x in it if x["type"] == "iter"]
        if len(it) < 480:
            continue
        a = np.array([[x["coups"], np.mean([y["entropie"] for y in x["agents"]]),
                       np.nanmean([y["kl"] if np.isfinite(y["kl"]) else np.nan for y in x["agents"]]),
                       np.mean([y["perte_val"] for y in x["agents"]]), x["finies"], x["decisives"]] for x in it])
        res.append((os.path.basename(d), a))
    return res


def positions(n=2048, graine=0):
    """n positions de parties aléatoires (après 0 à 40 demi-coups)."""
    cle = jax.random.PRNGKey(graine)
    cle, k = jax.random.split(cle)
    etats = init_lot(jax.random.split(k, n))
    prof = np.random.default_rng(graine).integers(0, 41, n)
    obs, masques = np.zeros((n,) + etats.observation.shape[1:], np.float32), np.zeros((n, NB_ACTIONS), bool)
    pris = np.zeros(n, bool)
    for t in range(41):
        sel = (prof == t) & ~np.asarray(etats.terminated | etats.truncated)
        obs[sel], masques[sel] = np.asarray(etats.observation)[sel], np.asarray(etats.legal_action_mask)[sel]
        pris |= sel
        cle, ka, kr = jax.random.split(cle, 3)
        a = jax.random.categorical(ka, jnp.where(etats.legal_action_mask, 0.0, -jnp.inf))
        etats = reinit_si_fini(step_lot(etats, a), kr)
    return jnp.asarray(obs[pris]), jnp.asarray(masques[pris])


@jax.jit
def stats_politique(p, obs, masques):
    logits, _ = reseau.apply(p, obs)
    lp = jax.nn.log_softmax(masquer(logits, masques))
    pr = jnp.exp(lp)
    return pr.max(-1), -jnp.where(masques, pr * lp, 0.0).sum(-1)


def selfplay_distincts(p, n=256, pas=120, graine=3):
    """Nombre de suites de coups distinctes parmi n parties en self-play à température 1 (pas demi-coups au plus)."""
    cle = jax.random.PRNGKey(graine)
    cle, k = jax.random.split(cle)
    etats = init_lot(jax.random.split(k, n))

    def un(c, _):
        e, cle = c
        cle, ka = jax.random.split(cle)
        logits, _ = reseau.apply(p, e.observation)
        a = jax.random.categorical(ka, masquer(logits, e.legal_action_mask))
        fini = e.terminated | e.truncated
        return (step_lot(e, a), cle), jnp.where(fini, -1, a)
    _, acts = jax.jit(lambda e, c: jax.lax.scan(un, (e, c), None, pas))(etats, cle)
    acts = np.asarray(acts).T
    return len({a.tobytes() for a in acts})


def charger_rep(d):
    r = json.load(open(os.path.join(d, "resume.json"))).get("representant", 0)
    p = pickle.load(open(os.path.join(d, "final.pkl"), "rb"))[r]
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p)


INTRO = """Figures : `fig/effondrement_dynamique.png` (journaux), `fig/effondrement_politique.png` (réseaux).

**Le mécanisme, en quatre temps** (chiffres dans les sections 1 à 4) :

1. **Des pas trop grands.** A2C et PPO utilisent les mêmes avantages GAE normalisés (variance 1 à chaque mini-lot) et le
   même Adam : la taille du gradient de politique ne dépend donc pas de la qualité du signal. PPO borne chaque mise à jour
   par l'écrêtage du ratio π/π_ancien dans [0,8 ; 1,2] : la KL entre la politique qui a joué et la politique mise à jour
   reste bornée pendant tout l'entraînement (médiane ≈ 0,02 par itération ; 0,01 à 0,1 selon la version). A2C n'a pas cette borne : juste avant l'effondrement, sa KL
   monte à 0,1–1,4 par itération (pic médian 0,63 avant 2 M, 20 fois PPO).
2. **Une boucle qui s'auto-renforce.** Chaque pas augmente la probabilité des coups joués qui ont eu un avantage positif.
   En self-play, les deux camps sont le même réseau : quand la politique se resserre, les parties se ressemblent, les
   mêmes coups reviennent avec le même signe d'avantage, et le pas suivant les renforce encore. L'entropie d'A2C passe de
   2,0 à 0,02 en 0,5 M demi-coups (≈ 30 itérations).
3. **Un état absorbant.** Pour une politique softmax, ∇ log π(a|s) = e_a − π(·|s) : quand le coup joué a π(a|s) ≈ 1
   (c'est toujours lui qui est tiré), ce gradient est nul. Le gradient du bonus d'entropie, −π (log π + H), s'annule lui
   aussi quand π devient un Dirac. Une fois déterministe, la politique ne reçoit donc plus aucune force qui la ramène :
   ni le terme de politique ni l'entropie ne peuvent la faire ressortir. Sur 13 runs sur 40, l'entropie et la KL sont
   exactement 0 sur les 50 dernières itérations.
4. **Plus d'exploration, plus de signal.** Une politique déterministe joue toujours la même partie : 1 partie distincte
   sur 256 en self-play à température 1 pour tous les A2C testés, contre 232 à 247 pour PPO. Le critique apprend cette
   partie par cœur, les avantages ne portent plus d'information, et l'agent ne voit jamais les positions où il est
   faible : l'exploiteur le bat à 100 %. Le niveau se fige là où l'effondrement l'a surpris (≈ 65 Elo, à peine plus que
   l'aléatoire).

**Pourquoi le bonus d'entropie 0,05 ne fait que retarder.** Le terme de politique garde une taille fixe (avantages
normalisés) alors que le gradient de l'entropie diminue à mesure que la politique se resserre (point 3). Un coefficient
plus grand tient plus longtemps (entropie ≈ 1,2 à 2 M), mais dès qu'une suite de grands pas fait passer la politique
sous un certain seuil, le terme d'entropie ne compense plus : effondrement médian vers 2,5 M, 19 runs sur 20.
**Pourquoi PPO n'a pas ce problème** : avec des pas bornés, la politique se resserre lentement (36 % des positions à
max π > 0,99 à 8 M, contre 99 % pour A2C), garde une entropie ≈ 0,4, continue d'explorer et continue de progresser.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--elo", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    L = ["# Pourquoi A2C échoue : la politique s'effondre", "", INTRO]

    # ------------------------------------------------------------------ 1. dynamique
    J = journaux(a.runs)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax = ax.ravel()
    titres = ["Entropie de la politique", "KL(politique qui a joué ‖ politique mise à jour), par itération",
              "Perte de la valeur (MSE / 2)", "Durée moyenne des parties (demi-coups, échelle log)"]
    courbes = {g: [] for g, _ in GROUPES}
    for nom, x in J:
        g = groupe(nom)
        c = dict(GROUPES)[g]
        duree = G * T / np.maximum(x[:, 4], 1)
        for k, y in enumerate((x[:, 1], x[:, 2], x[:, 3], duree)):
            ax[k].plot(x[:, 0] / 1e6, y, color=c, alpha=0.18, lw=0.7)
        courbes[g].append(x)
    for g, c in GROUPES:
        if not courbes[g]:
            continue
        n = min(len(x) for x in courbes[g])
        X = np.stack([x[:n] for x in courbes[g]])
        med = np.nanmedian(X, 0)
        duree = np.nanmedian(G * T / np.maximum(X[:, :, 4], 1), 0)
        for k, y in enumerate((med[:, 1], med[:, 2], med[:, 3], duree)):
            ax[k].plot(med[:, 0] / 1e6, y, color=c, lw=2, label=f"{g} (médiane, {len(courbes[g])} runs)")
    ax[1].set_yscale("log")
    ax[3].set_yscale("log")
    ax[1].set_ylim(1e-4, 5)
    for k in range(4):
        ax[k].set_title(titres[k], fontsize=10)
        ax[k].set_xlabel("demi-coups simulés (M)")
        ax[k].set_xlim(0, 8)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "effondrement_dynamique.png"), dpi=130)
    plt.close(fig)

    def a_coups(x, c):
        return x[np.argmin(np.abs(x[:, 0] - c))]

    L += ["## 1. Dynamique de l'entraînement (journaux)", "",
          "Médiane sur les runs (5 graines × 4 versions par groupe ; PPO : runs Modal).", "",
          "| Groupe | entropie 0,25 M | 0,5 M | 1 M | 2 M | 8 M | KL médiane 0–1 M | KL max 0–2 M | coups où l'entropie < 0,05 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g, _ in GROUPES:
        xs = courbes[g]
        if not xs:
            continue
        ent = lambda c: np.median([a_coups(x, c)[1] for x in xs])
        klm = np.nanmedian([np.nanmedian(x[x[:, 0] <= 1e6, 2]) for x in xs])
        klx = np.nanmedian([np.nanmax(x[x[:, 0] <= 2e6, 2]) for x in xs])
        seuil = [x[np.argmax(x[:, 1] < 0.05), 0] / 1e6 if (x[:, 1] < 0.05).any() else np.nan for x in xs]
        sv = [s for s in seuil if np.isfinite(s)]
        L.append(f"| {g} | {ent(2.5e5):.2f} | {ent(5e5):.2f} | {ent(1e6):.2f} | {ent(2e6):.2f} | {ent(8e6):.2f} | "
                 f"{klm:.3f} | {klx:.2f} | {len(sv)}/{len(xs)} runs, médiane {np.median(sv) if sv else float('nan'):.2f} M |")
    # après l'effondrement : les journaux A2C deviennent exactement nuls
    nuls = [(nom, x) for nom, x in J if groupe(nom) != "PPO"]
    fig_nuls = sum(1 for _, x in nuls if (x[-50:, 1] == 0).all() and (np.nan_to_num(x[-50:, 2]) == 0).all())
    fin_sp = [x[-50:] for nom, x in J if groupe(nom) != "PPO" and (nom.startswith("A_") or nom.startswith("B_"))]
    L += ["", f"Sur les 50 dernières itérations, l'entropie et la KL sont **exactement 0** pour {fig_nuls} runs A2C sur "
          f"{len(nuls)} : plus aucune mise à jour ne change la politique.", ""]

    # ------------------------------------------------------------------ 2. réseaux
    obs, masques = positions()
    L += ["## 2. La politique devient déterministe (mesure directe sur les réseaux)", "",
          f"{obs.shape[0]} positions tirées de parties aléatoires ; politique à température 1 (celle de l'entraînement), "
          "réseau représentant de chaque run.", "",
          "| Groupe | budget | n | max π moyen | positions où max π > 0,99 | entropie moyenne (nats) |", "|---|---|---|---|---|---|"]
    mesures = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "*_A2C*_b8M_s*_gpu"))):
        for sous, b in (("pt_1M", "1M"), ("pt_2M", "2M"), ("pt_4M", "4M"), ("", "8M")):
            dd = os.path.join(d, sous)
            if os.path.exists(os.path.join(dd, "final.pkl")):
                pm, h = stats_politique(charger_rep(dd), obs, masques)
                mesures.setdefault((groupe(os.path.basename(d)), b), []).append((np.asarray(pm), np.asarray(h)))
    for nom in catalogue():
        m = re.fullmatch(r"(.+)_s(\d)@(\d+M)", nom)
        if m and m[1] in VERSIONS + ["PRINC", "PRINCN", "PRINC2", "PRINC_AIDES", "C"]:
            p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), parametres(nom))
            pm, h = stats_politique(p, obs, masques)
            mesures.setdefault(("PPO", m[3]), []).append((np.asarray(pm), np.asarray(h)))
    for g, _ in GROUPES:
        for b in ("1M", "2M", "4M", "8M"):
            if (g, b) in mesures:
                M = mesures[(g, b)]
                pm = np.concatenate([x[0] for x in M]); h = np.concatenate([x[1] for x in M])
                L.append(f"| {g} | {b} | {len(M)} | {pm.mean():.3f} | {(pm > 0.99).mean():.0%} | {h.mean():.2f} |")
    L += ["", "PPO : agents publiés (`7_jouer/agents/`), surtout à 8 M (B_s2 seul à 1, 2, 4 M).", ""]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, 1, 41)
    for g, c in GROUPES:
        if (g, "8M") in mesures:
            pm = np.concatenate([x[0] for x in mesures[(g, "8M")]])
            ax[0].hist(pm, bins=bins, color=c, alpha=0.5, density=True, label=g)
        xs = [b for b in ("1M", "2M", "4M", "8M") if (g, b) in mesures]
        ax[1].plot(xs, [np.mean(np.concatenate([x[0] for x in mesures[(g, b)]]) > 0.99) for b in xs], "o-", color=c, label=g)
    ax[0].set_title("max π(a|s) à 8 M (2 048 positions × réseaux)", fontsize=10); ax[0].set_xlabel("probabilité du coup favori")
    ax[0].legend(fontsize=8)
    ax[1].set_title("Part des positions où max π > 0,99", fontsize=10); ax[1].set_xlabel("budget"); ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "effondrement_politique.png"), dpi=130); plt.close(fig)

    # ------------------------------------------------------------------ 3. après l'effondrement
    L += ["## 3. Après l'effondrement : plus de diversité, plus d'apprentissage", "",
          "| Run | ‖θ(8 M) − θ(4 M)‖ / ‖θ(4 M)‖ | parties distinctes sur 256 en self-play (T = 1) |", "|---|---|---|"]
    exemples = [d for d in sorted(glob.glob(os.path.join(a.runs, "*_A2C*_b8M_s*_gpu")))
                if re.search(r"/(A|B)_A2C(_ENT)?_b8M_s[01]_gpu$", d)]
    for d in exemples:
        p8, p4 = charger_rep(d), charger_rep(os.path.join(d, "pt_4M"))
        n8 = np.sqrt(sum(float(((x - y) ** 2).sum()) for x, y in zip(jax.tree_util.tree_leaves(p8), jax.tree_util.tree_leaves(p4))))
        n4 = np.sqrt(sum(float((y ** 2).sum()) for y in jax.tree_util.tree_leaves(p4)))
        L.append(f"| {os.path.basename(d).replace('_b8M', '').replace('_gpu', '')} | {n8 / n4:.4f} | {selfplay_distincts(p8)} |")
    for nom in ("A_s0@8M", "B_s2@8M"):
        p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), parametres(nom))
        L.append(f"| PPO {nom} | (poids intermédiaires non publiés) | {selfplay_distincts(p)} |")
    L += ["", "Poids en float16 pour les runs de la 3e campagne : un écart nul signifie moins de ~1e-3 en relatif.", ""]

    # ------------------------------------------------------------------ Elo (classement de référence)
    e = json.load(open(a.elo))
    f = dict(zip(e["noms"], e["elo"]))
    L += ["## 4. Conséquence sur le classement (" + os.path.basename(a.elo) + ")", "",
          "| Groupe | Elo moyen 1 M | 2 M | 4 M | 8 M |", "|---|---|---|---|---|"]
    for g, suf in (("PPO", ""), ("A2C", "_A2C"), ("A2C entropie 0,05", "_A2C_ENT")):
        cel = []
        for b in ("1M", "2M", "4M", "8M"):
            xs = [v for n, v in f.items() if re.fullmatch(rf"({'|'.join(VERSIONS)}){suf}_s\d@{b}", n)]
            cel.append(f"{np.mean(xs):.0f}")
        L.append(f"| {g} (A, B, C_STAB, PRINC_SP) | " + " | ".join(cel) + " |")
    L += ["", f"Références : aléatoire 0, glouton {f['glouton']:.0f}, Pgx seul {f['pgx']:.0f}.", ""]
    open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
