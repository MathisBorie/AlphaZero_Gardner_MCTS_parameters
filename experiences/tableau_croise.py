"""Tableaux croisés du tournoi Elo : score de la ligne contre la colonne (victoire = 1, nul = ½).

    python3 tableau_croise.py runs_kaggle/tournoi --fig kaggle/rapport/fig

Produit :
  - croise_complet.csv / croise_parties.csv : matrice 165 × 165 (score, nombre de parties) ;
  - croise_complet.png : la grande matrice, joueurs triés par Elo ;
  - croise_versions.png / croise_versions.csv : agrégé par version × budget (+ baselines), valeurs écrites.
"""
import argparse
import json
import pathlib

import numpy as np

VERSIONS = ["A", "B", "C", "C_STAB", "PRINC", "PRINCN", "PRINC2", "PRINC_SP", "PRINC_AIDES"]   # réduit aux présentes au chargement
BUDGETS = ["1M", "2M", "4M", "8M"]
BASES = ["aleatoire", "glouton", "minimax2", "pgx", "pgx_mcts8"]
NOM_BASE = dict(aleatoire="Aléatoire", glouton="Glouton 1", minimax2="Minimax 2", pgx="Pgx seul", pgx_mcts8="Pgx + MCTS 8")


def matrices(resultats, M):
    S, n = np.zeros((M, M)), np.zeros((M, M))
    for i, j, v, nu, d in resultats:
        S[i, j] += v + nu / 2; S[j, i] += d + nu / 2
        n[i, j] += v + nu + d; n[j, i] += v + nu + d
    return S, n


def groupe(nom):
    return nom.split("_s")[0] + "@" + nom.split("@")[1] if "@" in nom else nom


def colormap():
    from matplotlib.colors import LinearSegmentedColormap
    # divergent : rouge (la ligne perd) — gris neutre à 50 % — bleu (la ligne gagne)
    return LinearSegmentedColormap.from_list("score", ["#b2182b", "#e8a48f", "#ececec", "#8fb5de", "#1f5aa6"])


def main(a):
    d = pathlib.Path(a.dossier)
    r = json.loads((d / "resultats.json").read_text())
    e = json.loads((d / "elo.json").read_text())
    noms, M = r["noms"], len(r["noms"])
    elo = dict(zip(e["noms"], e["elo"]))
    VERSIONS[:] = [v for v in VERSIONS if any(n.startswith(v + "_s") for n in noms)]
    S, n = matrices(r["resultats"], M)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = S / n
    ordre = sorted(range(M), key=lambda k: -elo[noms[k]])
    # --- CSV complets
    for f, X, fmt in (("croise_complet.csv", P, "{:.3f}"), ("croise_parties.csv", n, "{:.0f}")):
        lignes = ["ligne\\colonne," + ",".join(noms[k] for k in ordre)]
        for i in ordre:
            lignes.append(noms[i] + "," + ",".join("" if np.isnan(X[i, j]) or i == j else fmt.format(X[i, j]) for j in ordre))
        (d / f).write_text("\n".join(lignes))
    # --- agrégé version × budget
    grp = [f"{v}@{b}" for v in VERSIONS for b in BUDGETS] + BASES
    gi = {g: k for k, g in enumerate(grp)}
    G, Gs = len(grp), np.zeros((len(grp), len(grp)))
    Gn = np.zeros_like(Gs)
    for i in range(M):
        for j in range(M):
            if i != j and n[i, j] > 0:
                Gs[gi[groupe(noms[i])], gi[groupe(noms[j])]] += S[i, j]
                Gn[gi[groupe(noms[i])], gi[groupe(noms[j])]] += n[i, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        GP = Gs / Gn
    etiq = [NOM_BASE.get(g, g) for g in grp]
    lignes = ["ligne\\colonne," + ",".join(etiq)]
    for k in range(G):
        lignes.append(etiq[k] + "," + ",".join("" if np.isnan(GP[k, j]) else f"{GP[k, j]:.3f}" for j in range(G)))
    (d / "croise_versions.csv").write_text("\n".join(lignes))
    print("csv :", d / "croise_complet.csv", d / "croise_parties.csv", d / "croise_versions.csv")
    if not a.fig:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_d = pathlib.Path(a.fig); fig_d.mkdir(parents=True, exist_ok=True)
    cm = colormap(); cm.set_bad("#ffffff")
    # 1) grande matrice 165 × 165, triée par Elo
    Q = P[np.ix_(ordre, ordre)]
    fig, ax = plt.subplots(figsize=(22, 21))
    im = ax.imshow(Q, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    lab = [NOM_BASE.get(noms[k], noms[k]).replace("@", " @") for k in ordre]
    ax.set_xticks(range(M), lab, rotation=90, fontsize=5.2); ax.set_yticks(range(M), lab, fontsize=5.2)
    for k, idx in enumerate(ordre):
        if noms[idx] in BASES:
            for t in (ax.get_xticklabels()[k], ax.get_yticklabels()[k]):
                t.set_color("#b2182b"); t.set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("score de la ligne contre la colonne")
    ax.set_title(f"Tableau croisé complet — {M} joueurs triés par Elo (meilleur en haut à gauche), "
                 f"{int(n.sum() / 2)} parties ; baselines en rouge", fontsize=13)
    fig.tight_layout(); fig.savefig(fig_d / "croise_complet.png", dpi=130); plt.close(fig)
    # 2) agrégé version × budget, valeurs écrites
    fig, ax = plt.subplots(figsize=(19, 17))
    ax.imshow(GP, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    for i in range(G):
        for j in range(G):
            if not np.isnan(GP[i, j]):
                ax.text(j, i, f"{100 * GP[i, j]:.0f}", ha="center", va="center", fontsize=6.3,
                        color="white" if abs(GP[i, j] - .5) > .33 else "#222")
    ax.set_xticks(range(G), etiq, rotation=90, fontsize=8); ax.set_yticks(range(G), etiq, fontsize=8)
    for k in range(4, len(VERSIONS) * 4, 4):                     # séparateurs entre versions
        ax.axhline(k - .5, color="#333", lw=.8); ax.axvline(k - .5, color="#333", lw=.8)
    ax.axhline(len(VERSIONS) * 4 - .5, color="#333", lw=2); ax.axvline(len(VERSIONS) * 4 - .5, color="#333", lw=2)
    ax.set_title("Score (%) de la ligne contre la colonne — versions × budget (5 graines regroupées) et baselines", fontsize=13)
    fig.tight_layout(); fig.savefig(fig_d / "croise_versions.png", dpi=140); plt.close(fig)
    print("figures :", fig_d / "croise_complet.png", fig_d / "croise_versions.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dossier"); ap.add_argument("--fig")
    main(ap.parse_args())
