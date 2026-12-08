"""Exporte les agents de l'appli de jeu vers le site statique docs/ (GitHub Pages).

    python3 experiences/web/exporter.py [--pgx chemin/gardner_chess_v0.ckpt]

Lit experiences/jouer/agents/catalogue.json et écrit :
  - docs/poids/<agent>.bin : poids (float16 pour nos réseaux, float32 pour Pgx), tenseurs dans l'ordre de agents.json
  - docs/agents.json       : nom, Elo du tournoi (réseau seul et avec réflexion), architecture, liste des tenseurs
  - docs/js/zobrist.js     : tables Zobrist de pgx (pour détecter les répétitions exactement comme pgx)
Relancer après chaque mise à jour du catalogue.
"""
import argparse
import gzip
import json
import pathlib
import pickle

import numpy as np

ICI = pathlib.Path(__file__).resolve().parent
RACINE = ICI.parents[1]
DOCS = RACINE / "docs"
AGENTS = RACINE / "experiences" / "jouer" / "agents"
EPS_BN = 1e-5                                    # hk.BatchNorm, valeur par défaut


def tenseurs_ppo(p):
    """Paramètres flax de ActeurCritique -> [(nom, tableau)] dans l'ordre attendu par docs/js/reseau.js."""
    p = p["params"]
    t = [("entree.w", p["Conv_0"]["kernel"]), ("entree.b", p["Conv_0"]["bias"])]
    k = 0
    while f"BlocResiduel_{k}" in p:
        b = p[f"BlocResiduel_{k}"]
        t += [(f"bloc{k}.c1.w", b["Conv_0"]["kernel"]), (f"bloc{k}.c1.b", b["Conv_0"]["bias"]),
              (f"bloc{k}.c2.w", b["Conv_1"]["kernel"]), (f"bloc{k}.c2.b", b["Conv_1"]["bias"])]
        k += 1
    t += [("pol.conv.w", p["Conv_1"]["kernel"]), ("pol.conv.b", p["Conv_1"]["bias"]),
          ("pol.dense.w", p["Dense_0"]["kernel"]), ("pol.dense.b", p["Dense_0"]["bias"]),
          ("val.conv.w", p["Conv_2"]["kernel"]), ("val.conv.b", p["Conv_2"]["bias"]),
          ("val.d1.w", p["Dense_1"]["kernel"]), ("val.d1.b", p["Dense_1"]["bias"]),
          ("val.d2.w", p["Dense_2"]["kernel"]), ("val.d2.b", p["Dense_2"]["bias"])]
    return t, dict(arch="ppo", canaux=int(p["Conv_0"]["kernel"].shape[-1]), blocs=k)


def tenseurs_pgx(ckpt):
    """Modèle AlphaZero de Pgx (haiku, ResNet v2) ; BatchNorm d'évaluation figée en a·x + b."""
    d = pickle.load(open(ckpt, "rb"))
    P, S, args = d["params"], d["state"], d["args"]

    def bn(nom):
        scale, offset = np.ravel(P[nom]["scale"]), np.ravel(P[nom]["offset"])
        mean, var = np.ravel(S[nom + "/~/mean_ema"]["average"]), np.ravel(S[nom + "/~/var_ema"]["average"])
        a = scale / np.sqrt(var + EPS_BN)
        return a, offset - mean * a

    t = [("entree.w", P["az_net/conv2_d"]["w"]), ("entree.b", P["az_net/conv2_d"]["b"])]
    for k in range(args["num_layers"]):
        b = f"az_net/block_{k}/"
        a1, b1 = bn(b + "batch_norm")
        a2, b2 = bn(b + "batch_norm_1")
        t += [(f"bloc{k}.bn1.a", a1), (f"bloc{k}.bn1.b", b1),
              (f"bloc{k}.c1.w", P[b + "conv2_d"]["w"]), (f"bloc{k}.c1.b", P[b + "conv2_d"]["b"]),
              (f"bloc{k}.bn2.a", a2), (f"bloc{k}.bn2.b", b2),
              (f"bloc{k}.c2.w", P[b + "conv2_d_1"]["w"]), (f"bloc{k}.c2.b", P[b + "conv2_d_1"]["b"])]
    af, bf = bn("az_net/batch_norm")
    ap, bp = bn("az_net/batch_norm_1")
    av, bv = bn("az_net/batch_norm_2")
    t += [("fin.bn.a", af), ("fin.bn.b", bf),
          ("pol.conv.w", P["az_net/conv2_d_1"]["w"]), ("pol.conv.b", P["az_net/conv2_d_1"]["b"]),
          ("pol.bn.a", ap), ("pol.bn.b", bp),
          ("pol.dense.w", P["az_net/linear"]["w"]), ("pol.dense.b", P["az_net/linear"]["b"]),
          ("val.conv.w", P["az_net/conv2_d_2"]["w"]), ("val.conv.b", P["az_net/conv2_d_2"]["b"]),
          ("val.bn.a", av), ("val.bn.b", bv),
          ("val.d1.w", P["az_net/linear_1"]["w"]), ("val.d1.b", P["az_net/linear_1"]["b"]),
          ("val.d2.w", P["az_net/linear_2"]["w"]), ("val.d2.b", P["az_net/linear_2"]["b"])]
    return t, dict(arch="pgx_az", canaux=int(args["num_channels"]), blocs=int(args["num_layers"]))


def ecrire(identifiant, tenseurs, dtype):
    tab = np.concatenate([np.ravel(np.asarray(x, np.float32)) for _, x in tenseurs]).astype(dtype)
    (DOCS / "poids").mkdir(parents=True, exist_ok=True)
    (DOCS / "poids" / f"{identifiant}.bin").write_bytes(tab.astype("<" + tab.dtype.str[1:]).tobytes())
    return [[n, list(np.shape(x))] for n, x in tenseurs]


def zobrist():
    from pgx._src.gardner_chess_utils import ZOBRIST_BOARD, ZOBRIST_SIDE
    b, s = np.asarray(ZOBRIST_BOARD).tolist(), np.asarray(ZOBRIST_SIDE).tolist()
    (DOCS / "js" / "zobrist.js").write_text(
        "// Tables Zobrist de pgx 2.6.0 (gardner_chess_utils.py), générées par experiences/web/exporter.py\n"
        f"export const ZOBRIST_BOARD = {json.dumps(b, separators=(',', ':'))};\n"
        f"export const ZOBRIST_SIDE = {json.dumps(s)};\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgx", default=str(RACINE / "experiences" / "modal" / "baselines" / "gardner_chess_v0.ckpt"))
    a = ap.parse_args()
    catalogue = json.loads((AGENTS / "catalogue.json").read_text())
    sortie = []
    for nom, c in catalogue.items():
        ident = nom.replace("@", "_")
        if nom == "pgx":
            if not pathlib.Path(a.pgx).exists():
                print(f"pgx ignoré : {a.pgx} introuvable")
                continue
            t, arch = tenseurs_pgx(a.pgx)
            dtype = "f32"
        else:
            t, arch = tenseurs_ppo(pickle.loads(gzip.decompress((AGENTS / c["fichier"]).read_bytes())))
            dtype = "f16"
        formes = ecrire(ident, t, np.float16 if dtype == "f16" else np.float32)
        sortie.append(dict(nom=nom, id=ident, elo=c["elo"], elo_mcts=c.get("elo_mcts", {}), fichier=f"poids/{ident}.bin",
                           dtype=dtype, tenseurs=formes, **arch))
        print(f"{nom:22s} {arch['arch']:7s} {dtype}  {(DOCS / 'poids' / (ident + '.bin')).stat().st_size / 1e6:.1f} Mo")
    sortie.sort(key=lambda d: -d["elo"])
    (DOCS / "agents.json").write_text(json.dumps(sortie, ensure_ascii=False, separators=(",", ":")))
    zobrist()
    print(f"{len(sortie)} agents -> {DOCS / 'agents.json'}")


if __name__ == "__main__":
    main()
