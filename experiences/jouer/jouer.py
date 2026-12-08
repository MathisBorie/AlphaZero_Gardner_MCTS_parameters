"""Jouer soi-même contre nos agents (échecs de Gardner 5×5), dans le navigateur.

Installation (une fois) :
    pip install "jax[cpu]" flax pgx==2.6.0 mctx
    pip install dm-haiku          # facultatif : pour jouer aussi contre le modèle Pgx

Lancement :
    python jouer.py               # puis ouvrir http://localhost:8000

Les agents disponibles sont dans agents/ (catalogue.json : nom -> fichier, Elo du tournoi).
Le réseau joue avec le même tirage que dans le tournoi (température 0,5) ; température 0 = toujours son coup préféré.
Recherche : le réseau peut aussi réfléchir avant de jouer (MCTS Gumbel de mctx, n simulations, m coups considérés),
comme dans le tournoi des réglages MCTS ; la température ne sert alors plus.
"""
import sys
import argparse
import gzip
import json
import pathlib
import pickle
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pgx
from pgx._src.gardner_chess_utils import TO_MAP

ICI = pathlib.Path(__file__).resolve().parent
AGENTS = ICI / "agents"
CATALOGUE = json.loads((AGENTS / "catalogue.json").read_text())
env = pgx.make("gardner_chess")
NB_ACTIONS = env.num_actions
TO_MAP = np.asarray(TO_MAP)


# ----------------------------------------------------------------------------- réseau (identique à ligue.py)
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
        logits = nn.Dense(self.nb_actions)(p)
        v = nn.relu(nn.Conv(8, (1, 1))(x)).reshape(x.shape[0], -1)
        v = nn.relu(nn.Dense(64)(v))
        v = jnp.tanh(nn.Dense(1)(v))
        return logits, v.squeeze(-1)


reseau = ActeurCritique(32, 2, NB_ACTIONS)
RECHERCHES = ["", "8x8", "16x8", "32x16", "32x8"]           # "" = réseau seul ; "<n>x<m>"
appliquer = jax.jit(reseau.apply)
_cache = {}


def joueur(nom):
    """Fonction obs -> (logits, valeur) pour un agent du catalogue, ou le modèle Pgx."""
    if nom not in _cache:
        if nom == "pgx":
            m = pgx.make_baseline_model("gardner_chess_v0")
            _cache[nom] = lambda obs: m(obs)
        else:
            p = pickle.loads(gzip.decompress((AGENTS / CATALOGUE[nom]["fichier"]).read_bytes()))
            p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p)
            _cache[nom] = lambda obs, p=p: appliquer(p, obs)
    return _cache[nom]


_MCTX = None


def mctx_erreur():
    """'' si mctx s'importe, sinon le message d'erreur (affiché dans le terminal et sur la page)."""
    global _MCTX
    if _MCTX is None:
        try:
            import mctx  # noqa: F401
            _MCTX = ""
        except Exception as e:  # pas installé dans CE python, ou version incompatible de jax/chex
            _MCTX = f"{type(e).__name__}: {e}"
            print(f"[réflexion désactivée] import mctx impossible avec {sys.executable} : {_MCTX}\n"
                  f"  -> {sys.executable} -m pip install mctx", flush=True)
    return _MCTX


def mctx_disponible():
    return mctx_erreur() == ""


_cache_mcts = {}


def chercher(nom, recherche, etat, cle):
    """Recherche Gumbel MuZero (mêmes réglages que le tournoi : gumbel_scale 1, valeur mixte) depuis etat.
    Renvoie (coup choisi, politique améliorée π', nombre de visites par coup, valeur du réseau à la racine)."""
    import mctx
    n_sim, m = (int(x) for x in recherche.split("x"))
    evaluer = joueur(nom)
    cle_cache = (nom, recherche)
    if cle_cache not in _cache_mcts:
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
        def f(etats, cle):
            logits, value = evaluer(etats.observation)
            racine = mctx.RootFnOutput(prior_logits=logits, value=value, embedding=etats)
            out = mctx.gumbel_muzero_policy(params=None, rng_key=cle, root=racine, recurrent_fn=rec,
                                            num_simulations=n_sim, max_num_considered_actions=m,
                                            invalid_actions=~etats.legal_action_mask,
                                            qtransform=mctx.qtransform_completed_by_mix_value, gumbel_scale=1.0)
            visites = out.search_tree.summary().visit_counts
            return out.action[0], out.action_weights[0], visites[0], value[0]
        _cache_mcts[cle_cache] = f
    etats = jax.tree_util.tree_map(lambda x: x[None], etat)
    a, pi, visites, v = _cache_mcts[cle_cache](etats, cle)
    return int(a), np.asarray(pi, np.float64), np.asarray(visites), float(v)


def pgx_disponible():
    try:
        import haiku  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------------- traduction des coups
def case_blanche(x, tour):
    """Indice pgx (vue du joueur au trait) -> indice vue des blancs (colonne*5 + rangée)."""
    return x if tour == 0 else (x // 5) * 5 + (4 - x % 5)


def nom_case(x):
    return "abcde"[x // 5] + str(x % 5 + 1)


def plateau_blanc(etat):
    """Plateau vu des blancs : > 0 pièces blanches, < 0 noires (1 pion, 2 cavalier, 3 fou, 4 tour, 5 dame, 6 roi)."""
    b = np.asarray(etat._board)
    if int(etat._turn) == 1:
        b = -np.flip(b.reshape(5, 5), axis=1).flatten()
    return b


def coups_legaux(etat):
    """[{action, de, vers, promo}] en cases vue des blancs ; promo : 'D' (dame), 'T', 'F', 'C' ou ''."""
    tour = int(etat._turn)
    b = np.asarray(etat._board)
    out = []
    for a in np.nonzero(np.asarray(etat.legal_action_mask))[0]:
        de, plan = int(a) // 49, int(a) % 49
        vers = int(TO_MAP[de, plan])
        promo = ""
        if b[de] == 1 and vers % 5 == 4:                     # pion qui arrive sur la dernière rangée (vue du trait)
            promo = "TFC"[plan // 3] if plan < 9 else "D"
        out.append(dict(action=int(a), de=case_blanche(de, tour), vers=case_blanche(vers, tour), promo=promo))
    return out


def texte_coup(c):
    return nom_case(c["de"]) + "-" + nom_case(c["vers"]) + (("=" + c["promo"]) if c["promo"] else "")


# ----------------------------------------------------------------------------- partie
class Partie:
    def __init__(self):
        self.verrou = threading.Lock()
        self.cle = jax.random.PRNGKey(np.random.randint(1 << 30))
        self.nouvelle("A_s0@8M", "blancs", 0.5, "")

    def nouvelle(self, agent, couleur, temperature, recherche=""):
        self.agent, self.temperature = agent, float(temperature)
        self.recherche = recherche if recherche in RECHERCHES and mctx_disponible() else ""
        self.humain = 0 if couleur == "blancs" else 1
        self.cle, k = jax.random.split(self.cle)
        self.etat = env.init(k)
        self.historique, self.journal, self.analyse = [], [], None
        # pgx tire au hasard qui joue les blancs : on retient le joueur pgx qui a les blancs
        self.pgx_blancs = int(self.etat.current_player)
        self._jouer_ia_si_besoin()

    def couleur_au_trait(self):
        return int(self.etat._turn)                          # 0 = blancs, 1 = noirs

    def fini(self):
        return bool(self.etat.terminated | self.etat.truncated)

    def _appliquer(self, action, auteur):
        coup = next(c for c in coups_legaux(self.etat) if c["action"] == action)
        self.historique.append((self.etat, list(self.journal)))
        self.journal.append(dict(auteur=auteur, coup=texte_coup(coup), de=coup["de"], vers=coup["vers"]))
        self.etat = env.step(self.etat, jnp.int32(action))

    def _jouer_ia_si_besoin(self):
        if self.fini() or self.couleur_au_trait() == self.humain:
            return
        legaux = {c["action"]: texte_coup(c) for c in coups_legaux(self.etat)}
        if self.recherche:
            self.cle, k = jax.random.split(self.cle)
            a, pr, visites, v = chercher(self.agent, self.recherche, self.etat, k)
            top = sorted(((pr[c], legaux[c], int(visites[c])) for c in legaux), reverse=True)[:5]
            self.analyse = dict(valeur=v, recherche=self.recherche, simulations=int(visites.sum()),
                                top=[dict(coup=c, p=round(float(q), 3), visites=n) for q, c, n in top])
        else:
            logits, v = joueur(self.agent)(self.etat.observation[None])
            logits = np.asarray(logits[0], np.float64)
            masque = np.asarray(self.etat.legal_action_mask)
            logits = np.where(masque, logits, -np.inf)
            if self.temperature <= 0:
                a = int(np.argmax(logits))
            else:
                z = logits / self.temperature
                pr = np.exp(z - z.max()); pr /= pr.sum()
                a = int(np.random.choice(len(pr), p=pr))
            pr = np.exp(logits - logits[masque].max()); pr = np.where(masque, pr, 0); pr /= pr.sum()
            top = sorted(((pr[k], legaux[k]) for k in legaux), reverse=True)[:5]
            self.analyse = dict(valeur=float(v[0]), recherche="", top=[dict(coup=c, p=round(float(q), 3)) for q, c in top])
        self._appliquer(a, "ia")

    def jouer(self, action):
        if self.fini() or self.couleur_au_trait() != self.humain:
            return
        if action not in [c["action"] for c in coups_legaux(self.etat)]:
            return
        self._appliquer(action, "humain")
        self._jouer_ia_si_besoin()

    def annuler(self):
        """Revient au dernier coup humain (annule aussi la réponse de l'IA)."""
        while self.historique:
            self.etat, self.journal = self.historique.pop()
            if self.couleur_au_trait() == self.humain:
                break
        self.analyse = None

    def vue(self):
        resultat = ""
        if self.fini():
            r = np.asarray(self.etat.rewards)
            gain_blancs = r[self.pgx_blancs]
            if gain_blancs > 0:
                resultat = "Les blancs gagnent (échec et mat)"
            elif gain_blancs < 0:
                resultat = "Les noirs gagnent (échec et mat)"
            else:
                resultat = "Partie nulle"
            humain_gagne = (gain_blancs > 0 and self.humain == 0) or (gain_blancs < 0 and self.humain == 1)
            resultat += " — " + ("tu gagnes !" if humain_gagne else "l'IA gagne" if gain_blancs != 0 else "")
        return dict(plateau=plateau_blanc(self.etat).tolist(), trait=self.couleur_au_trait(), humain=self.humain,
                    coups=coups_legaux(self.etat) if not self.fini() and self.couleur_au_trait() == self.humain else [],
                    journal=self.journal, fini=self.fini(), resultat=resultat, analyse=self.analyse,
                    agent=self.agent, temperature=self.temperature, recherche=self.recherche,
                    nb_coups=int(self.etat._step_count))


PARTIE = Partie()


# ----------------------------------------------------------------------------- serveur
class Gestion(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            b = (ICI / "page.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/agents":
            ag = [dict(nom=n, elo=c["elo"], elo_mcts=c.get("elo_mcts", {}))
                  for n, c in sorted(CATALOGUE.items(), key=lambda kv: -kv[1]["elo"])
                  if n != "pgx" or pgx_disponible()]
            self._json(dict(agents=ag, mctx=mctx_disponible(), mctx_erreur=mctx_erreur(),
                            python=sys.executable, recherches=RECHERCHES))
        elif self.path == "/api/etat":
            with PARTIE.verrou:
                self._json(PARTIE.vue())
        else:
            self._json(dict(erreur="inconnu"), 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n) or b"{}")
        with PARTIE.verrou:
            if self.path == "/api/nouvelle":
                PARTIE.nouvelle(d.get("agent", "A_s0@8M"), d.get("couleur", "blancs"), d.get("temperature", 0.5),
                                d.get("recherche", ""))
            elif self.path == "/api/jouer":
                PARTIE.jouer(int(d["action"]))
            elif self.path == "/api/annuler":
                PARTIE.annuler()
            self._json(PARTIE.vue())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--sans_navigateur", action="store_true")
    a = ap.parse_args()
    mctx_erreur()
    print(f"Échiquier : http://localhost:{a.port}  (Ctrl+C pour arrêter)", flush=True)
    if not a.sans_navigateur:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{a.port}")).start()
    ThreadingHTTPServer(("127.0.0.1", a.port), Gestion).serve_forever()
