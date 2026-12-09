"""Environnement Pgx en lot et petites fonctions de jeu (communes à l'entraînement, aux matchs et au tournoi)."""
import jax
import jax.numpy as jnp
import pgx

env = pgx.make("gardner_chess")
NB_ACTIONS = env.num_actions
init_lot = jax.vmap(env.init)
step_lot = jax.vmap(env.step)

VALEURS = jnp.array([1.0, 3.0, 3.0, 5.0, 9.0, 0.0])     # pion, cavalier, fou, tour, dame, roi
MAX_COUPS = 48                                          # borne sur le nombre de coups légaux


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


def materiel(obs):
    """Bilan matériel du point de vue du joueur au trait."""
    obs = obs.astype(jnp.float32)
    return (obs[..., 0:6].sum((0, 1)) * VALEURS).sum() - (obs[..., 6:12].sum((0, 1)) * VALEURS).sum()
