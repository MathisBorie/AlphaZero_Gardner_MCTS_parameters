"""Parties entre deux politiques (pol0 joue le joueur 0 de chaque partie)."""
import jax
import jax.numpy as jnp

from outils.jeu import init_lot, step_lot


def parties(pol0, pol1, cle, n):
    """Joue n parties jusqu'au bout ; renvoie le résultat de chacune pour pol0 (+1, 0, -1)."""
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
    return r


def match(pol0, pol1, cle, n):
    r = parties(pol0, pol1, cle, n)
    return dict(score=((r + 1) / 2).mean(), victoires=(r > 0).mean(), nulles=(r == 0).mean(), defaites=(r < 0).mean())
