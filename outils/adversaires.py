"""Joueurs fixes servant d'ancres : aléatoire et glouton (mate s'il le peut, sinon maximise le matériel à 1 demi-coup)."""
import jax
import jax.numpy as jnp

from outils.jeu import MAX_COUPS, env, materiel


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
    """Politique d'un état -> politique d'un lot d'états (une clé par partie)."""
    return lambda cle, etats: jax.vmap(pol)(jax.random.split(cle, etats.current_player.shape[0]), etats)
