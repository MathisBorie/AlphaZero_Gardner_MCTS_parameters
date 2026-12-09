"""Recherche Gumbel MuZero (mctx) avec le vrai simulateur Pgx : fonction récurrente commune.

Utilisée par le tournoi (outils/tournoi_elo.py), l'appli (7_jouer/jouer.py) et les références du site
(7_jouer/export_web/tests/generer_references.py).
"""
import jax.numpy as jnp

from outils.jeu import step_lot


def fonction_recurrente(evaluer):
    """recurrent_fn de mctx : joue l'action dans Pgx, puis évalue la position avec evaluer(obs) -> (logits, valeur).
    Récompense du point de vue du joueur qui vient de jouer, escompte -1 (alternance des joueurs), 0 en fin de partie."""
    import mctx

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
    return rec
