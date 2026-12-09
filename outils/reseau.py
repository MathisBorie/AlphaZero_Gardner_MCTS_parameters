"""Réseau acteur-critique commun à toutes les versions (rapport §4 : 32 canaux, 2 blocs résiduels)."""
import flax.linen as nn
import jax
import jax.numpy as jnp

from outils.jeu import masquer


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
        logits = nn.Dense(self.nb_actions, kernel_init=nn.initializers.orthogonal(0.01))(p)
        v = nn.relu(nn.Conv(8, (1, 1))(x)).reshape(x.shape[0], -1)
        v = nn.relu(nn.Dense(64)(v))
        v = jnp.tanh(nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v))
        return logits, v.squeeze(-1)


def politique(reseau, params, temperature):
    """Politique (cle, etats) -> coups : tirage selon les logits masqués du réseau, à la température donnée."""
    def f(cle, etats):
        logits, _ = reseau.apply(params, etats.observation)
        return jax.random.categorical(cle, masquer(logits, etats.legal_action_mask) / temperature)
    return f
