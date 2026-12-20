"""Training-time RTC primitives in OpenPI's t=1 noise, t=0 clean convention.

Algorithm reference: https://arxiv.org/abs/2512.05964.
This implementation uses a uniform, inclusive delay distribution and averages
over valid real action elements. It does not claim Kinetix training parity.
"""

import jax
import jax.numpy as jnp


def training_inputs(actions, noise, time, rng, max_delay, action_is_pad=None, delay=None):
    batch, horizon, _ = actions.shape
    valid = jnp.ones((batch, horizon), dtype=bool) if action_is_pad is None else ~action_is_pad
    # Episode-end padding is a suffix. Leave at least one supervised token.
    limit = jnp.minimum(max_delay, jnp.maximum(jnp.sum(valid, axis=-1) - 1, 0))
    if delay is None:
        delay = jax.random.randint(rng, (batch,), 0, limit + 1)
    else:
        delay = jnp.broadcast_to(jnp.asarray(delay), (batch,))
    prefix = jnp.arange(horizon)[None, :] < delay[:, None]
    token_time = jnp.where(prefix, 0.0, time[:, None])
    x_t = token_time[..., None] * noise + (1 - token_time[..., None]) * actions
    return x_t, noise - actions, token_time, valid & ~prefix


def masked_loss(prediction, target, active, action_dim):
    """Return [B,H] whose global mean is the valid-element mean loss.

    Reduction happens over global JAX arrays, including under FSDP. Masked
    dimensions/tokens contribute neither loss nor gradients.
    """
    error = jnp.square(prediction[..., :action_dim] - target[..., :action_dim]).mean(axis=-1)
    count = jnp.sum(active)
    return jnp.where(active, error, 0.0) * (active.size / jnp.maximum(count, 1))
