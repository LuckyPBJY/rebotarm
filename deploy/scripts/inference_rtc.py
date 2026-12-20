"""Inference-time RTC for frozen Pi05 weights, following the PI reference.

Reference: Physical-Intelligence/real-time-chunking-kinetix src/model.py,
realtime_action (https://arxiv.org/abs/2506.07339). OpenPI uses the opposite
clock: t=1 noise, t=0 clean. Thus x_clean=x-t*v and correction has a minus
sign. Only seven real channels are guided; model parameters stay frozen.
"""
import copy
import numbers
import time

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_lib
from openpi.models.pi0 import make_attn_mask
from openpi.policies.policy import Policy
from openpi.shared import nnx_utils


def prefix_weights(delay, length, horizon):
    index = jnp.arange(horizon)
    start = jnp.minimum(delay, length)
    linear = jnp.clip((start-1-index)/(length-start+1)+1, 0., 1.)
    weights = linear*jnp.expm1(linear)/(jnp.e-1)
    return jnp.where(index < length, weights, 0.)


def corrected_velocity(velocity, x, t, previous, delay, length, real_dim=7, cap=5.):
    def denoise(value):
        v = velocity(value)
        return value-t*v, v
    clean, pullback, v = jax.vjp(denoise, x, has_aux=True)
    weights = prefix_weights(delay, length, x.shape[1])[None, :, None]
    channels = (jnp.arange(x.shape[2]) < real_dim)[None, None, :]
    correction = pullback((previous-clean)*weights*channels)[0]
    weight = jnp.minimum((t*t+(1-t)*(1-t))/jnp.maximum(t*(1-t), 1e-8), cap)
    return v-weight*correction


class GuidedSampler(nnx.Module):
    def __init__(self, model, real_dim=7, cap=5.):
        self.net, self.real_dim, self.cap = model, real_dim, cap

    def sample_actions(self, rng, observation, *, previous, delay, previous_length,
                       num_steps=10, noise=None):
        net = self.net
        observation = model_lib.preprocess_observation(None, observation, train=False)
        batch = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch, net.action_horizon, net.action_dim))
        tokens, mask, ar_mask = net.embed_prefix(observation)
        prefix_attn = make_attn_mask(mask, ar_mask)
        positions = jnp.cumsum(mask, axis=1)-1
        _, cache = net.PaliGemma.llm([tokens, None], mask=prefix_attn, positions=positions)

        def velocity(x, t):
            model_time = jnp.broadcast_to(t, (batch,))
            if net.rtc_max_delay:
                model_time = jnp.broadcast_to(t, (batch, net.action_horizon))
            suffix, suffix_mask, suffix_ar, cond = net.embed_suffix(observation, x, model_time)
            attn = make_attn_mask(suffix_mask, suffix_ar)
            prefix = einops.repeat(mask, 'b p -> b s p', s=suffix.shape[1])
            full = jnp.concatenate([prefix, attn], axis=-1)
            pos = jnp.sum(mask, axis=-1)[:, None]+jnp.cumsum(suffix_mask, axis=-1)-1
            (_, output), _ = net.PaliGemma.llm([None, suffix], mask=full, positions=pos,
                                              kv_cache=cache, adarms_cond=[None, cond])
            return net.action_out_proj(output[:, -net.action_horizon:])

        dt = -1./num_steps
        def step(carry):
            x, t = carry
            v = corrected_velocity(lambda value: velocity(value, t), x, t, previous,
                                   delay, previous_length, self.real_dim, self.cap)
            return x+dt*v, t+dt
        result, _ = jax.lax.while_loop(lambda carry: carry[1] >= -dt/2, step, (noise, 1.))
        return result


class RuntimePolicy(Policy):
    """Preserve original ordinary/trained paths; add a separate guided sampler."""
    def __init__(self, *args, rtc_method='none', prefix_transform=None, guidance_cap=5., **kwargs):
        super().__init__(*args, **kwargs)
        self.rtc_method = rtc_method
        self._physical_prefix_transform = prefix_transform
        if rtc_method == 'inference':
            self._sample_guided = nnx_utils.module_jit(GuidedSampler(self._model, cap=guidance_cap).sample_actions)

    def infer(self, obs, *, noise=None):
        if 'rtc' not in obs:
            return super().infer(obs, noise=noise)
        if self.rtc_method == 'none':
            raise ValueError('RTC is disabled independently of checkpoint training')
        if self.rtc_method == 'trained':
            return super().infer(obs, noise=noise)
        request = obs['rtc']
        d = request.get('delay')
        if isinstance(d, bool) or not isinstance(d, numbers.Integral) or not 0 <= d <= 24:
            raise ValueError('Inference RTC delay must be an integer in0..24')
        prefix = np.asarray(request['prefix'], np.float32)
        previous = np.asarray(request.get('previous_actions', prefix), np.float32)
        if (prefix.shape != (d, 7) or previous.ndim != 2 or previous.shape[1] != 7
                or not d <= len(previous) <= 50 or not np.isfinite(previous).all()
                or not np.array_equal(previous[:d], prefix)):
            raise ValueError('Invalid physical prefix/previous action continuation')
        raw = copy.deepcopy(obs);raw.pop('rtc')
        normalized_previous = self._physical_prefix_transform(copy.deepcopy(raw), previous)
        inputs = self._input_transform(raw)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
        self._rng, rng = jax.random.split(self._rng)
        kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = jnp.asarray(noise)
            kwargs['noise'] = noise[None, ...] if noise.ndim == 2 else noise
        start = time.monotonic()
        actions = self._sample_guided(rng, model_lib.Observation.from_dict(inputs),
            previous=jnp.asarray(normalized_previous)[None, ...], delay=jnp.asarray(d, jnp.int32),
            previous_length=jnp.asarray(len(previous), jnp.int32), **kwargs)
        outputs = jax.tree.map(lambda x: np.asarray(x[0]), {'state': inputs['state'], 'actions': actions})
        elapsed = time.monotonic()-start
        outputs = self._output_transform(outputs)
        outputs['actions'][:d] = prefix
        outputs['rtc'] = {'delay': int(d), 'method': 'inference'}
        outputs['policy_timing'] = {'infer_ms': elapsed*1000}
        return outputs
