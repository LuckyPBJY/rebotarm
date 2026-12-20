"""CPU/JAX checks of the actual sampler's guidance, independent of robot devices."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
from pathlib import Path
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from inference_rtc import corrected_velocity, prefix_weights
from robot_inference.preflight import implementation_fingerprint


class GuidanceTests(unittest.TestCase):
    def test_soft_mask_matches_reference_schedule(self):
        linear = np.array([1, 1, .8, .6, .4, .2, 0, 0], np.float32)
        expected = linear*np.expm1(linear)/(np.e-1)
        np.testing.assert_allclose(prefix_weights(2, 6, 8), expected, atol=1e-7)

    def test_vjp_and_reversed_clock_match_analytic_reference(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(1, 6, 9)).astype(np.float32)
        previous = rng.normal(size=x.shape).astype(np.float32)
        matrix = np.eye(6, dtype=np.float32)*.25+np.ones((6, 6), np.float32)*.02
        t = .4
        velocity = lambda value: jnp.einsum('ij,bjd->bid', jnp.asarray(matrix), value)
        result = jax.jit(lambda value: corrected_velocity(velocity, value, t, jnp.asarray(previous), 2, 5))(jnp.asarray(x))
        jacobian = np.eye(6, dtype=np.float32)-t*matrix
        clean = np.einsum('ij,bjd->bid', jacobian, x)
        mask = np.asarray(prefix_weights(2, 5, 6))[None, :, None]*(np.arange(9) < 7)[None, None, :]
        correction = np.einsum('ji,bjd->bid', jacobian, (previous-clean)*mask)
        weight = min((t*t+(1-t)**2)/(t*(1-t)), 5.)
        expected = np.einsum('ij,bjd->bid', matrix, x)-weight*correction
        np.testing.assert_allclose(result, expected, atol=5e-7, rtol=1e-6)
        # Attention/coupling makes the suffix change BEFORE output prefix echo.
        unguided = np.asarray(velocity(jnp.asarray(x)))
        self.assertGreater(np.max(abs(np.asarray(result)[:, 5, :7]-unguided[:, 5, :7])), 1e-5)
        np.testing.assert_allclose(np.asarray(result)[..., 7:], unguided[..., 7:], atol=1e-7)

    def test_zero_overlap_reduces_to_original_velocity(self):
        x = jnp.ones((1, 6, 9))
        velocity = lambda value: value*.2
        result = corrected_velocity(velocity, x, .5, x*3, 0, 0)
        np.testing.assert_array_equal(result, velocity(x))

    def test_correction_direction_reduces_prefix_error(self):
        x = jnp.zeros((1, 6, 9));previous = jnp.ones_like(x)
        v = corrected_velocity(lambda value: value*0, x, .5, previous, 2, 5)
        next_x = x-.1*v
        self.assertLess(float(jnp.linalg.norm((next_x-previous)[:, :2, :7])),
                        float(jnp.linalg.norm((x-previous)[:, :2, :7])))

    def test_noise_endpoint_is_finite_and_guidance_is_capped(self):
        x = jnp.zeros((1, 6, 9));previous = jnp.ones_like(x)
        result = corrected_velocity(lambda value: value*0, x, 1., previous, 2, 5, cap=5.)
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(float(jnp.max(abs(result))), 5.)


if __name__ == '__main__':
    result = unittest.main(verbosity=2, exit=False).result
    root = Path(__file__).resolve().parents[1]
    (root/'var/inference_guidance_tests.json').write_text(json.dumps(dict(tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), passed=result.wasSuccessful(),
        hardware_accessed=False, scope='Actual JAX VJP sampler primitive and clock conversion'), indent=2)+'\n')
    path = root/'var/inference_guidance_tests.json'
    report = json.loads(path.read_text());report['implementation_fingerprint'] = implementation_fingerprint(root)
    path.write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
