"""Compatibility and predictor-startup regression tests."""

import numpy as np
import pytest
from scipy.integrate import complex_ode
from scipy.linalg import expm

# Importing gauss_integrator registers the integrator with scipy.integrate.
from gauss_integrator.gauss import gauss_tableau, gauleg


@pytest.mark.parametrize("s", [1, 2, 3, 4, 6, 8])
def test_gauss_quadrature_and_tableau_are_real(s):
    reference_nodes, reference_weights = np.polynomial.legendre.leggauss(s)
    nodes, weights = gauleg(s, np=np)
    # Zero imaginary parts are insufficient: complex-typed coefficients
    # cannot safely be accumulated into scipy's real complex_ode buffers.
    assert np.isrealobj(nodes)
    assert np.isrealobj(weights)
    np.testing.assert_allclose(nodes, reference_nodes, atol=3e-15, rtol=0)
    np.testing.assert_allclose(weights, reference_weights, atol=3e-15, rtol=0)

    a, b, c = gauss_tableau(s, np=np)
    assert all(np.isrealobj(value) for value in (a, b, c))
    np.testing.assert_allclose(c, (reference_nodes + 1) / 2, atol=3e-15)
    np.testing.assert_allclose(b, reference_weights / 2, atol=3e-15)
    np.testing.assert_allclose(a.sum(axis=1), c, atol=2e-12, rtol=0)
    # Symplectic Runge--Kutta condition b_i a_ij+b_j a_ji=b_i b_j.
    np.testing.assert_allclose(
        b[:, None] * a + b[None, :] * a.T,
        b[:, None] * b[None, :],
        atol=2e-12,
        rtol=0,
    )


_H = np.array([[0.7, 0.4 - 0.2j], [0.4 + 0.2j, -0.6]])


class _PhaseRHS:
    """CI-like normalized phase equation, undefined at a zero state."""

    def __init__(self):
        self.calls = []

    def __call__(self, t, y):
        self.calls.append((float(t), np.array(y, copy=True)))
        norm = np.vdot(y, y).real
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            raise FloatingPointError("phase RHS requires a nonzero finite norm")
        energy = np.vdot(y, _H @ y).real / norm
        return -1j * (_H @ y - energy * y)


def _exact(y0, elapsed):
    energy = np.vdot(y0, _H @ y0).real / np.vdot(y0, y0).real
    return expm(-1j * (_H - energy * np.eye(2)) * elapsed) @ y0


def _init(method):
    rhs = _PhaseRHS()
    integrator = complex_ode(rhs).set_integrator(
        "GaussIntegrator", s=3, maxit=100, eps=1e-12, method=method
    )
    return integrator, rhs


@pytest.mark.parametrize("method", ["A", "B", "C"])
def test_normalized_complex_phase_start_and_restart(method):
    integrator, rhs = _init(method)
    dt = 0.03
    # Reuse the same integrator on a second trajectory with a distinct
    # initial state, time and phase. It must discard the old history.
    for y0, t0 in [
        (np.array([0.93 + 0.18j, -0.41 + 0.36j]), 0.0),
        (np.array([0.35 - 0.76j, 0.88 + 0.2j]), 1.71),
    ]:
        integrator.set_initial_value(y0.copy(), t0)
        rhs.calls.clear()
        for i in range(10):
            target_time = t0 + (i + 1) * dt
            state = integrator.integrate(target_time)
            assert integrator.successful()
            assert integrator.t == pytest.approx(target_time)
            np.testing.assert_allclose(
                state, _exact(y0, target_time - t0), atol=3e-10, rtol=0
            )
            assert np.vdot(state, state).real == pytest.approx(
                np.vdot(y0, y0).real, abs=3e-10, rel=0
            )
            if i == 0:
                # With no valid stage history (also at a restart) the
                # first stage increments must be zero, not extrapolated
                # from dummy states or the preceding trajectory.
                np.testing.assert_array_equal(rhs.calls[0][1], y0)
                assert rhs.calls[0][0] > t0


@pytest.mark.parametrize("method", ["A", "B", "C"])
def test_changed_step_sizes_and_short_final_step(method):
    integrator, rhs = _init(method)
    t0 = 0.26
    y0 = np.array([0.52 + 0.18j, 0.33 - 0.47j])
    integrator.set_initial_value(y0.copy(), t0)
    # Build sufficient history to exercise all predictors before changing
    # the step size. Include a shortened last step, then return to an
    # earlier step size as in continuation to a new final time.
    step_sizes = [0.03] * 10 + [0.017, 0.017, 0.042, 0.042, 0.005, 0.03]
    previous_dt = None
    for dt in step_sizes:
        start, initial = integrator.t, integrator.y.copy()
        rhs.calls.clear()
        endpoint = start + dt
        state = integrator.integrate(endpoint)
        assert integrator.successful()
        assert integrator.t == pytest.approx(endpoint)
        np.testing.assert_allclose(
            state, _exact(y0, integrator.t - t0), atol=3e-10, rtol=0
        )
        if previous_dt is None or dt != previous_dt:
            # Same-step predictors assume a uniform time mesh; an
            # incremental or shortened step must start from the actual
            # current state rather than using incompatible history.
            np.testing.assert_array_equal(rhs.calls[0][1], initial)
            assert start < rhs.calls[0][0] < endpoint
        previous_dt = dt
