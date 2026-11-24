import numpy as np
import pytest
import scipy.sparse as sp

import tdgl
from tdgl.finite_volume.operators import MeshOperators
from tdgl.solver import kernels
from tdgl.solver.options import SparseSolver


@pytest.fixture(scope="module")
def operators(transport_device):
    ops = MeshOperators(
        transport_device.mesh,
        SparseSolver.SUPERLU_SYM,
        fixed_sites=np.array([], dtype=np.int64),
        fix_psi=False,
    )
    ops.build_operators()
    rng = np.random.default_rng(0)
    ops.set_link_exponents(0.1 * rng.standard_normal((len(ops.edges), 2)))
    return ops


def _close(a, b):
    # Bitwise where SciPy's matvec rounds like numba's; one ulp per term otherwise.
    return np.allclose(a, b, rtol=0, atol=1e-14 * np.max(np.abs(b)))


@pytest.mark.parametrize("with_dA", [False, True])
def test_observable_kernels_match_scipy(operators, with_dA):
    ops = operators
    rng = np.random.default_rng(1)
    n, m = len(ops.mesh.sites), len(ops.edges)
    psi = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    mu = rng.standard_normal(n)
    term = rng.standard_normal(n)
    dA = rng.standard_normal(m) if with_dA else 0.0
    dA_arg = dA if with_dA else np.empty(0)
    g, d, grad = ops.psi_gradient, ops.divergence, ops.mu_gradient
    js, rhs, jn = np.empty(m), np.empty(n), np.empty(m)
    kernels.supercurrent_and_mu_rhs(
        psi,
        np.ascontiguousarray(ops.edges[:, 0]),
        g.indptr,
        g.indices,
        g.data,
        d.indptr,
        d.indices,
        d.data,
        dA_arg,
        term,
        js,
        rhs,
    )
    kernels.normal_current(mu, grad.indptr, grad.indices, grad.data, dA_arg, jn)
    js_ref = ops.get_supercurrent(psi)
    assert _close(js, js_ref)
    assert _close(rhs, d @ (js - dA) - term)
    assert _close(jn, -(grad @ mu) - dA)


def test_psi_step_change(operators):
    ops = operators
    rng = np.random.default_rng(2)
    n = len(ops.mesh.sites)
    psi = 0.9 * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    sq = np.abs(psi) ** 2
    lap = sp.csr_array(ops.psi_laplacian)
    lap.sort_indices()
    new_psi, new_sq, d_max = np.empty_like(psi), np.empty(n), np.empty(1)
    ok = kernels.psi_step(
        psi,
        sq,
        rng.standard_normal(n),
        np.ones(n),
        1.0,
        5.79,
        1e-3,
        lap.indptr,
        lap.indices,
        lap.data,
        new_psi,
        new_sq,
        d_max,
    )
    assert ok
    assert d_max[0] == np.max(np.abs(new_sq - sq))


@pytest.mark.parametrize("time_dependent", [False, True])
def test_adaptive_fused_matches_numpy(transport_device, time_dependent):
    def run(**opts):
        options = tdgl.SolverOptions(
            # dt stays below the stability edge, so no retry depends on rounding.
            solve_time=1,
            dt_init=1e-4,
            dt_max=4e-4,
            field_units="uT",
            current_units="uA",
            save_every=100,
            terminal_psi=0,
            **opts,
        )
        applied = tdgl.sources.ConstantField(
            1, field_units="uT", length_units=transport_device.length_units
        )
        if time_dependent:
            applied = applied * tdgl.sources.LinearRamp(tmin=0, tmax=1.5)
        return tdgl.solve(
            transport_device,
            options,
            applied_vector_potential=applied,
            terminal_currents=dict(source=5.0, drain=-5.0),
        )

    ref = run(fused_kernels=False)
    new = run(fused_kernels=True)
    assert len(new.dynamics.dt) == len(ref.dynamics.dt)
    assert np.allclose(new.dynamics.dt, ref.dynamics.dt, rtol=1e-9, atol=0)
    assert np.allclose(
        np.unwrap(new.dynamics.phase_difference(0, 1)),
        np.unwrap(ref.dynamics.phase_difference(0, 1)),
        atol=1e-9,
    )
