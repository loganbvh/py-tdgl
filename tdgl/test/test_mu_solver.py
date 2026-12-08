import numpy as np
import pytest

import tdgl
from tdgl.finite_volume import operators as fv_operators
from tdgl.finite_volume.operators import MeshOperators
from tdgl.solver.options import SolverOptionsError, SparseSolver


def _run(device, field, terminal_psi, **opts):
    # Fixed dt: with adaptive steps, whether a retry fires at the explicit stability edge depends on rounding.
    options = tdgl.SolverOptions(
        solve_time=4,
        dt_init=1e-3,
        adaptive=False,
        field_units="uT",
        current_units="uA",
        save_every=100,
        terminal_psi=terminal_psi,
        **opts,
    )
    return tdgl.solve(
        device,
        options,
        applied_vector_potential=field,
        terminal_currents=dict(source=5.0, drain=-5.0),
    )


def _gauge_free(solution):
    # psi up to a global phase, and mu up to a constant
    psi = solution.tdgl_data.psi
    mu = solution.tdgl_data.mu
    k = np.argmax(np.abs(psi))
    return psi * np.exp(-1j * np.angle(psi[k])), mu - mu.mean()


# terminal_psi = 1 is left out: with psi fixed at the terminals, the constant that stock SuperLU leaves in mu is
# physical rather than a gauge, and it is set by rounding, so even two stock runs need not agree.
@pytest.mark.parametrize("terminal_psi", [0])
def test_symmetric_mu_solve_matches_superlu(transport_device, terminal_psi):
    ref = _run(transport_device, 1, terminal_psi, sparse_solver="superlu")
    new = _run(transport_device, 1, terminal_psi, sparse_solver="superlu_sym")
    psi_ref, mu_ref = _gauge_free(ref)
    psi_new, mu_new = _gauge_free(new)
    assert np.allclose(np.abs(new.tdgl_data.psi), np.abs(ref.tdgl_data.psi), atol=1e-9)
    assert np.allclose(psi_new, psi_ref, atol=1e-9)
    assert np.allclose(mu_new, mu_ref, atol=1e-9)
    assert np.allclose(
        np.unwrap(new.dynamics.phase_difference(0, 1)),
        np.unwrap(ref.dynamics.phase_difference(0, 1)),
        atol=1e-12,
    )


def _has_cholmod():
    try:
        from sksparse.cholmod import cho_factor  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _has_cholmod(), reason="scikit-sparse >= 0.5 is not installed")
def test_cholmod_mu_solve_matches_superlu_sym(transport_device):
    ref = _run(transport_device, 1, 0, sparse_solver="superlu_sym")
    new = _run(transport_device, 1, 0, sparse_solver="cholmod")
    # Both pin the same site, so no gauge constant to remove. Round-off grows to about 3e-11 over the 4000 steps.
    assert np.allclose(new.tdgl_data.psi, ref.tdgl_data.psi, rtol=0, atol=1e-9)
    assert np.allclose(new.tdgl_data.mu, ref.tdgl_data.mu, rtol=0, atol=1e-9)


def test_cholmod_missing_raises(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sksparse", None)
    monkeypatch.setitem(sys.modules, "sksparse.cholmod", None)
    with pytest.raises(SolverOptionsError, match="scikit-sparse"):
        tdgl.SolverOptions(solve_time=1, sparse_solver="cholmod").validate()


def test_cudss_requires_gpu():
    options = tdgl.SolverOptions(solve_time=1, sparse_solver="cudss")
    with pytest.raises(SolverOptionsError, match="requires SolverOptions.gpu"):
        options.validate()


def test_cudss_requires_nvmath(monkeypatch, transport_device):
    monkeypatch.setattr(fv_operators, "nvmath", None)
    operators = MeshOperators(transport_device.mesh, SparseSolver.CUDSS)
    with pytest.raises(SolverOptionsError, match="nvmath-python"):
        operators.build_operators()


@pytest.mark.skipif(
    fv_operators.cupy is None or fv_operators.nvmath is None,
    reason="needs CuPy and nvmath-python with cuDSS",
)
def test_cudss_matches_superlu_sym(transport_device):
    # Both solvers pin mu = 0 at the same site, so mu agrees without a gauge shift.
    ref = _run(transport_device, 1, 0, sparse_solver="superlu_sym")
    new = _run(transport_device, 1, 0, sparse_solver="cudss", gpu=True)
    assert len(new.dynamics.dt) == len(ref.dynamics.dt)
    assert np.allclose(new.tdgl_data.psi, ref.tdgl_data.psi, atol=1e-9)
    assert np.allclose(new.tdgl_data.mu, ref.tdgl_data.mu, atol=1e-9)
    assert np.allclose(
        np.unwrap(new.dynamics.phase_difference(0, 1)),
        np.unwrap(ref.dynamics.phase_difference(0, 1)),
        atol=1e-12,
    )
