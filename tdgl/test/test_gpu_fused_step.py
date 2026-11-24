import numpy as np
import pytest

import tdgl
from tdgl.finite_volume import operators as fv_operators

try:
    import cupy  # type: ignore

    cupy.cuda.runtime.getDeviceCount()
except Exception:
    cupy = None

needs_gpu = pytest.mark.skipif(cupy is None, reason="needs CuPy and a GPU")
needs_cudss = pytest.mark.skipif(
    cupy is None or fv_operators.nvmath is None,
    reason="needs CuPy and nvmath-python with cuDSS",
)


def _run(device, terminal_psi=0, time_dependent=False, **opts):
    options = tdgl.SolverOptions(
        solve_time=1,
        dt_init=1e-3,
        adaptive=False,
        field_units="uT",
        current_units="uA",
        save_every=100,
        terminal_psi=terminal_psi,
        **opts,
    )
    applied = tdgl.sources.ConstantField(
        1, field_units=options.field_units, length_units=device.length_units
    )
    if time_dependent:
        applied = applied * tdgl.sources.LinearRamp(tmin=0, tmax=0.8)
    return tdgl.solve(
        device,
        options,
        applied_vector_potential=applied,
        terminal_currents=dict(source=5.0, drain=-5.0),
    )


def _assert_same_trajectory(new, ref):
    # Round-off grows to about 5e-11 in |psi|^2 over these 1000 steps, so use 1e-9.
    # Both solvers pin mu = 0 at the same site, so mu agrees without a gauge shift.
    assert len(new.dynamics.dt) == len(ref.dynamics.dt)
    psi_new, psi_ref = new.tdgl_data.psi, ref.tdgl_data.psi
    assert np.max(np.abs(np.abs(psi_new) ** 2 - np.abs(psi_ref) ** 2)) < 1e-9
    assert np.max(np.abs(psi_new - psi_ref)) < 1e-9
    mu_new, mu_ref = new.tdgl_data.mu, ref.tdgl_data.mu
    assert np.max(np.abs(mu_new - mu_ref)) < 1e-9 * np.max(np.abs(mu_ref))


@needs_gpu
@pytest.mark.parametrize("time_dependent", [False, True])
@pytest.mark.parametrize("terminal_psi", [0, None])
def test_gpu_fused_step_matches_cpu(transport_device, time_dependent, terminal_psi):
    kw = dict(time_dependent=time_dependent, terminal_psi=terminal_psi)
    ref = _run(transport_device, sparse_solver="superlu_sym", **kw)
    new = _run(transport_device, gpu=True, sparse_solver="superlu_sym", **kw)
    _assert_same_trajectory(new, ref)


@needs_gpu
def test_gpu_fused_step_adaptive_matches_cpu(transport_device):
    # Up to T = 0.4 the run includes the early retries but stops before the stability-edge retries near step
    # 500, which depend on rounding and split even the CPU fused and unfused paths.
    def run(**opts):
        options = tdgl.SolverOptions(
            solve_time=0.4,
            sparse_solver="superlu_sym",
            field_units="uT",
            current_units="uA",
            save_every=100,
            **opts,
        )
        return tdgl.solve(
            transport_device,
            options,
            applied_vector_potential=1,
            terminal_currents=dict(source=5.0, drain=-5.0),
        )

    ref = run()
    for new in (run(gpu=True), run(gpu=True, fused_kernels=False)):
        assert np.allclose(new.dynamics.dt, ref.dynamics.dt, rtol=1e-9, atol=0)
        _assert_same_trajectory(new, ref)


@needs_cudss
def test_gpu_fused_step_with_cudss(transport_device):
    ref = _run(transport_device, sparse_solver="superlu_sym")
    new = _run(transport_device, gpu=True, sparse_solver="cudss")
    _assert_same_trajectory(new, ref)


@needs_gpu
def test_gpu_fused_step_fails_like_cpu(transport_device):
    options = tdgl.SolverOptions(
        solve_time=1, dt_init=10, dt_max=10, adaptive=False, gpu=True
    )
    with pytest.raises(RuntimeError, match="Solver failed to converge"):
        tdgl.solve(transport_device, options, applied_vector_potential=1)
