import numba
import numpy as np
import pytest

import tdgl


@pytest.fixture(scope="module")
def strip_device():
    from tdgl.geometry import box

    layer = tdgl.Layer(coherence_length=1, london_lambda=2, thickness=0.1, gamma=1)
    device = tdgl.Device(
        "strip",
        layer=layer,
        film=tdgl.Polygon("film", points=box(8, 24)),
        terminals=[
            tdgl.Polygon("source", points=box(9.6, 0.5, center=(0, 12))),
            tdgl.Polygon("drain", points=box(9.6, 0.5, center=(0, -12))),
        ],
        probe_points=[(0, -7), (0, 7)],
    )
    device.make_mesh(max_edge_length=0.5, smooth=50)
    return device


def test_implicit_laplacian_same_static_state(strip_device):
    # A pinned strip carrying a small current relaxes to a static state (mu psi = 0 in the film), where large
    # implicit steps must give the explicit answer; what is left is an O(dt) error of about 1e-5 in the phase from
    # the normal terminals, and an explicit run that is still settling there at t = 150.
    def relax(**opts):
        options = tdgl.SolverOptions(solve_time=150, save_every=10**6, **opts)
        eps = lambda r: (  # noqa: E731
            -1.0 if (abs(r[0]) <= 1 and abs(r[1]) <= 1) else 1.0
        )
        return tdgl.solve(
            strip_device,
            options,
            disorder_epsilon=eps,
            terminal_currents=dict(source=0.2, drain=-0.2),
        )

    ref = relax()
    new = relax(implicit_laplacian=True, dt_init=1e-4, dt_max=1.0)
    assert len(new.dynamics.dt) < len(ref.dynamics.dt) / 10
    assert abs(ref.dynamics.voltage(0, 1)[-1]) < 1e-5
    # Everywhere but the site next to the source terminal the difference is below 3e-5; that one site
    # carries the O(dt) error of the normal boundary, which varies with the platform (up to 1.1e-3 on CI).
    new_psi_sq = np.abs(new.tdgl_data.psi) ** 2
    ref_psi_sq = np.abs(ref.tdgl_data.psi) ** 2
    np.testing.assert_allclose(new_psi_sq, ref_psi_sq, atol=2e-3)
    assert np.isclose(
        new.dynamics.phase_difference(0, 1)[-1],
        ref.dynamics.phase_difference(0, 1)[-1],
        atol=3e-5,
    )


def test_implicit_requires_fused_cpu():
    options = tdgl.SolverOptions(
        solve_time=1, implicit_laplacian=True, fused_kernels=False
    )
    with pytest.raises(tdgl.solver.options.SolverOptionsError):
        options.validate()


def _implicit_system(strip_device, seed=0):
    from tdgl.finite_volume.operators import build_laplacian

    rng = np.random.default_rng(seed)
    mesh = strip_device.mesh
    n = len(mesh.sites)
    A = np.zeros((len(mesh.edge_mesh.edges), 2))
    A[:, 0] = 0.3 * mesh.edge_mesh.centers[:, 1]
    lap, _ = build_laplacian(mesh, link_exponents=A)
    lap = lap.tocsr()
    lap.sort_indices()
    fixed = np.zeros(n, dtype=bool)
    fixed[rng.choice(n, 20, replace=False)] = True
    s = np.sqrt(1 + rng.random(n))
    rhs = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x0 = rhs + 0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    # As in the solver: the guess holds the Dirichlet values on fixed rows.
    x0[fixed] = rhs[fixed]
    return lap, fixed, s, rhs, x0


def _reference_bicgstab(lap, fixed, a, s, rhs, x0, rtol, maxiter):
    # Unfused Jacobi-preconditioned BiCGSTAB with the kernel's stopping rule
    import scipy.sparse as sp

    scale = np.where(fixed, 0.0, a * s)
    A = (sp.eye(len(rhs), format="csr") - sp.diags_array(scale) @ lap).tocsr()
    dinv = 1 / A.diagonal()
    bn = np.linalg.norm(rhs)
    x = x0.copy()
    r = rhs - A @ x
    if np.linalg.norm(r) / bn <= rtol:
        return x, 0
    r0 = r.copy()
    rho = alpha = omega = 1.0
    v = p = np.zeros_like(rhs)
    for it in range(1, maxiter + 1):
        rho_new = np.vdot(r0, r)
        beta = (rho_new / rho) * (alpha / omega)
        rho = rho_new
        p = r + beta * (p - omega * v)
        y = dinv * p
        v = A @ y
        alpha = rho / np.vdot(r0, v)
        sv = r - alpha * v
        if np.linalg.norm(sv) / bn <= rtol:
            return x + alpha * y, it
        z = dinv * sv
        t = A @ z
        omega = np.vdot(t, sv) / np.vdot(t, t)
        x = x + alpha * y + omega * z
        r = sv - omega * t
        if np.linalg.norm(r) / bn <= rtol:
            return x, it
    return x, maxiter


@pytest.mark.parametrize("a", [0.01, 1.0])
def test_fused_implicit_solve_matches_reference(strip_device, a):
    from tdgl.solver import kernels

    lap, fixed, s, rhs, x0 = _implicit_system(strip_device)
    rtol = 1e-10
    x_ref, its_ref = _reference_bicgstab(lap, fixed, a, s, rhs, x0, rtol, 1000)
    work = np.full((kernels.IMPLICIT_WORK_ROWS, len(rhs)), np.nan, dtype=complex)
    x = x0.copy()
    args = (a, s, fixed, lap.indptr, lap.indices, lap.data, rtol, 1000)
    its, res = kernels.implicit_laplacian_solve_into(rhs, x, *args, work)
    # Over many iterations BiCGSTAB amplifies the different summation order of NumPy, so compare at tolerance level.
    assert its > 0 and abs(its - its_ref) <= max(2, its_ref // 5)
    assert res <= rtol
    scale = np.where(fixed, 0.0, a * s)
    true_res = rhs - (x - scale * (lap @ x))
    assert np.linalg.norm(true_res) <= 1.01 * rtol * np.linalg.norm(rhs)
    assert np.allclose(x, x_ref, rtol=0, atol=1e-8)
    assert np.array_equal(x[fixed], rhs[fixed])
    # Reusing the work array gives the same result, and so does the allocating wrapper. TBB hands out the prange
    # chunks dynamically, so its reductions change between runs and BiCGSTAB amplifies that to the tolerance level.
    x2 = x0.copy()
    kernels.implicit_laplacian_solve_into(rhs, x2, *args, work)
    x3, its3, res3 = kernels.implicit_laplacian_solve(rhs, x0, *args)
    if numba.threading_layer() == "tbb":
        assert np.allclose(x2, x, rtol=0, atol=1e-8)
        assert np.allclose(x3, x, rtol=0, atol=1e-8)
    else:
        assert np.array_equal(x, x2) and np.array_equal(x, x3)
        assert (its3, res3) == (its, res)
    # A converged guess returns at once.
    assert kernels.implicit_laplacian_solve_into(rhs, x2, *args, work)[0] == 0


def _relax(device, **opts):
    options = tdgl.SolverOptions(
        solve_time=60,
        save_every=10**6,
        implicit_laplacian=True,
        dt_init=1e-4,
        dt_max=1.0,
        implicit_rtol=1e-8,
        **opts,
    )
    return tdgl.solve(device, options, terminal_currents=dict(source=0.2, drain=-0.2))


@pytest.mark.parametrize("a", [0.01, 1.0])
def test_implicit_cg_solves_the_system(strip_device, a):
    import scipy.sparse as sp

    from tdgl.solver import kernels

    lap, fixed, s, rhs, x0 = _implicit_system(strip_device)
    rtol = 1e-10
    scale = np.where(fixed, 0.0, a * s)
    A = (sp.eye(len(rhs), format="csr") - sp.diags_array(scale) @ lap).tocsc()
    exact = sp.linalg.spsolve(A, rhs)
    args = (a, s, strip_device.mesh.areas, fixed, lap.indptr, lap.indices, lap.data)
    x, its, res = kernels.implicit_laplacian_cg(rhs, x0, *args, rtol, 1000)
    assert 0 < its < 1000 and res <= rtol
    assert np.linalg.norm(rhs - A @ x) <= 1.01 * rtol * np.linalg.norm(rhs)
    assert np.allclose(x, exact, rtol=0, atol=1e-8)
    assert np.array_equal(x[fixed], rhs[fixed])
    # Without the area weights the system is not Hermitian in the inner product, and CG must not report success.
    bad = np.linspace(1, 50, len(rhs))
    x, its, res = kernels.implicit_laplacian_cg(
        rhs, x0, a, s, bad, fixed, lap.indptr, lap.indices, lap.data, rtol, 50
    )
    assert its < 0 or res > rtol or np.allclose(x, exact, rtol=0, atol=1e-8)


def test_implicit_cg_same_relaxation(strip_device):
    ref = _relax(strip_device)
    new = _relax(strip_device, implicit_solver="cg")
    assert len(new.dynamics.dt) == len(ref.dynamics.dt)
    psi2_ref = np.abs(ref.tdgl_data.psi) ** 2
    assert np.allclose(np.abs(new.tdgl_data.psi) ** 2, psi2_ref, rtol=0, atol=1e-6)
    assert np.isclose(
        new.dynamics.phase_difference(0, 1)[-1],
        ref.dynamics.phase_difference(0, 1)[-1],
        rtol=0,
        atol=2e-6,
    )


def test_implicit_solver_option():
    options = tdgl.SolverOptions(
        solve_time=1, implicit_laplacian=True, implicit_solver="gmres"
    )
    with pytest.raises(tdgl.solver.options.SolverOptionsError):
        options.validate()
