import importlib.util
import sys
import types

import numpy as np
import pytest

import tdgl
from tdgl.finite_volume import operators as fv_operators
from tdgl.finite_volume.operators import MeshOperators
from tdgl.solver.options import SolverOptionsError, SparseSolver

try:
    import cupy  # type: ignore

    cupy.cuda.runtime.getDeviceCount()
except Exception:
    cupy = None

have_cudss = cupy is not None and importlib.util.find_spec("nvmath") is not None
needs_gpu = pytest.mark.skipif(cupy is None, reason="needs CuPy and a GPU")
needs_cudss = pytest.mark.skipif(not have_cudss, reason="needs a GPU and cuDSS")


def test_cudss_requires_gpu():
    options = tdgl.SolverOptions(solve_time=1, sparse_solver="cudss")
    with pytest.raises(SolverOptionsError, match="requires SolverOptions.gpu"):
        options.validate()


def test_cudss_requires_nvmath(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "nvmath" else find_spec(name, *a),
    )
    options = tdgl.SolverOptions(solve_time=1, gpu=True, sparse_solver="cudss")
    with pytest.raises(SolverOptionsError, match=r"tdgl\[cudss-cu13\]"):
        options.validate()


def test_mesh_operators_cudss_require_cupy(transport_device):
    operators = MeshOperators(transport_device.mesh, SparseSolver.CUDSS)
    with pytest.raises(SolverOptionsError, match="SparseSolver.CUDSS requires"):
        operators.build_operators()


def test_build_cudss_without_nvmath(monkeypatch, transport_device):
    monkeypatch.setattr(fv_operators, "cupy", types.ModuleType("cupy"))
    monkeypatch.setitem(sys.modules, "nvmath", None)
    mesh = transport_device.mesh
    weights = mesh.edge_mesh.dual_edge_lengths / mesh.edge_mesh.edge_lengths
    with pytest.raises(SolverOptionsError, match=r"tdgl\[cudss-cu12\]"):
        fv_operators.build_cudss_mu_solve(mesh, weights)


def test_build_cudss_without_cudss_library(monkeypatch, transport_device):
    def missing(*args, **kwargs):
        raise OSError("libcudss.so.0: cannot open shared object file")

    advanced = types.SimpleNamespace(
        DirectSolver=missing,
        DirectSolverOptions=lambda **kw: None,
        DirectSolverMatrixType=types.SimpleNamespace(SPD=None),
    )
    nvmath = types.ModuleType("nvmath")
    nvmath.sparse = types.SimpleNamespace(advanced=advanced)
    fake_cupy = types.SimpleNamespace(
        zeros=np.zeros,
        cuda=types.SimpleNamespace(
            runtime=types.SimpleNamespace(runtimeGetVersion=lambda: 12060)
        ),
    )
    monkeypatch.setitem(sys.modules, "nvmath", nvmath)
    monkeypatch.setattr(fv_operators, "cupy", fake_cupy)
    # Without CuPy the module has no csr_matrix, and a NameError would pass for the wrong reason.
    monkeypatch.setattr(fv_operators, "csr_matrix", lambda m: m, raising=False)
    monkeypatch.setattr(fv_operators, "_load_cudss", lambda major: None)
    mesh = transport_device.mesh
    weights = mesh.edge_mesh.dual_edge_lengths / mesh.edge_mesh.edge_lengths
    with pytest.raises(
        SolverOptionsError, match=r"could not start cuDSS.*OSError"
    ) as info:
        fv_operators.build_cudss_mu_solve(mesh, weights)
    assert "tdgl[cudss-cu12]" in str(info.value)
    assert isinstance(info.value.__cause__, OSError)


@pytest.mark.parametrize(
    "present, major, expected",
    [
        (
            ["cu12/lib/libcudss.so.0", "cu13/lib/libcudss.so.0"],
            12,
            "cu12/lib/libcudss.so.0",
        ),
        (
            ["cu12/lib/libcudss.so.0", "cu13/lib/libcudss.so.0"],
            13,
            "cu13/lib/libcudss.so.0",
        ),
        (["cu12/lib/libcudss.so.1"], 12, "cu12/lib/libcudss.so.1"),
        (["cu13/lib/libcudss.so.0"], 12, None),
        ([], 13, None),
    ],
)
def test_load_cudss_matches_cuda_major(monkeypatch, tmp_path, present, major, expected):
    root = tmp_path / "nvidia"
    for rel in present:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()
    nvidia = types.ModuleType("nvidia")
    nvidia.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, "nvidia", nvidia)
    loaded = []
    path = fv_operators._load_cudss(
        major, dlopen=lambda p, mode: loaded.append((p, mode))
    )
    if expected is None:
        assert path is None and not loaded
    else:
        assert path == str(root / expected)
        assert loaded == [(path, fv_operators.ctypes.RTLD_GLOBAL)]


def test_load_cudss_without_nvidia_wheels(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvidia", None)
    assert fv_operators._load_cudss(13, dlopen=None) is None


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
    # Round-off grows to about 5e-11 in |psi|^2 over these 1000 steps, so use the 1e-9 of the CPU path tests.
    # Both solvers pin mu = 0 at the same site, so mu agrees without a gauge shift.
    assert len(new.dynamics.dt) == len(ref.dynamics.dt)
    psi_new, psi_ref = new.tdgl_data.psi, ref.tdgl_data.psi
    assert np.max(np.abs(np.abs(psi_new) ** 2 - np.abs(psi_ref) ** 2)) < 1e-9
    assert np.max(np.abs(psi_new - psi_ref)) < 1e-9
    mu_new, mu_ref = new.tdgl_data.mu, ref.tdgl_data.mu
    assert np.max(np.abs(mu_new - mu_ref)) < 1e-9 * np.max(np.abs(mu_ref))


@needs_cudss
@pytest.mark.parametrize("time_dependent", [False, True])
def test_cudss_matches_superlu_sym(transport_device, time_dependent):
    ref = _run(
        transport_device, time_dependent=time_dependent, sparse_solver="superlu_sym"
    )
    new = _run(
        transport_device,
        time_dependent=time_dependent,
        gpu=True,
        sparse_solver="cudss",
    )
    _assert_same_trajectory(new, ref)


@needs_cudss
def test_cudss_mu_solve_repeated_rhs(transport_device):
    mesh = transport_device.mesh
    weights = mesh.edge_mesh.dual_edge_lengths / mesh.edge_mesh.edge_lengths
    gpu_solve = fv_operators.build_cudss_mu_solve(mesh, weights)
    cpu_solve = fv_operators.build_symmetric_mu_solve(
        mesh, weights, SparseSolver.SUPERLU_SYM
    )
    rng = np.random.default_rng(0)
    for _ in range(3):
        rhs = rng.standard_normal(len(mesh.sites))
        mu = cupy.asnumpy(gpu_solve(cupy.asarray(rhs)))
        ref = cpu_solve(rhs)
        assert np.max(np.abs(mu - ref)) < 1e-10 * np.max(np.abs(ref))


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
