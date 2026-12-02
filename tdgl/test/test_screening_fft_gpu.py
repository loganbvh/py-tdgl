import numpy as np
import pytest

import tdgl
from tdgl.solver.screening import (
    CupyFFTInducedVectorPotential,
    FFTInducedVectorPotential,
)

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None

pytestmark = pytest.mark.skipif(cupy is None, reason="CuPy is not installed.")


@pytest.fixture(scope="module")
def screened_bar():
    layer = tdgl.Layer(coherence_length=1, london_lambda=1, thickness=0.5)
    film = tdgl.Polygon("film", points=tdgl.geometry.box(12, 4, points=200))
    source = tdgl.Polygon("source", points=tdgl.geometry.box(1e-2, 4, center=(-6, 0)))
    drain = source.scale(xfact=-1).set_name("drain")
    device = tdgl.Device(
        "bar",
        layer=layer,
        film=film,
        terminals=[source, drain],
        probe_points=[(-4, 0), (4, 0)],
    )
    device.make_mesh(max_edge_length=0.4, smooth=50)
    return device


def test_gpu_fft_matches_cpu_fft(screened_bar):
    mesh = screened_bar.mesh
    sites, centers, areas = mesh.sites, mesh.edge_mesh.centers, mesh.areas
    J_site = np.random.default_rng(0).standard_normal((len(sites), 2))
    spacing = 0.35 * np.sqrt(np.mean(areas))
    op = FFTInducedVectorPotential(sites, centers, spacing, 8, 10)
    cpu_A = np.empty((len(centers), 2))
    op(J_site, areas, cpu_A)
    gpu_op = CupyFFTInducedVectorPotential(op)
    gpu_A = cupy.empty((len(centers), 2))
    # A transposed view, as returned by Mesh.get_quantity_on_site.
    J_gpu = cupy.asarray(np.ascontiguousarray(J_site.T)).T
    gpu_op(J_gpu, cupy.asarray(areas), gpu_A)
    first = cupy.asnumpy(gpu_A)
    assert np.max(np.abs(first - cpu_A)) <= 1e-12 * np.max(np.abs(cpu_A))
    gpu_op(J_gpu, cupy.asarray(areas), gpu_A)
    assert np.array_equal(cupy.asnumpy(gpu_A), first)


def test_gpu_fft_screening_matches_cpu_fft(screened_bar):
    def run(gpu):
        options = tdgl.SolverOptions(
            solve_time=0.2,
            dt_init=2e-3,
            adaptive=False,
            save_every=50,
            include_screening=True,
            screening_method="fft",
            gpu=gpu,
        )
        return tdgl.solve(
            screened_bar,
            options,
            applied_vector_potential=0.1,
            terminal_currents=dict(source=2.0, drain=-2.0),
        )

    ref = run(False)
    new = run(True)
    psi_ref, psi_new = ref.tdgl_data.psi, new.tdgl_data.psi
    k = np.argmax(np.abs(psi_ref))
    psi_ref = psi_ref * np.exp(-1j * np.angle(psi_ref[k]))
    psi_new = psi_new * np.exp(-1j * np.angle(psi_new[k]))
    assert np.allclose(psi_new, psi_ref, rtol=0, atol=1e-9)
    A_ref = ref.tdgl_data.induced_vector_potential
    A_new = new.tdgl_data.induced_vector_potential
    assert np.max(np.abs(A_new - A_ref)) <= 1e-10 * np.max(np.abs(A_ref))
    its_ref = ref.dynamics.screening_iterations
    its_new = new.dynamics.screening_iterations
    assert np.max(np.abs(its_new - its_ref)) <= 1
