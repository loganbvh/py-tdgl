import numpy as np
import pytest

import tdgl
from tdgl.solver.options import SolverOptionsError
from tdgl.solver.screening import FFTInducedVectorPotential, get_A_induced_numba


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


@pytest.mark.parametrize("order, radius, rtol", [(8, 10, 1e-7), (10, 12, 1e-9)])
def test_fft_matches_direct_sum(screened_bar, order, radius, rtol):
    mesh = screened_bar.mesh
    sites = mesh.sites
    centers = mesh.edge_mesh.centers
    rng = np.random.default_rng(0)
    J_site = rng.standard_normal((len(sites), 2))
    J_site[:, 0] += 1.0
    direct = np.empty((len(centers), 2))
    get_A_induced_numba(J_site, mesh.areas, sites, centers, direct)
    spacing = 0.35 * np.sqrt(np.mean(mesh.areas))
    op = FFTInducedVectorPotential(sites, centers, spacing, order, radius)
    fft_A = np.empty_like(direct)
    op(J_site, mesh.areas, fft_A)
    assert np.max(np.abs(fft_A - direct)) <= rtol * np.max(np.abs(direct))


def test_fft_screening_matches_direct(screened_bar):
    def run(method):
        options = tdgl.SolverOptions(
            solve_time=0.2,
            dt_init=2e-3,
            adaptive=False,
            save_every=50,
            include_screening=True,
            screening_method=method,
        )
        return tdgl.solve(
            screened_bar,
            options,
            applied_vector_potential=0.1,
            terminal_currents=dict(source=2.0, drain=-2.0),
        )

    ref = run("direct")
    new = run("fft")
    # psi up to a global phase, since mu is only defined up to a constant
    psi_ref, psi_new = ref.tdgl_data.psi, new.tdgl_data.psi
    k = np.argmax(np.abs(psi_ref))
    psi_ref = psi_ref * np.exp(-1j * np.angle(psi_ref[k]))
    psi_new = psi_new * np.exp(-1j * np.angle(psi_new[k]))
    assert np.allclose(psi_new, psi_ref, rtol=0, atol=1e-8)
    A_ref = ref.tdgl_data.induced_vector_potential
    A_new = new.tdgl_data.induced_vector_potential
    assert np.max(np.abs(A_new - A_ref)) <= 1e-7 * np.max(np.abs(A_ref))
    its_ref = ref.dynamics.screening_iterations
    its_new = new.dynamics.screening_iterations
    assert np.max(np.abs(its_new - its_ref)) <= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(screening_method="tree"),
        dict(screening_fft_spacing=0),
        dict(screening_fft_order=1),
        dict(screening_fft_order=8, screening_fft_radius=6),
    ],
)
def test_fft_invalid_options(kwargs):
    with pytest.raises(SolverOptionsError):
        tdgl.SolverOptions(solve_time=1, **kwargs).validate()


def test_fft_is_the_default_method():
    assert tdgl.SolverOptions(solve_time=1).screening_method == "fft"
