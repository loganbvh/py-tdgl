import copy
import pickle

import numpy as np
import pytest
from matplotlib.tri import LinearTriInterpolator, Triangulation

import tdgl
from tdgl.geometry import box


@pytest.fixture(scope="module")
def device():
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    film = tdgl.Polygon("film", points=box(2, 4))
    device = tdgl.Device("strip", layer=layer, film=film, length_units="um")
    device.make_mesh(max_edge_length=0.2)
    return device


@pytest.fixture(scope="module")
def solutions(device):
    options = tdgl.SolverOptions(solve_time=1, progress_interval=0)
    field = tdgl.sources.ConstantField(1, field_units="mT", length_units="um")
    first = tdgl.solve(device, options, applied_vector_potential=field)
    second = tdgl.solve(device, options, applied_vector_potential=field)
    return first, second


def test_solutions_share_trifinder(device, solutions):
    first, second = solutions
    assert first.device.triangulation is device.triangulation
    assert second.device.triangulation is device.triangulation
    assert first.device.triangulation.get_trifinder() is (
        second.device.triangulation.get_trifinder()
    )


def test_interp_matches_fresh_triangulation(device, solutions):
    sol = solutions[0]
    xi = device.layer.coherence_length
    sites = xi * device.mesh.sites
    tri = Triangulation(sites[:, 0], sites[:, 1], device.mesh.elements)
    pts = np.random.default_rng(0).uniform([-0.9, -1.9], [0.9, 1.9], size=(200, 2))
    psi = sol.tdgl_data.psi
    expected = (
        LinearTriInterpolator(tri, psi.real)(pts[:, 0], pts[:, 1]).data
        + 1j * LinearTriInterpolator(tri, psi.imag)(pts[:, 0], pts[:, 1]).data
    )
    assert np.array_equal(sol.interp_order_parameter(pts), expected)


def test_triangulation_follows_mesh_and_xi():
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    device = tdgl.Device(
        "sq", layer=layer, film=tdgl.Polygon("film", points=box(1)), length_units="um"
    )
    assert device.triangulation is None
    device.make_mesh(max_edge_length=0.2)
    tri = device.triangulation
    assert device.triangulation is tri
    assert device.copy().triangulation is tri
    assert device.copy(with_mesh=False).triangulation is None
    device.make_mesh(max_edge_length=0.15)
    assert device.triangulation is not tri
    assert len(device.triangulation.x) == len(device.mesh.sites)
    tri = device.triangulation
    device.layer.coherence_length = 0.2
    assert device.triangulation is not tri
    assert np.allclose(device.triangulation.x, 0.2 * device.mesh.sites[:, 0])


def test_device_pickles_after_interpolation(device, solutions):
    sol = solutions[0]
    sol.polygon_fluxoid(box(1, 1), with_units=False)
    for dev in (device, sol.device):
        for clone in (pickle.loads(pickle.dumps(dev)), copy.deepcopy(dev)):
            assert clone == dev
            assert np.array_equal(clone.triangulation.x, dev.triangulation.x)
