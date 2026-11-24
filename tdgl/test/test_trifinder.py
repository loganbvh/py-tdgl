import gc
import pickle
import weakref

import numpy as np
import pytest
from matplotlib.tri import TrapezoidMapTriFinder, Triangulation

import tdgl
from tdgl.finite_volume.trifinder import GridTriFinder, get_trifinder
from tdgl.geometry import box, circle


@pytest.fixture(scope="module")
def device():
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    film = tdgl.Polygon("film", points=box(2, 4))
    hole = tdgl.Polygon("hole", points=circle(0.4, points=31))
    device = tdgl.Device("d", layer=layer, film=film, holes=[hole], length_units="um")
    device.make_mesh(max_edge_length=0.15, smooth=10)
    return device


def query_points(sites, edges, rng):
    lo, hi = sites.min(axis=0), sites.max(axis=0)
    t = rng.uniform(size=(len(edges), 1))
    return np.concatenate(
        [
            rng.uniform(lo - 0.1, hi + 0.1, size=(20_000, 2)),
            sites,
            sites[edges].mean(axis=1),
            sites[edges[:, 0]] + t * (sites[edges[:, 1]] - sites[edges[:, 0]]),
            np.stack([np.full(50, lo[0]), np.linspace(lo[1], hi[1], 50)], axis=1),
            sites * (1 + 1e-15),
            [[np.nan, 0.0], [0.0, np.inf], [1e300, -1e300]],
        ]
    )


@pytest.mark.parametrize("offset", [(0, 0), (1e3, -2e3)])
def test_same_triangles_as_matplotlib(device, offset):
    sites = device.layer.coherence_length * device.mesh.sites + np.array(offset)
    elements = device.mesh.elements
    pts = query_points(sites, device.mesh.edge_mesh.edges, np.random.default_rng(0))
    expected = TrapezoidMapTriFinder(Triangulation(*sites.T, elements))(*pts.T)
    finder = GridTriFinder(Triangulation(*sites.T, elements))
    actual = finder(*pts.T)
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)
    grid = finder(pts[:, 0].reshape(-1, 1), pts[:, 1].reshape(-1, 1))
    assert np.array_equal(grid, expected.reshape(-1, 1))


def test_fallback_only_near_edges(device, monkeypatch):
    sites = device.layer.coherence_length * device.mesh.sites
    tri = Triangulation(*sites.T, device.mesh.elements)
    finder = GridTriFinder(tri)
    centroids = sites[device.mesh.elements].mean(axis=1)

    def no_fallback(x, y):
        raise AssertionError("fallback used")

    monkeypatch.setattr(finder, "_fallback", no_fallback)
    found = finder(*centroids.T)
    assert np.array_equal(found, np.arange(len(centroids)))
    assert tri._trifinder is None


def test_masked_triangulation_uses_matplotlib(device):
    sites = device.layer.coherence_length * device.mesh.sites
    mask = np.zeros(len(device.mesh.elements), dtype=bool)
    mask[::3] = True
    tri = Triangulation(*sites.T, device.mesh.elements, mask=mask)
    pts = np.random.default_rng(1).uniform(-1, 1, size=(1000, 2))
    expected = TrapezoidMapTriFinder(tri)(*pts.T)
    assert np.array_equal(GridTriFinder(tri)(*pts.T), expected)


def test_shape_mismatch_raises(device):
    with pytest.raises(ValueError):
        device.trifinder(np.zeros(3), np.zeros(4))


def test_device_shares_trifinder(device):
    finder = device.trifinder
    assert isinstance(finder, GridTriFinder)
    assert get_trifinder(device.triangulation) is finder
    assert device.copy().trifinder is finder
    assert device.copy(with_mesh=False).trifinder is None
    clone = pickle.loads(pickle.dumps(device))
    assert clone.trifinder is not finder


def test_trifinder_is_freed_with_the_device():
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    device = tdgl.Device(
        "d", layer=layer, film=tdgl.Polygon("film", points=box(1)), length_units="um"
    )
    device.make_mesh(max_edge_length=0.2)
    device.trifinder(np.zeros(1), np.zeros(1))
    ref = weakref.ref(device.triangulation)
    del device
    gc.collect()
    assert ref() is None
