import numpy as np
import pytest

import tdgl
from tdgl.finite_volume import util
from tdgl.finite_volume.mesh import Mesh
from tdgl.geometry import box, circle


def per_site_areas(sites, elements):
    """Reference areas from the per-site Qhull path for every cell."""
    boundary = Mesh.find_boundary_indices(elements)
    dual_sites = util.generate_voronoi_vertices(sites, elements)
    edges, is_boundary_edge = util.get_edges(elements)
    boundary_edges = edges[is_boundary_edge]
    polygons = util.get_voronoi_polygon_indices(elements, len(sites))
    bset = set(boundary.tolist())
    out = [
        util._voronoi_cell_slow(i, sites, dual_sites[p], i in bset, boundary_edges)
        for i, p in enumerate(polygons)
    ]
    return np.array([a for a, _ in out]), [p for _, p in out]


def grid(n):
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    sites = np.stack([x.ravel(), y.ravel()], axis=1)
    elements = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            elements += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return sites, np.array(elements)


@pytest.mark.parametrize("hole", [False, True])
@pytest.mark.parametrize("smooth", [0, 20])
def test_vectorized_areas_match_per_site(hole, smooth):
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    film = tdgl.Polygon("film", points=circle(1.5, points=101))
    holes = [tdgl.Polygon("hole", points=circle(0.5, points=41))] if hole else []
    device = tdgl.Device("d", layer=layer, film=film, holes=holes)
    device.make_mesh(max_edge_length=0.15, smooth=smooth)
    mesh = device.mesh
    areas, polygons = per_site_areas(mesh.sites, mesh.elements)
    np.testing.assert_allclose(mesh.areas, areas, rtol=1e-13, atol=0)
    assert len(polygons) == len(mesh.voronoi_polygons)
    for expected, actual in zip(polygons, mesh.voronoi_polygons):
        assert np.array_equal(expected, actual)


def test_strip_with_terminals_matches_per_site():
    layer = tdgl.Layer(coherence_length=0.1, london_lambda=2, thickness=0.1)
    device = tdgl.Device(
        "strip",
        layer=layer,
        film=tdgl.Polygon("film", points=box(2, 6)),
        terminals=[
            tdgl.Polygon("source", points=box(2.4, 0.05, center=(0, 3))),
            tdgl.Polygon("drain", points=box(2.4, 0.05, center=(0, -3))),
        ],
    )
    device.make_mesh(max_edge_length=0.15, smooth=10)
    areas, _ = per_site_areas(device.mesh.sites, device.mesh.elements)
    np.testing.assert_allclose(device.mesh.areas, areas, rtol=1e-13, atol=0)


@pytest.mark.parametrize("jitter", [0, 1e-15, 1e-13, 1e-11, 1e-8])
def test_degenerate_cells_behave_like_per_site(jitter):
    # A right-triangle grid puts two circumcenters on top of each other in
    # every interior cell, which the per-site path rejects.
    sites, elements = grid(7)
    rng = np.random.default_rng(1)
    sites = sites + jitter * rng.standard_normal(sites.shape)
    try:
        expected = per_site_areas(sites, elements)
    except ValueError as e:
        with pytest.raises(ValueError, match=str(e).split(".")[0]):
            Mesh.from_triangulation(sites, elements)
        return
    mesh = Mesh.from_triangulation(sites, elements)
    np.testing.assert_allclose(mesh.areas, expected[0], rtol=1e-13, atol=0)
    for e, a in zip(expected[1], mesh.voronoi_polygons):
        assert np.array_equal(e, a)


def test_grid_raises_on_duplicate_circumcenters():
    sites, elements = grid(6)
    with pytest.raises(ValueError, match="site 7"):
        Mesh.from_triangulation(sites, elements)
